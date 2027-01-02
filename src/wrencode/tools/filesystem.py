"""Workspace reads, approved writes, targeted edits and file search."""

from __future__ import annotations

import ast
import contextlib
import difflib
import glob as globlib
import json
import os
import pathlib
import shutil
import subprocess
from typing import Any

from .. import ui
from . import _require_str


def _optional_int(
    args: dict[str, Any], key: str, default: int | None = None
) -> int | None:
    """Return an optional integer from args dict, or default if absent."""
    val = args.get(key)
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError) as e:
        raise ValueError(f"'{key}' must be an integer, got {val!r}") from e


# -----------------------------------------------------------------------------------------------
# Tools
# -----------------------------------------------------------------------------------------------
def read(args: dict[str, Any]) -> str:
    """Read a file with line numbers or list a directory.

    `offset` is the number of the first line to return, counted from 1 as the
    numbers shown are, so a line seen in one read can be asked for in the
    next. Leaving it out, or 0, starts at the first line.
    """
    from .. import app

    path = app.resolve_tool_path(_require_str(args, "path"))
    if path.is_dir():
        entries = sorted(path.iterdir(), key=lambda e: (e.is_file(), e.name))
        return (
            "\n".join(f"  {e.name}{'/' if e.is_dir() else ''}" for e in entries)
            or "(empty)"
        )
    if not path.is_file():
        return f"error: not a file: {path}"
    size = path.stat().st_size
    if size > app.MAX_READ_BYTES:
        return f"error: file too large ({size} bytes, max {app.MAX_READ_BYTES})"
    # The text is read as the edit tool reads it, so what is shown can be
    # quoted back to it: CRLF and a lone carriage return become a newline.
    # Lines then end at a newline and nowhere else: a form feed does not
    # start one, which keeps the numbers the same as grep's and the edit hints'.
    pieces = path.read_text(encoding="utf-8", errors="replace").split("\n")
    lines = [piece + "\n" for piece in pieces[:-1]] + (
        [pieces[-1]] if pieces[-1] else []
    )
    first = _optional_int(args, "offset", 0) or 1
    if not (1 <= first <= len(lines) + 1):
        return (
            f"error: offset {first} out of range (file has {len(lines)} lines; "
            "offset is the first line to read, counted from 1)"
        )
    offset = first - 1  # lines before the first one asked for
    asked = args.get("limit")
    if isinstance(asked, float) and not asked.is_integer():
        return f"error: limit {asked} is not a whole number of lines"
    limit = _optional_int(args, "limit", 0) or 0  # none, or 0, is no limit
    if limit < 0:
        return f"error: limit {limit} must be 1 or more (leave it out to read on)"
    if app.MAX_READ_LINES < 1:
        return f"error: MAX_READ_LINES is {app.MAX_READ_LINES}; it must be 1 or more"
    cap = min(limit or len(lines) - offset, app.MAX_READ_LINES)
    out = "".join(
        f"{offset + i + 1:4}| {line}"
        for i, line in enumerate(lines[offset : offset + cap])
    )
    if offset + cap < len(lines):
        out += (
            f"\n... ({len(lines) - offset - cap} more lines; continue with "
            f"offset={offset + cap + 1}, or raise MAX_READ_LINES)"
        )
    return out


def write(args: dict[str, Any]) -> str:
    """Write content to a file, creating parent directories as needed."""
    from .. import app

    path = app.resolve_tool_path(_require_str(args, "path"))
    if "content" not in args:
        return "error: 'content' is required (model response may have been truncated; raise MAX_TOKENS)"
    content = args["content"]
    rel = app._display_path(path)
    if path.is_file():
        ui.print_diff(rel, path.read_text(encoding="utf-8", errors="replace"), content)
    approval = ui.confirm("write", f"Write {rel}?", rel)
    if approval != "ok":
        return approval
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(content), encoding="utf-8")
    return "ok"


def edit(args: dict[str, Any]) -> str:
    """Replace a unique string in a file with a new string."""
    from .. import app

    path = app.resolve_tool_path(_require_str(args, "path"))
    # Don't strip `old`: it must match the file substring exactly, including
    # leading/trailing whitespace. Stripping it (as _require_str does) lets the
    # match start mid-indent while `new` carries its own indentation, which
    # duplicates the original leading whitespace in the result.
    old = str(args.get("old", ""))
    if not old.strip():
        raise ValueError("'old' is required and must be a non-empty string")
    new = str(args.get("new", ""))
    if not path.is_file():
        return f"error: not a file: {path}"
    if path.stat().st_size > app.MAX_READ_BYTES:
        return f"error: file too large (max {app.MAX_READ_BYTES} bytes)"
    text = path.read_text(encoding="utf-8", errors="replace")
    note = ""
    if old in text:
        count = text.count(old)
        if not args.get("all") and count > 1:
            return f"error: 'old' appears {count} times (add context to make it unique, or use all=true)"
        updated = (
            text.replace(old, new) if args.get("all") else text.replace(old, new, 1)
        )
    elif (shifted := _reindented_edit(text, old, new)) is not None:
        updated, note = shifted
    else:
        return _not_found_error(text, old) + _elsewhere_hint(path, old)
    if updated == text:
        return "error: edit produced no change"
    suffix = path.suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(updated)
        except SyntaxError as exc:
            return f"error: edit would make invalid Python: {exc}"
    elif suffix == ".json":
        try:
            json.loads(updated)
        except json.JSONDecodeError as exc:
            return f"error: edit would make invalid JSON: {exc}"
    rel = app._display_path(path)
    ui.print_diff(rel, text, updated)
    approval = ui.confirm("edit", f"Apply to {rel}?", rel)
    if approval != "ok":
        return approval
    path.write_text(updated, encoding="utf-8")
    return f"ok ({note})" if note else "ok"


def _indent(line: str) -> str:
    """Return a line's leading whitespace."""
    return line[: len(line) - len(line.lstrip())]


def _reindented_edit(text: str, old: str, new: str) -> tuple[str, str] | None:
    """Apply an edit whose `old` matches whole lines except for a uniform indent shift.

    Models often drop or add one indentation level when quoting a block (e.g. a
    method quoted at column 0). If exactly one block of lines matches after
    shifting every non-blank line by the same amount, replace it and shift `new`
    the same way. Returns (updated text, note) or None.
    """
    old_lines = old.strip("\n").split("\n")
    lines = text.split("\n")
    n = len(old_lines)
    hits: list[tuple[int, str, str]] = []  # (start line, add, remove)
    for i in range(len(lines) - n + 1):
        add = remove = None
        for fl, ol in zip(lines[i : i + n], old_lines):
            if not ol.strip():
                if fl.strip():
                    break
                continue
            if fl.lstrip() != ol.lstrip():
                break
            fi, oi = _indent(fl), _indent(ol)
            if fi.endswith(oi):  # file is indented deeper than `old`
                shift = (fi[: len(fi) - len(oi)], "")
            elif oi.endswith(fi):  # `old` is indented deeper than the file
                shift = ("", oi[: len(oi) - len(fi)])
            else:
                break
            if add is not None and shift != (add, remove):
                break
            add, remove = shift
        else:
            if add is not None and (add or remove):
                hits.append((i, add, remove or ""))
    if len(hits) != 1:
        return None
    i, add, remove = hits[0]
    shifted = []
    for line in new.strip("\n").split("\n"):
        if not line.strip():
            shifted.append(line)
        elif remove and line.startswith(remove):
            shifted.append(line[len(remove) :])
        else:
            shifted.append(add + line)
    updated = "\n".join(lines[:i] + shifted + lines[i + n :])
    how = f"added {len(add)}" if add else f"removed {len(remove)}"
    return (
        updated,
        f"matched lines {i + 1}-{i + n} after adjusting indentation ({how} chars)",
    )


def _not_found_error(text: str, old: str) -> str:
    """Explain a failed match and show the closest block of lines in the file."""
    msg = "error: 'old' text not found; it must match the file exactly, including indentation."
    old_lines = old.strip("\n").split("\n")
    lines = text.split("\n")
    n = max(1, len(old_lines))
    target = "\n".join(l.strip() for l in old_lines)
    best, best_i = 0.0, -1
    for i in range(max(1, len(lines) - n + 1)):
        window = "\n".join(l.strip() for l in lines[i : i + n])
        sm = difflib.SequenceMatcher(None, target, window)
        if (
            sm.real_quick_ratio() > best
            and sm.quick_ratio() > best
            and (r := sm.ratio()) > best
        ):
            best, best_i = r, i
    if best < 0.5:
        return msg + " Re-read the file and copy the text you want to replace."
    shown = "\n".join(
        f"{j + 1:>5}| {lines[j]}" for j in range(best_i, min(len(lines), best_i + n))
    )
    return f"{msg} Closest match ({best:.0%} similar), lines {best_i + 1}-{best_i + n}:\n{shown}"


def _elsewhere_hint(path: pathlib.Path, old: str) -> str:
    """If old's first line appears in other workspace files, say where.

    Catches edits aimed at the wrong file (e.g. a function that lives in a
    sibling module). Only same-suffix files are scanned, at most 500 of them.
    """
    from .. import app

    first = next((l.strip() for l in old.split("\n") if l.strip()), "")
    if len(first) < 8:
        return ""
    root = app.workspace_root()
    found: list[str] = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in app._GLOB_SKIP]
        for name in filenames:
            f = pathlib.Path(dirpath) / name
            if f.suffix != path.suffix or f == path:
                continue
            scanned += 1
            with contextlib.suppress(OSError, ValueError, RuntimeError):
                checked = app.resolve_tool_path(f)
                if not checked.is_file():
                    continue
                for n, line in enumerate(
                    checked.read_text(errors="replace").split("\n"), 1
                ):
                    if line.strip() == first:
                        found.append(f"{f.relative_to(root)}:{n}")
                        break
            if scanned >= 500 or len(found) >= 3:
                break
        if scanned >= 500 or len(found) >= 3:
            break
    if not found:
        return ""
    return f"\nNote: `{first}` isn't in {path.name} but appears in {', '.join(found)}; did you mean that file?"


def glob(args: dict[str, Any]) -> str:
    """Find files matching a glob pattern, sorted by modification time."""
    from .. import app

    if "pattern" in args and "pat" not in args:
        args["pat"] = args.pop("pattern")
    pat = _require_str(args, "pat")
    base = app.resolve_tool_path(args.get("path", "."))
    if not base.is_dir():
        return f"error: not a directory: {base}"
    files = []
    for f in globlib.glob(str(base / pat), recursive=True):
        if not os.path.isfile(f) or any(
            p in app._GLOB_SKIP for p in pathlib.Path(f).parts
        ):
            continue
        try:  # a pattern with .. or a symlink can leave the workspace
            app.resolve_tool_path(f)
        except ValueError:
            continue
        files.append(f)
    return "\n".join(sorted(files, key=os.path.getmtime, reverse=True)) or "none"


def grep(args: dict[str, Any]) -> str:
    """Search files for a regex pattern using ripgrep."""
    from .. import app

    pat = _require_str(args, "pat")
    target_raw = args.get("path", ".")
    try:
        target = app.resolve_tool_path(target_raw)
    except (ValueError, OSError, RuntimeError) as exc:  # bad path, or resolve() failed
        return f"error: invalid grep path {target_raw!r}: {exc}"
    if not target.exists():
        return f"error: grep path not found: {target}"
    search_dir = target if target.is_dir() else target.parent
    scope = "." if target.is_dir() else target.name
    rg = shutil.which("rg")
    grep_bin = shutil.which("grep")
    if not rg and not grep_bin:
        return "error: neither ripgrep (rg) nor grep is installed"
    tool = rg or grep_bin
    assert tool is not None  # guaranteed by the check above
    # ripgrep skips hidden and ignored files itself; grep gets the skip list
    # (.git, virtualenvs, caches) so a repository search stays fast without rg.
    cmd = (
        [
            tool,
            "--no-config",
            "--no-follow",
            "-n",
            "--color",
            "never",
            "--no-heading",
            "-e",
            pat,
            "--",
            scope,
        ]
        if rg
        else [
            tool,
            "-r",
            "-n",
            "-I",
            *(f"--exclude-dir={d}" for d in sorted(app._GLOB_SKIP)),
            "--",
            pat,
            scope,
        ]
    )
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(search_dir),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "error: grep timed out (90s)"
    if proc.returncode not in (0, 1):
        return f"error: grep failed ({proc.returncode}): {(proc.stderr or '').strip()}"
    raw = proc.stdout.splitlines()
    body = "\n".join(raw[: app.GREP_MAX]) or "none"
    if len(raw) > app.GREP_MAX:
        body += f"\n... ({len(raw) - app.GREP_MAX} more; raise GREP_MAX_MATCHES)"
    return body
