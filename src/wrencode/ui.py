"""Terminal UI for wrencode: colors, input, approvals, Escape-to-cancel, output tagging.

Everything that talks to the person at the keyboard lives here, plus the per-thread
agent identity (_AGENT_LOCAL) that tags a parallel subagent's output and approvals.
This module imports nothing else from wrencode.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import re
import select
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, overload

from . import permissions

_AGENT_LOCAL = threading.local()


def _subagent_depth() -> int:
    """Return the current thread's subagent nesting depth."""
    return getattr(_AGENT_LOCAL, "depth", 0)


def _agent_tag() -> str:
    """Return this thread's subagent tag, or an empty string outside a parallel batch."""
    return getattr(_AGENT_LOCAL, "tag", "")


# -----------------------------------------------------------------------------------------------
# Terminal colors and themes
# -----------------------------------------------------------------------------------------------
# The plain SGR codes: the terminal's own sixteen colors, which follow whatever
# theme it has. A theme (WRENCODE_THEME) replaces them with exact colors.
RESET, BOLD = "\033[0m", "\033[1m"
_ANSI_DIM, _ANSI_BLUE, _ANSI_CYAN = "\033[2m", "\033[34m", "\033[36m"
_ANSI_GREEN, _ANSI_YELLOW, _ANSI_RED = "\033[32m", "\033[33m", "\033[31m"
_ANSI_BRIGHT_CYAN = "\033[96m"


def query_background(timeout: float = 0.25) -> str:
    """Ask the terminal for its background color, returning light, dark or unknown.

    Ask the terminal for its background color (OSC 11) and answer "light", "dark" or ""
    when it does not say within `timeout`. Most terminals (iTerm2, Terminal.app,
    Ghostty, kitty, Alacritty, WezTerm, Warp, VS Code and Zed's) answer at once; one
    that doesn't sends nothing back.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return ""
    try:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
    except Exception:
        return ""
    reply = b""
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\033]11;?\033\\")
        sys.stdout.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            left = deadline - time.monotonic()
            if not select.select([fd], [], [], max(left, 0))[0]:
                break
            reply += os.read(fd, 64)
            if reply.endswith((b"\x07", b"\x1b\\")):
                break
    except Exception:
        return ""
    finally:
        with contextlib.suppress(Exception):
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    m = re.search(rb"11;rgb:([0-9a-fA-F]+)/([0-9a-fA-F]+)/([0-9a-fA-F]+)", reply)
    if not m:
        return ""
    r, g, b = (int(x[:2], 16) for x in m.groups())
    return "light" if 0.299 * r + 0.587 * g + 0.114 * b > 128 else "dark"


def saved_theme() -> str:
    """Return the saved light or dark theme, or an empty string for none or auto."""
    import json

    config_dir = pathlib.Path(
        os.environ.get("WRENCODE_CONFIG_DIR", "~/.wrencode")
    ).expanduser()
    try:
        theme = json.loads((config_dir / "config.json").read_text()).get("theme", "")
    except (OSError, ValueError, AttributeError):
        return ""
    return theme if theme in ("light", "dark") else ""


def detect_theme() -> tuple[str, str]:
    """Return the detected theme and its source, or two empty strings when unknown.

    ("light" or "dark", where it came from): WRENCODE_THEME=light|dark ("env"), the
    config file's theme ("saved"), the COLORFGBG hint some terminals export, "15;0"
    being white on black, or the terminal's answer to a background query ("terminal");
    ("", "") when none of them says.
    """
    theme = os.environ.get("WRENCODE_THEME", "").lower()
    if theme in ("light", "dark"):
        return theme, "env"
    if saved := saved_theme():
        return saved, "saved"
    fgbg = os.environ.get("COLORFGBG", "")
    if ";" in fgbg:
        bg = fgbg.rsplit(";", 1)[-1]
        if bg.isdigit():
            light = int(bg) in (7, 15) or int(bg) >= 231
            return ("light" if light else "dark"), "terminal"
    if asked := query_background():
        return asked, "terminal"
    return "", ""


def terminal_theme() -> str:
    """Return light, dark or an empty string when the background is unknown."""
    return detect_theme()[0]


def text_colors(theme: str) -> tuple[str, str]:
    """Choose prose and code colors from the terminal palette for the background.

    (prose, code) colors for the assistant's replies with the terminal's own palette. On
    a known background the prose is a shade off the user's text and code has a tint of
    its own; on an unknown one both use the terminal's own text color, which is readable
    everywhere, and code is told apart by its gutter and highlighting.
    """
    if theme == "light":
        return "\033[38;5;236m", "\033[38;5;94m"
    if theme == "dark":
        return "\033[38;5;252m", "\033[38;5;223m"
    return "\033[39m", "\033[39m"


@dataclass(frozen=True)
class Palette:
    """Every color wrencode draws with, by role."""

    text: str  # the assistant's prose
    code: str  # fenced code
    muted: str  # secondary text: results, hints, the loader
    accent: str  # the assistant's dot, the loader symbol, the y/n prompt
    red: str
    green: str
    yellow: str
    blue: str  # the ❯ prompt, pickers
    cyan: str  # inline code, subagent lines
    keyword: str
    string: str
    number: str  # numbers and constants (True, None)
    comment: str
    diff_add: str
    diff_del: str
    call: str = ""  # a called function, an attribute ("" : the code color)
    name: str = ""  # a defined function's name, punctuation ("" : the code color)
    heading: str = ""  # a markdown heading ("" : bold text)
    banner_face: str = ""  # "" keeps the built-in blue gradient
    banner_shadow: str = ""


def ansi_palette(theme: str) -> Palette:
    """Build a palette from terminal colors with prose and code tints for the theme."""
    text, code = text_colors(theme)
    return Palette(
        text=text,
        code=code,
        muted=_ANSI_DIM,
        accent=_ANSI_BRIGHT_CYAN,
        red=_ANSI_RED,
        green=_ANSI_GREEN,
        yellow=_ANSI_YELLOW,
        blue=_ANSI_BLUE,
        cyan=_ANSI_CYAN,
        keyword=_ANSI_BLUE,
        string=_ANSI_GREEN,
        number=_ANSI_YELLOW,
        comment=_ANSI_DIM,
        diff_add=_ANSI_GREEN,
        diff_del=_ANSI_RED,
    )


def supports_truecolor(env: Mapping[str, str] | None = None) -> bool:
    """Determine whether to use 24-bit colors or the nearest terminal palette entry.

    Whether the terminal takes 24-bit colors: COLORTERM says so, or it is a terminal
    known to (iTerm2, WezTerm, Ghostty, kitty, VS Code's), or WRENCODE_TRUECOLOR=1 says
    it does. Terminal.app and a tmux without truecolor configured do not, and get the
    nearest of 256 colors instead.
    """
    env = os.environ if env is None else env
    if env.get("WRENCODE_TRUECOLOR", "").lower() in ("1", "true", "yes"):
        return True
    if env.get("WRENCODE_TRUECOLOR", "").lower() in ("0", "false", "no"):
        return False
    if env.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return True
    return env.get("TERM_PROGRAM", "") in ("iTerm.app", "WezTerm", "ghostty", "vscode")


TRUECOLOR = supports_truecolor()


def nearest_256(r: int, g: int, b: int) -> int:
    """Return the closest color index in the xterm 256-color table."""
    steps = (0, 95, 135, 175, 215, 255)

    def near(v: int) -> int:
        """Find the nearest component in the terminal's six-level color cube."""
        return min(range(6), key=lambda i: abs(steps[i] - v))

    cr, cg, cb = near(r), near(g), near(b)
    cube = 16 + 36 * cr + 6 * cg + cb
    cube_dist = (steps[cr] - r) ** 2 + (steps[cg] - g) ** 2 + (steps[cb] - b) ** 2
    grey_level = max(0, min(23, round((((r + g + b) / 3) - 8) / 10)))
    grey = 8 + 10 * grey_level
    grey_dist = (grey - r) ** 2 + (grey - g) ** 2 + (grey - b) ** 2
    return 232 + grey_level if grey_dist < cube_dist else cube


def truecolor(hex_color: str) -> str:
    """Build a color escape sequence from a hex color, ignoring its alpha channel.

    An SGR for a "#rrggbb" or "#rrggbbaa" color (the alpha is ignored): 24-bit where the
    terminal takes it, else the nearest of 256 colors.
    """
    h = hex_color.strip().lstrip("#")
    if len(h) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in h):
        raise ValueError(f"not a color: {hex_color!r}")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    if TRUECOLOR:
        return f"\033[38;2;{r};{g};{b}m"
    return f"\033[38;5;{nearest_256(r, g, b)}m"


def palette_from_zed(style: dict[str, Any]) -> Palette:
    """Build a palette from a Zed theme's text, terminal and syntax colors.

    A palette from the `style` of a Zed theme: its text colors, terminal colors and
    syntax colors. Zed's `text` is the terminal foreground, so the prose and code keep
    it and code is told apart by its highlighting.
    """
    syntax = style.get("syntax") or {}

    def color(*keys: str, default: str) -> str:
        """Resolve the first available theme color, falling back to the default."""
        for key in keys:
            value = style.get(key)
            if value is None and key.startswith("syntax."):
                entry = syntax.get(key[len("syntax.") :])
                value = entry.get("color") if isinstance(entry, dict) else None
            if isinstance(value, str) and value:
                return truecolor(value)
        return default

    text = color("text", "terminal.foreground", default="\033[39m")
    muted = color("text.muted", "terminal.dim_foreground", default=_ANSI_DIM)
    return Palette(
        text=text,
        code=text,
        muted=muted,
        accent=color("text.accent", "terminal.ansi.cyan", default=_ANSI_BRIGHT_CYAN),
        red=color("terminal.ansi.red", "error", default=_ANSI_RED),
        green=color("terminal.ansi.green", "success", default=_ANSI_GREEN),
        yellow=color("terminal.ansi.yellow", "warning", default=_ANSI_YELLOW),
        blue=color("terminal.ansi.blue", "info", default=_ANSI_BLUE),
        cyan=color("terminal.ansi.cyan", "hint", default=_ANSI_CYAN),
        keyword=color("syntax.keyword", default=_ANSI_BLUE),
        string=color("syntax.string", default=_ANSI_GREEN),
        number=color("syntax.number", default=_ANSI_YELLOW),
        comment=color("syntax.comment", default=muted),
        diff_add=color(
            "syntax.diff.plus", "version_control.added", default=_ANSI_GREEN
        ),
        diff_del=color(
            "syntax.diff.minus", "version_control.deleted", default=_ANSI_RED
        ),
        banner_face=color("text.accent", "terminal.ansi.blue", default=""),
        banner_shadow=muted,
    )


# Baseline, by Denis Burakov (github.com/xRiskLab/vscode-themes): wrencode's
# look, dark or light by the terminal's background. Prose is the editor text,
# code is drawn the way its editor theme draws Python: identifiers blue,
# keywords red, strings and calls and attributes orange, numbers and constants
# magenta, comments muted, a defined function's name and punctuation in the
# text color. The accent is the cursor and badge blue.
_BASELINE = {
    "accent": "#528bff",
    "red": "#e16d76",
    "green": "#72c45a",
    "yellow": "#d19a66",
    "blue": "#62afef",
    "cyan": "#58b6c2",
    "magenta": "#c678de",
    "comment": "#5c6370",
}
_BASELINE_TEXT = {"dark": "#abb2bf", "light": "#383a42"}


def baseline_palette(background: str) -> Palette:
    """Return the dark or light Baseline palette, defaulting to dark when unknown."""
    c = {k: truecolor(v) for k, v in _BASELINE.items()}
    text = truecolor(_BASELINE_TEXT["light" if background == "light" else "dark"])
    muted = c["comment"]
    return Palette(
        text=text,
        code=c["blue"],
        muted=muted,
        accent=c["accent"],
        red=c["red"],
        green=c["green"],
        yellow=c["yellow"],
        blue=c["blue"],
        cyan=c["cyan"],
        keyword=c["red"],
        string=c["yellow"],
        number=c["magenta"],
        comment=muted,
        diff_add=c["green"],
        diff_del=c["red"],
        call=c["yellow"],
        name=text,
        heading=c["blue"],
        banner_face=c["accent"],
        banner_shadow=muted,
    )


def load_zed_theme(path: str, name: str = "", background: str = "") -> Palette:
    """Load a Zed palette by name, matching appearance or first available theme.

    The palette of a Zed theme file (~/.config/zed/themes/*.json): the theme called
    `name`, else the first one whose appearance matches `background` ("dark" when
    unknown), else the first.
    """
    import json

    try:
        data = json.loads(pathlib.Path(path).expanduser().read_text())
    except (OSError, ValueError) as err:
        raise ValueError(f"could not read the theme {path}: {err}") from err
    themes = data.get("themes") if isinstance(data, dict) else None
    if not isinstance(themes, list) or not themes:
        raise ValueError(f"{path} has no themes in it (a Zed theme file has a list)")
    themes = [
        t for t in themes if isinstance(t, dict) and isinstance(t.get("style"), dict)
    ]
    if name:
        chosen = next((t for t in themes if t.get("name") == name), None)
        if chosen is None:
            names = ", ".join(str(t.get("name")) for t in themes)
            raise ValueError(f"{path} has no theme called {name!r} (it has: {names})")
    else:
        wanted = background or "dark"
        chosen = next((t for t in themes if t.get("appearance") == wanted), themes[0])
    return palette_from_zed(chosen["style"])


def resolve_palette(spec: str, background: str) -> tuple[Palette, str]:
    """Resolve the requested palette, returning a fallback and error when needed.

    The palette in use, and an error to show when WRENCODE_THEME couldn't be followed
    (Baseline is used then). `spec` is "" (Baseline, dark or light by `background`),
    "light" or "dark" (Baseline, that variant), "ansi" (the terminal's own colors), or a
    Zed theme file, with "#Name" choosing one of its themes.
    """
    spec = spec.strip()
    low = spec.lower()
    if low in ("", "light", "dark"):
        return baseline_palette(low or background), ""
    if low == "ansi":
        return ansi_palette(background), ""
    path, _, name = spec.partition("#")
    if path.endswith(".json"):
        try:
            return load_zed_theme(path, name.strip(), background), ""
        except ValueError as err:
            return baseline_palette(background), str(err)
    return baseline_palette(background), (
        f"WRENCODE_THEME={spec!r} is not a theme; use light, dark, ansi, or a Zed theme file"
    )


THEME, THEME_SOURCE = detect_theme()
LIGHT = THEME == "light"
PALETTE, THEME_ERROR = resolve_palette(os.environ.get("WRENCODE_THEME", ""), THEME)
DIM = PALETTE.muted
BLUE, CYAN, GREEN, YELLOW, RED = (
    PALETTE.blue,
    PALETTE.cyan,
    PALETTE.green,
    PALETTE.yellow,
    PALETTE.red,
)
BRIGHT_CYAN = PALETTE.accent
AGENT_TEXT, CODE_TEXT = PALETTE.text, PALETTE.code

# The names the other modules import by value; apply_theme rebinds them there too.
_COLOR_NAMES = (
    "DIM",
    "BLUE",
    "CYAN",
    "GREEN",
    "YELLOW",
    "RED",
    "BRIGHT_CYAN",
    "AGENT_TEXT",
    "CODE_TEXT",
    "AGENT_MARK",
    "TOOL_MARK",
)


def apply_theme(theme: str, source: str = "saved") -> None:
    """Apply the theme to this module and modules that imported its color names.

    Switch to the Baseline variant for `theme` ("light", "dark", or "" to detect again)
    in this module and in every wrencode module that imported the color names, so the
    change shows at once.
    """
    global THEME, THEME_SOURCE, LIGHT, PALETTE, THEME_ERROR
    if theme not in ("light", "dark"):
        theme, source = detect_theme()
    THEME, THEME_SOURCE, LIGHT = theme, source, theme == "light"
    PALETTE, THEME_ERROR = resolve_palette(os.environ.get("WRENCODE_THEME", ""), theme)
    values = {
        "DIM": PALETTE.muted,
        "BLUE": PALETTE.blue,
        "CYAN": PALETTE.cyan,
        "GREEN": PALETTE.green,
        "YELLOW": PALETTE.yellow,
        "RED": PALETTE.red,
        "BRIGHT_CYAN": PALETTE.accent,
        "AGENT_TEXT": PALETTE.text,
        "CODE_TEXT": PALETTE.code,
        "AGENT_MARK": f"{PALETTE.accent}●{RESET}",
        "TOOL_MARK": f"{PALETTE.green}●{RESET}",
    }
    this = sys.modules[__name__]
    for module in [this, *sys.modules.values()]:
        if module is this or (module.__name__ or "").startswith("wrencode."):
            for name in _COLOR_NAMES:
                if hasattr(module, name):
                    setattr(module, name, values[name])


AGENT_MARK = f"{PALETTE.accent}●{RESET}"  # opens every assistant reply
TOOL_MARK = f"{PALETTE.green}●{RESET}"  # opens every tool call: same dot, its own color
_COMPOSE_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_LOADER_MODEL_MAX = 32


def loader_context(backend: str, model: str, activity: str = "thinking") -> str:
    """Describe the current activity and model for the loader label."""
    if model and len(model) > _LOADER_MODEL_MAX:
        keep = _LOADER_MODEL_MAX - 1
        head = max(8, keep // 2)
        m = f"{model[:head]}…{model[-(keep - head) :]}"
    else:
        m = model or backend or "model"
    return f"{activity} · {m}"


def loader_display(step: int, context: str, seconds: int = -1) -> str:
    """Render one loader frame with optional elapsed time and cancellation hint.

    Render one animated loader frame: the context, how long it has been, and the way out
    (seconds < 0 leaves both off).
    """
    sym = _COMPOSE_FRAMES[step % len(_COMPOSE_FRAMES)]
    tail = f" · {seconds}s · esc to cancel" if seconds >= 0 else ""
    if not colors_enabled():
        return f"{sym} {context}{tail}"
    return f"{BRIGHT_CYAN}{sym}{RESET} {DIM}{context}{tail}{RESET}"


def colors_enabled() -> bool:
    """Return True when ANSI styling should be applied.

    Precedence mirrors CPython's private _colorize.can_colorize:
    PYTHON_COLORS > NO_COLOR > FORCE_COLOR > TERM=dumb > isatty.
    """
    if (py_colors := os.environ.get("PYTHON_COLORS")) in {"0", "1"}:
        return py_colors == "1"
    if "NO_COLOR" in os.environ:
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty()


# C0 controls except \t and \n, DEL, the C1 controls, and the Unicode bidi
# overrides, embeddings and isolates that reorder what a line appears to say.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def visible(text: str) -> str:
    r"""Render control characters visibly so untrusted text cannot alter the terminal.

    Show control characters as ^X (Escape as ^[), C1 controls and bidi overrides as \x85
    / \u202e, instead of letting the terminal act on them.

    Model output, file contents and command output are untrusted; a carriage return or
    escape sequence in them could redraw the screen or hide part of a command from the
    approval prompt, and a right-to-left override could make `rm -rf /` read as
    something else.
    """

    def show(m: re.Match[str]) -> str:
        """Render a control character as visible text instead of executing it."""
        ch = m.group()
        if ch == "\x7f":
            return "^?"
        if ord(ch) < 0x20:
            return f"^{chr(ord(ch) ^ 0x40)}"
        if ord(ch) < 0x100:
            return f"\\x{ord(ch):02x}"
        return f"\\u{ord(ch):04x}"

    return _CONTROL_CHARS.sub(show, text)


# What a failure means and what to do about it, for the usual ones. The raw
# message stays available under WRENCODE_DEBUG.
_ERROR_HINTS: tuple[tuple[str, str], ...] = (
    (
        r"HTTP 401|invalid x-api-key|authentication_error",
        "The API key was rejected. Run /configure to enter a new one.",
    ),
    (
        r"HTTP 403",
        "The key does not have access to this model or workspace. Check it in the provider's console, or run /configure.",
    ),
    (
        r"HTTP 404|not_found_error",
        "The model id was not found for this backend. Run /model to pick one.",
    ),
    (
        r"HTTP 429|rate_limit",
        "The provider is rate limiting this key. Wait a moment and send again.",
    ),
    (r"HTTP 529|overloaded", "The provider is overloaded. Try again shortly."),
    (r"HTTP 5\d\d", "The provider had an internal error. Try again shortly."),
    (
        r"context_length|too many tokens|prompt is too long|maximum context",
        "The conversation no longer fits the model's window. /compact summarizes it, /clear starts over.",
    ),
    (
        r"credit|billing|insufficient_quota",
        "The account is out of credit. Top it up in the provider's console.",
    ),
    (
        r"Connection refused|Name or service not known|nodename nor servname|Temporary failure in name resolution",
        "Could not reach the provider: check the network, proxy, or the local server's address.",
    ),
    (
        r"timed out|TimeoutError",
        "The request timed out. Try again; WRENCODE_HTTP_TIMEOUT raises the limit.",
    ),
    (
        r"CERTIFICATE_VERIFY_FAILED|SSL",
        "TLS verification failed, usually a proxy in the way: point SSL_CERT_FILE at its certificate bundle.",
    ),
)


def explain_error(message: str) -> str:
    """One sentence on what went wrong and the next step, or '' for an unknown error."""
    for pattern, hint in _ERROR_HINTS:
        if re.search(pattern, message, re.IGNORECASE):
            return hint
    return ""


def print_error(message: str) -> None:
    """Print a failure and next step, including raw details when useful or requested.

    Report a failure as a sentence and a next step; the raw text follows when it adds
    something, or under WRENCODE_DEBUG in full.
    """
    message = visible(message)
    hint = explain_error(message)
    if not hint:
        print(f"{RED}Error: {message}{RESET}")
        return
    print(f"{RED}Error: {hint}{RESET}")
    if os.environ.get("WRENCODE_DEBUG"):
        print(f"{DIM}{message}{RESET}")
    else:
        head = message.split("\n", 1)[0]
        print(f"{DIM}{head[:160]}{'…' if len(head) > 160 else ''}{RESET}")


def print_system(text: str, *, end: str = "\n") -> None:
    """Print plain-text feedback for slash commands and configuration changes.

    Print slash-command / configure feedback: plain text, so it reads as a reply rather
    than a banner (the ❯ prompt and tool lines carry the color).
    """
    if sys.stdout.isatty():
        sys.stdout.write("\r")
    sys.stdout.write(f"{text}{end}")
    sys.stdout.flush()


_INPUT_HISTORY: list[str] = []

# Slash commands shown in the completion menu and /help, in display order.
SLASH_COMMANDS: dict[str, str] = {
    "/model": "switch model (or /model <id>)",
    "/backend": "switch backend and model",
    "/connection": "list or switch named connections",
    "/configure": "same as /backend",
    "/compact": "summarize history to free context",
    "/new": "start a new conversation; the current one is kept",
    "/sessions": "list this project's conversations",
    "/resume": "continue an earlier session: pick one, or /resume <id>",
    "/search": "find a past session by its words: /search <text>",
    "/sync": "copy this project's history to the mirror now",
    "/usage": "token usage and spend: this turn and the session",
    "/permissions": "rules that allow or deny actions without asking",
    "/theme": "dark or light colors (or /theme auto)",
    "/mcp": "MCP servers and their tools (/mcp reload reconnects)",
    "/help": "list commands",
    "/quit": "save history and exit",
}
# Short aliases: accepted and highlighted, but kept out of the menu.
SLASH_ALIASES: dict[str, str] = {
    "/clear": "/new",
    "/c": "/new",
    "/q": "/quit",
    "/exit": "/quit",
}
MAX_SLASH_MENU = 15


def slash_matches(text: str) -> list[str]:
    """Commands that complete the /prefix being typed (empty once args start)."""
    if not text.startswith("/") or " " in text:
        return []
    return [c for c in SLASH_COMMANDS if c.startswith(text)][:MAX_SLASH_MENU]


def _is_slash_command(token: str) -> bool:
    """Return whether the token names a supported slash command or alias."""
    return token in SLASH_COMMANDS or token in SLASH_ALIASES


def _default_slash_sel(text: str, matches: list[str]) -> int:
    """Choose the initial completion highlight, resolving aliases to their targets."""
    target = SLASH_ALIASES.get(text, "")
    return matches.index(target) if target in matches else 0


def format_input_line(text: str) -> str:
    """Render the ❯ prompt line; a known /command (or its prefix) is bold cyan."""
    if not colors_enabled():
        return f"❯ {text}"
    prompt = f"{BRIGHT_CYAN}❯{RESET} "
    cmd, _, rest = text.partition(" ")
    if not (_is_slash_command(cmd) or (not rest and slash_matches(cmd))):
        return prompt + text
    s = f"{BOLD}{BRIGHT_CYAN}"
    line = prompt + s + cmd + RESET
    if rest:
        line += " " + rest
    return line


def _read_input_char(fd: int) -> str:
    """Read one UTF-8 character from fd (raw/cbreak mode)."""
    first = os.read(fd, 1)
    if not first:
        return ""
    extra = 0
    lead = first[0]
    if lead & 0x80:
        if lead & 0xE0 == 0xC0:
            extra = 1
        elif lead & 0xF0 == 0xE0:
            extra = 2
        elif lead & 0xF8 == 0xF0:
            extra = 3
    if extra:
        first += os.read(fd, extra)
    return first.decode("utf-8", errors="replace")


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_LAST_CURSOR_ROW = 0  # the input block's row the cursor was left on by the last draw


def _cols() -> int:
    """Return the terminal width, with a minimum of twenty columns."""
    import shutil

    return max(shutil.get_terminal_size().columns, 20)


def _rows_of(length: int, width: int) -> int:
    """How many terminal rows `length` cells occupy (a full row stays one row)."""
    return max(1, -(-length // width))


def _redraw_input_line(
    text: str,
    matches: list[str] | None = None,
    sel: int = 0,
    hint: str = "",
    cursor: int | None = None,
    prompt: str | None = None,
) -> None:
    """Redraw multiline input and completions, restoring the editing cursor.

    Redraw the input, which may span lines, plus a completion menu or a hint below it,
    and put the cursor back at `cursor` (the end by default).

    The first line carries the prompt (the ❯ by default), continuation lines a two-space
    margin. Rows are counted with wrapping so the cursor lands right on long lines too;
    `_LAST_CURSOR_ROW` remembers where it was left so the next draw can climb back to
    the top of the block before clearing it.
    """
    global _LAST_CURSOR_ROW
    width = _cols()
    lines = text.split("\n")
    first = format_input_line(lines[0]) if prompt is None else prompt + lines[0]
    rendered = [first] + [f"  {ln}" for ln in lines[1:]]
    cur = len(text) if cursor is None else cursor
    # Which logical line the cursor is on, and its offset in it.
    line_no, offset = 0, cur
    for ln in lines:
        if offset <= len(ln):
            break
        offset -= len(ln) + 1
        line_no += 1
    rows_before = sum(_rows_of(2 + len(ln), width) for ln in lines[:line_no])
    cur_row, cur_col = divmod(2 + offset, width)
    if cur_col == 0 and offset and (2 + offset) % width == 0:
        cur_row, cur_col = cur_row - 1, width  # sits at the row's edge, pending wrap
    cursor_row = rows_before + cur_row
    total_rows = sum(_rows_of(2 + len(ln), width) for ln in lines)

    out = (f"\033[{_LAST_CURSOR_ROW}A" if _LAST_CURSOR_ROW else "") + "\r\033[J"
    out += "\n".join(rendered)
    below = len(matches or [])
    for i, cmd in enumerate(matches or []):
        desc = SLASH_COMMANDS.get(cmd, "")
        if not colors_enabled():
            out += f"\n{'>' if i == sel else ' '} {cmd:<12} {desc}"
        elif i == sel:
            out += f"\n  {BOLD}{BRIGHT_CYAN}{cmd:<12}{RESET} {desc}"
        else:
            out += f"\n  {DIM}{cmd:<12} {desc}{RESET}"
    if hint and not matches:
        out += f"\n  {DIM}{hint}{RESET}" if colors_enabled() else f"\n  {hint}"
        below = 1
    up = (total_rows - 1 - cursor_row) + below
    if up:
        out += f"\033[{up}A"
    out += "\r" + (f"\033[{cur_col}C" if cur_col else "")
    _LAST_CURSOR_ROW = cursor_row
    sys.stdout.write(out)
    sys.stdout.flush()


def _read_tty_key(fd: int, unknown: str = "esc") -> str:
    """Read a printable character, named editing key or bracketed paste.

    A complete key sequence with no name here (Page Up, F5, a focus report)
    is returned as `unknown`.

    Read one key: printable text, or a name for the editing keys (up, down, left, right,
    home, end, delete, backspace, enter, alt_enter, esc, ctrl_*), or 'paste:' followed
    by a bracketed paste's text.
    """
    ch = _read_input_char(fd)
    if not ch:
        return ""
    if ch == "\x1b":
        if not select.select([fd], [], [], 0.02)[0]:
            return "esc"
        seq = os.read(fd, 1)
        if seq in (b"\r", b"\n"):
            return "alt_enter"
        if not seq:
            return "esc"  # the input ended after it
        if seq not in (b"[", b"O"):
            return unknown  # Alt and a letter
        if not select.select([fd], [], [], 0.02)[0]:
            return "esc"
        code = os.read(fd, 1)
        # ESC [ 1 ~, ESC [ 3 ~, ESC [ 1 ; 5 C: digits and ; up to the final byte
        while code[-1:].isdigit() or code[-1:] == b";":
            if not select.select([fd], [], [], 0.02)[0]:
                return "esc"
            code += os.read(fd, 1)
        if code == b"200~":  # bracketed paste: everything up to ESC [ 201 ~
            return "paste:" + _read_paste(fd)
        if code not in _CSI_KEYS and b";" in code:  # a modifier: 1;5C is Ctrl+Right
            code = code.split(b";")[-1][-1:]
        return _CSI_KEYS.get(code, unknown)
    if ch in "\r\n":
        return "enter"
    if ch in ("\x7f", "\x08"):
        return "backspace"
    return _CTRL_KEYS.get(ch, ch)


def _read_paste(fd: int) -> str:
    """Read a bracketed paste and normalize its line endings."""
    buf = b""
    end = b"\x1b[201~"
    while not buf.endswith(end):
        if not select.select([fd], [], [], 2.0)[0]:
            break
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        buf += chunk
    text = buf.removesuffix(end)
    return (
        text.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    )


_CSI_KEYS = {
    b"A": "up",
    b"B": "down",
    b"C": "right",
    b"D": "left",
    b"H": "home",
    b"F": "end",
    b"1~": "home",
    b"4~": "end",
    b"7~": "home",
    b"8~": "end",
    b"3~": "delete",
}
_CTRL_KEYS = {
    "\x03": "ctrl_c",
    "\x04": "ctrl_d",
    "\x01": "home",
    "\x05": "end",
    "\x17": "ctrl_w",
    "\x15": "ctrl_u",
    "\x0b": "ctrl_k",
}


class LineEditor:
    """The input buffer and what each key does to it; no terminal of its own.

    The text can span lines: a backslash before Enter, Alt+Enter, or a pasted
    newline continues on the next line, plain Enter submits. ↑ and ↓ move
    between lines, or through the input history from the first and last line.
    `apply(key)` returns the submitted text, or None to keep editing; it raises
    KeyboardInterrupt on Ctrl+C and EOFError on Ctrl+D with nothing typed.
    """

    def __init__(self, *, history: bool = False, complete: bool = False) -> None:
        """Initialize the input buffer, cursor, history navigation and completion state."""
        self.buf: list[str] = []
        self.cur = 0
        self.sel = 0
        self.history = history
        self.complete = complete
        self.hist_idx = len(_INPUT_HISTORY)

    @property
    def text(self) -> str:
        """Return the current input buffer as text."""
        return "".join(self.buf)

    def matches(self) -> list[str]:
        """Return slash-command completions for a single-line input buffer."""
        return (
            slash_matches(self.text) if self.complete and "\n" not in self.text else []
        )

    def set(self, text: str) -> None:
        """Replace the input buffer and move the cursor to its end."""
        self.buf = list(text)
        self.cur = len(self.buf)

    def _insert(self, text: str) -> None:
        """Insert text at the cursor and refresh the completion selection."""
        self.buf[self.cur : self.cur] = list(text)
        self.cur += len(text)
        self.sel = _default_slash_sel(self.text, self.matches())

    def _line_bounds(self) -> tuple[int, int]:
        """Start and end offsets of the line the cursor is on."""
        start = self.text.rfind("\n", 0, self.cur) + 1
        end = self.text.find("\n", self.cur)
        return start, (len(self.buf) if end < 0 else end)

    def apply(self, key: str) -> str | None:
        """Apply an editing key and return submitted text only on Enter."""
        matches = self.matches()
        if key == "enter":
            if self.buf and self.cur == len(self.buf) and self.buf[-1] == "\\":
                self.buf[-1] = "\n"  # a backslash before Enter continues the line
                return None
            text = self.text.strip()
            if matches:  # the menu is honest: Enter runs the highlighted one
                text = matches[min(self.sel, len(matches) - 1)]
            return text
        if key == "alt_enter":
            self._insert("\n")
            return None
        if key.startswith("paste:"):
            self._insert(key[6:])
            return None
        if matches and key in {"\t", "right"}:
            self.set(matches[min(self.sel, len(matches) - 1)])
            self.sel = 0
            return None
        if matches and key in {"up", "down"}:
            step = -1 if key == "up" else 1
            self.sel = (min(self.sel, len(matches) - 1) + step) % len(matches)
            return None
        if key == "backspace":
            if self.cur:
                del self.buf[self.cur - 1]
                self.cur -= 1
                self.sel = _default_slash_sel(self.text, self.matches())
            return None
        if key == "delete":
            if self.cur < len(self.buf):
                del self.buf[self.cur]
            return None
        if key == "left":
            self.cur = max(self.cur - 1, 0)
            return None
        if key == "right":
            self.cur = min(self.cur + 1, len(self.buf))
            return None
        if key in {"home", "end"}:
            start, end = self._line_bounds()
            self.cur = start if key == "home" else end
            return None
        if key == "ctrl_w":  # delete the word before the cursor
            start = self.cur
            while start and self.buf[start - 1] == " ":
                start -= 1
            while start and self.buf[start - 1] not in " \n":
                start -= 1
            del self.buf[start : self.cur]
            self.cur = start
            return None
        if key == "ctrl_u":  # delete to the start of the line
            start, _ = self._line_bounds()
            del self.buf[start : self.cur]
            self.cur = start
            return None
        if key == "ctrl_k":  # delete to the end of the line
            _, end = self._line_bounds()
            del self.buf[self.cur : end]
            return None
        if key == "ctrl_c":
            raise KeyboardInterrupt
        if key == "ctrl_d":
            if not self.buf:
                raise EOFError
            return None
        if key in {"up", "down"}:
            start, end = self._line_bounds()
            if key == "up" and start > 0:  # a line above: move to it
                col = self.cur - start
                prev_start = self.text.rfind("\n", 0, start - 1) + 1
                self.cur = min(prev_start + col, start - 1)
                return None
            if key == "down" and end < len(self.buf):
                col = self.cur - start
                next_end = self.text.find("\n", end + 1)
                next_end = len(self.buf) if next_end < 0 else next_end
                self.cur = min(end + 1 + col, next_end)
                return None
            if not self.history:
                return None
            if key == "up" and self.hist_idx > 0:
                self.hist_idx -= 1
                self.set(_INPUT_HISTORY[self.hist_idx])
            elif key == "down" and self.hist_idx < len(_INPUT_HISTORY):
                self.hist_idx += 1
                self.set(
                    _INPUT_HISTORY[self.hist_idx]
                    if self.hist_idx < len(_INPUT_HISTORY)
                    else ""
                )
            return None
        if key == "esc":
            return None
        if len(key) == 1 and (key.isprintable() or key == "\t"):
            self._insert(key)
        return None


def _read_tty_line(
    prompt: str,
    *,
    history: bool = False,
    redraw: Any | None = None,
    complete: bool = False,
    hint: Callable[[str], str] | None = None,
) -> str:
    """Read input in cbreak mode with the LineEditor's keys; see LineEditor.

    With complete=True, typing a /prefix shows matching slash commands below
    the line: ↑↓ pick, Tab or → fills in, Enter runs the highlighted one.
    `hint(text)` returns a dim line to show under what's typed (empty for none);
    it is asked again on every keystroke, so it should be cheap. Pastes keep
    their line breaks (bracketed paste is enabled while reading).
    """
    global _LAST_CURSOR_ROW
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    editor = LineEditor(history=history, complete=complete)

    def _hint() -> str:
        """Return a contextual hint for nonempty input that is not a slash command."""
        text = editor.text
        if hint is None or not text or text.startswith("/"):
            return ""
        return hint(text)

    def _redraw() -> None:
        """Redraw the input using the supplied callback or the terminal editor."""
        if redraw is not None:
            redraw(editor.text)
        elif complete:
            _redraw_input_line(
                editor.text, editor.matches(), editor.sel, _hint(), editor.cur
            )
        else:
            _redraw_input_line(editor.text, cursor=editor.cur, prompt=prompt)

    _LAST_CURSOR_ROW = 0
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\033[?2004h")  # bracketed paste on
        sys.stdout.flush()
        _redraw()
        while True:
            if not select.select([fd], [], [], None)[0]:
                continue
            key = _read_tty_key(fd)
            if not key:
                raise EOFError
            try:
                submitted = editor.apply(key)
            except (KeyboardInterrupt, EOFError):
                sys.stdout.write("\n")
                sys.stdout.flush()
                raise
            if submitted is not None:
                # Leave the final text on screen without the menu or hint.
                if redraw is None:
                    _redraw_input_line(
                        submitted if complete else editor.text,
                        prompt=None if complete else prompt,
                    )
                sys.stdout.write("\n")
                sys.stdout.flush()
                return submitted
            _redraw()
    finally:
        sys.stdout.write("\033[?2004l")
        sys.stdout.flush()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _remember_input(text: str) -> None:
    """Remember nonempty input without duplicating the last history entry."""
    if text and (not _INPUT_HISTORY or _INPUT_HISTORY[-1] != text):
        _INPUT_HISTORY.append(text)


def _read_user_input_interactive(hint: Callable[[str], str] | None = None) -> str:
    """TTY line editor with live slash-command coloring and history."""
    text = _read_tty_line("", history=True, complete=True, hint=hint)
    _remember_input(text)
    return text


# The running loader (a _Spinner in the app), if any: prompts take it off the
# line while they read, so the question and the answer stay readable.
_LOADER: Any = None


def set_loader(handle: Any) -> None:
    """Register the loader that approval prompts pause and resume."""
    global _LOADER
    _LOADER = handle


@contextlib.contextmanager
def loader_paused() -> Generator[None]:
    """Pause the running loader for a prompt; nests."""
    handle = _LOADER
    if handle is not None:
        handle.pause()
    try:
        yield
    finally:
        if handle is not None:
            handle.resume()


@overload
def ask_line(prompt: str) -> str:
    """Without `cancel` the answer is always text."""


@overload
def ask_line(prompt: str, *, cancel: Literal[False]) -> str:
    """Without `cancel` the answer is always text."""


@overload
def ask_line(prompt: str, *, cancel: Literal[True]) -> str | None:
    """With `cancel`, None means Escape."""


def ask_line(prompt: str, *, cancel: bool = False) -> str | None:
    """Read one short answer at a plain prompt (y/n questions at startup).

    With `cancel`, Escape returns None where the terminal can be read key by
    key; without it there is no Escape and the answer is always text.
    """
    shown = f"{BRIGHT_CYAN}❯{RESET} {prompt}" if colors_enabled() else f"❯ {prompt}"
    with loader_paused():
        try:
            if cancel:
                try:
                    return _read_keys(shown, echo=True)
                except _NoTerminal:
                    pass
                except KeyboardInterrupt:
                    return ""  # the line was already ended
            return input(shown)
        except (EOFError, KeyboardInterrupt):
            print()
            return ""


def _columns(text: str) -> int:
    """Count the screen columns text takes: two for wide characters, none for marks."""
    return sum(
        0
        if unicodedata.combining(c)
        else 2
        if unicodedata.east_asian_width(c) in "WF"
        else 1
        for c in text
    )


class _NoTerminal(Exception):
    """The terminal cannot be read key by key here."""


def _read_keys(prompt: str, echo: bool) -> str | None:
    """Read one line key by key; None means Escape. Raises _NoTerminal.

    Enter ends it, Backspace and Ctrl+U edit, Ctrl+C interrupts as anywhere
    else. With `echo` the text is shown as it is typed.
    """
    try:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise OSError
        import termios
        import tty

        fd = sys.stdin.fileno()
    except (ImportError, OSError, ValueError):
        raise _NoTerminal from None
    try:
        old = termios.tcgetattr(fd)
    except termios.error:  # it says it is a terminal, and cannot be set as one
        raise _NoTerminal from None

    def show(text: str) -> None:
        """Write to the screen at once, when the line is being echoed."""
        if echo:
            sys.stdout.write(text)
            sys.stdout.flush()

    sys.stdout.write(prompt)
    sys.stdout.flush()
    typed = ""
    try:
        # TCSADRAIN, not the default flush: what was typed before the prompt
        # appeared is still the answer, as it is at a plain input().
        tty.setcbreak(fd, termios.TCSADRAIN)
        while True:
            # A key with no meaning here is ignored, not taken for Escape.
            key = _read_tty_key(fd, unknown="other")
            if key == "enter":
                return typed.strip()
            if key in ("esc", "ctrl_d", ""):
                return None
            if key == "ctrl_c":
                raise KeyboardInterrupt
            if key == "backspace":
                kept = typed[:-1]
            elif key == "ctrl_u":
                kept = ""
            elif key == "ctrl_w":
                kept = typed.rstrip()
                kept = kept[: kept.rfind(" ") + 1]
            else:
                kept = None
            if kept is not None:
                show("\b \b" * (_columns(typed) - _columns(kept)))
                typed = kept
            elif key.startswith("paste:"):
                added = "".join(c for c in key[6:] if c.isprintable())
                show(added)
                typed += added
            elif len(key) == 1 and key.isprintable():
                show(key)
                typed += key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print()


def ask_secret(prompt: str) -> str | None:
    """Read a key without showing it. None means Escape: go back.

    Where the terminal cannot be read key by key (no terminal, Windows), this
    is getpass, and only Enter on an empty line goes back.
    """
    import getpass

    try:
        return _read_keys(prompt, echo=False)
    except _NoTerminal:
        return getpass.getpass(prompt).strip()


def ask_text(prompt: str) -> str | None:
    """Read a short answer that is shown as typed. None means Escape: go back.

    Where the terminal cannot be read key by key this is input(), and there
    is no Escape: what Enter on an empty line means is up to the caller.
    """
    try:
        return _read_keys(prompt, echo=True)
    except _NoTerminal:
        return input(prompt).strip()


def read_feedback_line() -> str:
    """Read decline feedback after choosing n in the approval picker."""
    with loader_paused():
        if sys.stdin.isatty() and sys.stdout.isatty():
            sys.stdout.write(f"\n{YELLOW}What should I do differently?{RESET}\n")
            sys.stdout.flush()
            return _read_tty_line(f"{BRIGHT_CYAN}❯{RESET} ")
        prompt = f"{YELLOW}What should I do differently?{RESET} "
        return input(prompt).strip()


def read_user_input(hint: Callable[[str], str] | None = None) -> str:
    """Read one line from the ❯ prompt with live slash-command coloring.

    On a terminal, `hint(text)` supplies a dim line shown under the input as it
    is typed (see _read_tty_line); it is ignored when stdin is a pipe.
    """
    if sys.stdin.isatty() and sys.stdout.isatty():
        return _read_user_input_interactive(hint)

    if colors_enabled():
        sys.stdout.write(f"{BRIGHT_CYAN}❯{RESET} ")
    else:
        sys.stdout.write("❯ ")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.rstrip("\r\n").strip()


# Set by confirm() when the user chooses "allow all" for the rest of the session.
SESSION_AUTO_APPROVE: bool = False
# Set by run_headless(): there's no one to ask, so confirm() declines instead of prompting.
HEADLESS: bool = False

# Escape (or Ctrl+C during a turn) sets this so the agent loop returns to the prompt.
_CANCEL_REQUESTED = threading.Event()
_LISTENER_STOP = threading.Event()


class UserCancelled(Exception):
    """Raised when the user presses Escape or Ctrl+C during an agent turn."""


# "WRENCODE" in the ANSI Shadow figlet font. Block faces get a sky-to-deep-blue
# gradient down the rows and the box-drawing shadow a darker blue (256-color).
_BANNER_ROWS = (
    "██╗    ██╗██████╗ ███████╗███╗   ██╗ ██████╗ ██████╗ ██████╗ ███████╗",
    "██║    ██║██╔══██╗██╔════╝████╗  ██║██╔════╝██╔═══██╗██╔══██╗██╔════╝",
    "██║ █╗ ██║██████╔╝█████╗  ██╔██╗ ██║██║     ██║   ██║██║  ██║█████╗",
    "██║███╗██║██╔══██╗██╔══╝  ██║╚██╗██║██║     ██║   ██║██║  ██║██╔══╝",
    "╚███╔███╔╝██║  ██║███████╗██║ ╚████║╚██████╗╚██████╔╝██████╔╝███████╗",
    " ╚══╝╚══╝ ╚═╝  ╚═╝╚══════╝╚═╝  ╚═══╝ ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝",
)
_BANNER_FACES = (117, 111, 75, 69, 33, 27)
_BANNER_SHADOW = 25


def render_banner(color: bool) -> str:
    """Return the startup banner, colored when color is True."""
    if not color:
        return "\n".join(_BANNER_ROWS)
    shade = PALETTE.banner_shadow or f"\033[38;5;{_BANNER_SHADOW}m"
    lines = []
    for row, face in zip(_BANNER_ROWS, _BANNER_FACES):
        tint = PALETTE.banner_face or f"\033[38;5;{face}m"
        runs = re.sub(
            r"█+|[^█ ]+",
            lambda m, tint=tint: (tint if m[0][0] == "█" else shade) + m[0],
            row,
        )
        lines.append(runs + RESET)
    return "\n".join(lines)


def _cancel_listener() -> None:
    """Watch stdin for Escape while a blocking agent operation runs."""
    if not sys.stdin.isatty():
        return
    # Without termios or a raw-capable stdin we only lose Escape-to-cancel.
    with contextlib.suppress(Exception):
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not _LISTENER_STOP.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                ch = os.read(fd, 1).decode("utf-8", errors="replace")
                if ch == "\x1b":
                    _CANCEL_REQUESTED.set()
                    break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


@contextlib.contextmanager
def cancel_watch() -> Any:
    """Enable Escape-to-cancel for the duration of a blocking operation."""
    if not sys.stdin.isatty():
        yield
        return
    _CANCEL_REQUESTED.clear()
    _LISTENER_STOP.clear()
    listener = threading.Thread(target=_cancel_listener, daemon=True)
    listener.start()
    try:
        yield
    finally:
        _LISTENER_STOP.set()
        listener.join(timeout=0.5)


def check_cancelled() -> None:
    """Raise UserCancelled if the user (or this agent's parallel batch) cancelled."""
    batch = getattr(_AGENT_LOCAL, "cancel", None)
    if _CANCEL_REQUESTED.is_set() or (batch is not None and batch.is_set()):
        raise UserCancelled()


def confirm(
    action: str = "", question: str = "", subject: str = "", ask: bool = True
) -> str:
    """Prompt for approval. Returns 'ok' or a cancellation message for the agent.

    `question` is the one line asked ("Apply to app.py?"); `action` names the
    tool (bash, edit, write) and `subject` what it acts on (the command or the
    path), which the permission rules are matched against: a deny rule refuses
    without asking, an allow rule approves without asking. Otherwise Enter/y
    approves once; ``a`` approves all remaining actions this session; ``s``
    saves a rule so this kind of action never asks again; ``n`` declines and
    asks what to do differently. Auto-approve via WRENCODE_AUTO_APPROVE / --yes
    enables headless use and subagents. `ask=False` (a read-only tool) applies
    the rules and then approves without a prompt.
    """
    rules = permissions.ACTIVE
    rule = rules.check(action, subject) if rules is not None and subject else None
    question = visible(question)
    label = visible(
        f"{action} {subject}".strip()[:120] if subject else (action or "action")
    )
    if rule is not None and rule.effect == "deny":
        print(f"{YELLOW}⊘ {label} [denied by rule {rule}]{RESET}")
        return (
            f"cancelled: denied by the permission rule {rule} ({rule.source}). "
            "Do what you can without it and say what is left to do."
        )
    if rule is not None:
        print(f"{DIM}✓ {label} [allowed by rule {rule}]{RESET}")
        return "ok"
    if not ask:
        return "ok"
    if (
        os.environ.get("WRENCODE_AUTO_APPROVE", "").lower() in ("1", "true", "yes")
        or SESSION_AUTO_APPROVE
    ):
        label = action or "action"
        print(f"{DIM}⚠ {label} [auto-approved]{RESET}")
        return "ok"
    if HEADLESS:
        print(f"{DIM}⚠ {action or 'action'} [declined: headless without --yes]{RESET}")
        return (
            "cancelled: running headless without --yes, so this action can't be "
            "approved. Do what you can without it and say what is left to do."
        )
    if _agent_tag():
        return _confirm_from_subagent(action, question, subject)
    return _confirm_prompt(question, action, subject)


# One approval prompt at a time across parallel subagents.
_APPROVAL_LOCK = threading.Lock()
# The Escape listener of the running parallel batch, paused while a prompt reads stdin.
PARALLEL_ESC: _EscWatch | None = None


def _confirm_from_subagent(action: str, question: str = "", subject: str = "") -> str:
    """Ask for approval on behalf of a parallel subagent.

    Prompts take turns, the Escape listener lets go of stdin, and the other
    agents' output is held until the answer is in, so the prompt stays readable.
    """
    with _APPROVAL_LOCK:
        check_cancelled()
        out = sys.stdout if isinstance(sys.stdout, _AgentStdout) else None
        esc = PARALLEL_ESC
        if out is not None:
            out.hold()
        if esc is not None:
            esc.stop()
        try:
            detail = getattr(_AGENT_LOCAL, "last_action", "") or action
            print(f"{YELLOW}[{_agent_tag()}] needs approval:{RESET} {detail}")
            return _confirm_prompt(question, action, subject)
        finally:
            if esc is not None:
                esc.start()
            if out is not None:
                out.release()


def _confirm_prompt(question: str = "", action: str = "", subject: str = "") -> str:
    """Prompt for approval, an allow rule or refusal on an interactive terminal."""
    with loader_paused():
        return _confirm_prompt_lines(question, action, subject)


def _confirm_prompt_lines(question: str, action: str, subject: str) -> str:
    """Read an approval choice, optionally saving an allow rule for later calls."""
    global SESSION_AUTO_APPROVE
    ask = visible(question) or "Allow this?"
    offer = (
        permissions.suggest(action, subject)
        if permissions.ACTIVE is not None and action in permissions.TOOLS and subject
        else ""
    )
    shown = visible(offer)
    if len(shown) > 60:
        shown = shown[:57] + "…"
    keys = "Enter yes · a always · " + (f"s allow {shown} · " if offer else "") + "n no"
    print(
        f"{BOLD}{ask}{RESET}  {DIM}{keys}{RESET}"
        if colors_enabled()
        else f"{ask}  {keys}"
    )
    while True:
        try:
            choice = input(f"{BLUE}❯{RESET} ").strip().lower()
        except KeyboardInterrupt:
            print()
            return "cancelled: user interrupted"
        if choice in ("", "y", "yes"):
            return "ok"
        if choice in ("a", "all"):
            SESSION_AUTO_APPROVE = True
            print(f"{DIM}Auto-approving remaining actions this session.{RESET}")
            return "ok"
        if choice in ("s", "save") and offer and permissions.ACTIVE is not None:
            rule = permissions.ACTIVE.add(offer, "allow", "local")
            print(
                f"{DIM}Saved {visible(str(rule))} for this project; it won't ask again "
                f"(/permissions lists and removes rules).{RESET}"
            )
            return "ok"
        if choice in ("n", "no"):
            try:
                feedback = read_feedback_line()
            except KeyboardInterrupt:
                print()
                return "cancelled: user interrupted"
            if feedback:
                return f"cancelled: user declined — {feedback}"
            return "cancelled: user declined without instructions"
        print(f"{DIM}Choose Enter, a, {'s, ' if offer else ''}or n.{RESET}")


# Lightweight, language-agnostic code coloring — no pygments, keeps the binary lean.
_KEYWORDS = (
    "def|class|return|import|from|if|elif|else|for|while|try|except|finally|with|"
    "as|in|not|and|or|is|lambda|yield|async|await|pass|break|continue|raise|global|"
    "nonlocal|assert|del|const|let|var|function|export|default|new|this|fn|match|"
    "struct|enum|pub|use|mut|public|private|static|void|type|interface|impl|where|"
    "switch|case|do|typeof|instanceof|throw|catch|extends|implements"
)
_CODE_TOKEN = re.compile(
    r"(?P<comment>#[^\n]*|//[^\n]*)"
    r"|(?P<string>\"\"\"[\s\S]*?\"\"\"|\"[^\"\n]*\"|'[^'\n]*'|`[^`\n]*`)"
    r"|(?P<deco>@[A-Za-z_][\w.]*)"
    r"|(?P<num>\b(?:\d[\d_.]*|True|False|None|true|false|null|nil)\b)"
    r"|(?P<defname>(?<=\bdef )[A-Za-z_]\w*)"
    rf"|(?P<kw>\b(?:{_KEYWORDS})\b)"
    r"|(?P<call>[A-Za-z_]\w*(?=\())"
    r"|(?P<attr>(?<=\.)[A-Za-z_]\w*)"
    r"|(?P<punct>[^\w\s]+)"
)


def _highlight_code(code: str, base: str = "") -> str:
    """Highlight code tokens with the Baseline palette, restoring the base color.

    Color a code block the way Baseline colors code (best-effort, any language):
    comments muted, strings and calls and attributes orange, keywords red, numbers,
    constants and decorators magenta, a defined function's name and punctuation in the
    text color, and everything else (identifiers) in `base`, the code color, which is
    restored after every token.
    """

    def color(m: re.Match[str]) -> str:
        """Color a matched code token according to its syntax group."""
        g = m.lastgroup
        tint = {
            "comment": PALETTE.comment,
            "string": PALETTE.string,
            "deco": PALETTE.number,
            "num": PALETTE.number,
            "kw": PALETTE.keyword,
            "defname": PALETTE.name or base,
            "call": PALETTE.call or base,
            "attr": PALETTE.call or base,
            "punct": PALETTE.name or base,
        }.get(g or "", "")
        if not tint:
            return m.group()
        return f"{tint}{m.group()}{RESET}{base}"

    return _CODE_TOKEN.sub(color, code)


def print_diff(label: str, before: str, after: str, limit: int = 40) -> None:
    """Show a labeled unified diff with two context lines and colored changes.

    Show what a change does to a file: a unified diff with two lines of context, removed
    lines red, added lines green, each hunk headed by `label:line`.
    """
    import difflib

    out: list[str] = []
    for line in difflib.unified_diff(
        before.splitlines(), after.splitlines(), lineterm="", n=2
    ):
        if line.startswith(("---", "+++")):
            continue
        shown = visible(line)
        if line.startswith("@@"):
            m = re.match(r"@@ -(\d+)", line)
            out.append(f"{DIM}@@ {visible(label)}:{m.group(1) if m else '?'}{RESET}")
        elif line.startswith("+"):
            out.append(f"{PALETTE.diff_add}{shown}{RESET}")
        elif line.startswith("-"):
            out.append(f"{PALETTE.diff_del}{shown}{RESET}")
        else:
            out.append(f"{DIM}{shown}{RESET}")
    for line in out[:limit]:
        print(f"    {line}")
    if len(out) > limit:
        print(f"    {DIM}… +{len(out) - limit} more lines{RESET}")


def render_markdown(text: str) -> str:
    """Render code, emphasis and headings, restoring the prose color after spans.

    Render fenced code blocks (tinted and lightly highlighted), inline code, bold, and
    headings; `prose` is the color to return to after a span.
    """
    blocks: list[str] = []

    def stash(m: re.Match[str]) -> str:
        """Replace a fenced code block with a placeholder for later rendering."""
        lang = m.group(1) or ""
        body = _highlight_code(m.group(2).rstrip("\n"), CODE_TEXT)
        head = f"{DIM}┌─ {lang}{RESET}\n" if lang else f"{DIM}┌─{RESET}\n"
        bordered = "\n".join(
            f"{DIM}│{RESET} {CODE_TEXT}{ln}{RESET}" for ln in body.split("\n")
        )
        blocks.append(f"\n{head}{bordered}\n{DIM}└─{RESET}")
        return f"\x00B{len(blocks) - 1}\x00"

    text = re.sub(r"```(\w*)\n?(.*?)```", stash, text, flags=re.DOTALL)
    text = re.sub(r"`([^`\n]+)`", f"{CYAN}\\1{RESET}", text)
    text = re.sub(r"\*\*(.+?)\*\*", f"{BOLD}\\1{RESET}", text)
    text = re.sub(
        r"^#{1,6} +(.+)$",
        f"{PALETTE.heading}{BOLD}\\1{RESET}",
        text,
        flags=re.MULTILINE,
    )
    for i, b in enumerate(blocks):
        text = text.replace(f"\x00B{i}\x00", b)
    return re.sub(r"\n{3,}", "\n\n", text)  # one blank line around a block, not two


class StreamPrinter:
    """Print a reply as it streams, rendered line by line.

    The first piece opens the reply with the dot, like print_agent_message.
    Text is shown as it arrives; once a line is complete it is rendered
    (inline code, bold, headings), redrawn in place when it fits on one row.
    Fenced code is drawn with the gutter and tint as its lines complete.
    `on_first` runs before the first character is printed (to stop a spinner).
    """

    def __init__(self, on_first: Callable[[], None] | None = None) -> None:
        """Initialize streaming line, fence and redraw state."""
        self.on_first = on_first
        self.started = False
        self._line = ""  # the line in progress, raw
        self._shown = 0  # how much of it is already on screen
        self._fence = False
        self._first_line = True
        self._cur_lead = "  "  # what the line in progress was opened with
        self._prefix = 2  # columns before the text of the line in progress
        self.closed = False

    def _lead(self) -> str:
        """Return the next line's prefix, marking only the first line as the agent."""
        self._cur_lead = f"{AGENT_MARK} " if self._first_line else "  "
        self._first_line = False
        return self._cur_lead

    def feed(self, text: str) -> None:
        """Sanitize streamed text and display completed and partial lines."""
        if not text or self.closed:  # closed: the reply was cancelled
            return
        if not self.started:
            self.started = True
            if self.on_first is not None:
                self.on_first()
        self._line += visible(text)
        while "\n" in self._line:
            line, self._line = self._line.split("\n", 1)
            self._finish_line(line)
            self._shown = 0
        self._show_partial()

    def _show_partial(self) -> None:
        """Display only the newly received portion of the current line."""
        if self._shown == 0 and (self._line or not self._fence):
            if not self._line:
                return
            self._prefix = 4 if self._fence else 2
            sys.stdout.write(
                self._lead() + ("" if not self._fence else f"{DIM}│{RESET} ")
            )
        chunk = self._line[self._shown :]
        if chunk:
            color = CODE_TEXT if self._fence else AGENT_TEXT
            sys.stdout.write(f"{color}{chunk}{RESET}")
            self._shown = len(self._line)
        sys.stdout.flush()

    def _finish_line(self, line: str) -> None:
        """Render a completed line, replacing what streamed if it fits one row."""
        lead = self._lead() if self._shown == 0 else None
        if line.startswith("```"):
            self._fence = not self._fence
            lang = line[3:].strip()
            bar = (
                f"{DIM}┌─ {lang}{RESET}"
                if self._fence and lang
                else (f"{DIM}┌─{RESET}" if self._fence else f"{DIM}└─{RESET}")
            )
            self._replace(lead, bar, line)
            return
        if self._fence:
            body = f"{DIM}│{RESET} {CODE_TEXT}{_highlight_code(line, CODE_TEXT)}{RESET}"
            self._replace(lead, body, line)
            return
        rendered = render_markdown(line).replace(RESET, f"{RESET}{AGENT_TEXT}")
        self._replace(lead, f"{AGENT_TEXT}{rendered}{RESET}", line)

    def _replace(self, lead: str | None, rendered: str, raw: str) -> None:
        """Replace streamed text with its rendered line, accounting for terminal wraps."""
        import shutil

        if lead is None:  # part of the raw line is on screen already
            if _ANSI_RE.sub("", rendered) != raw:
                # Redraw from the row the line started on; it may have wrapped.
                width = max(shutil.get_terminal_size().columns, 20)
                rows = _rows_of(self._prefix + self._shown, width)
                up = f"\033[{rows - 1}A" if rows > 1 else ""
                sys.stdout.write(up + "\r\033[J" + self._cur_lead + rendered + "\n")
            else:
                rest = raw[self._shown :]
                color = CODE_TEXT if self._fence else AGENT_TEXT
                sys.stdout.write(f"{color}{rest}{RESET}\n")
        else:
            sys.stdout.write(lead + rendered + "\n")
        sys.stdout.flush()

    def note(self, line: str) -> None:
        """Print a line of its own (a tool the server ran) between streamed text."""
        if self._line:
            self._finish_line(self._line)
            self._line = ""
            self._shown = 0
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def close(self) -> None:
        """Finish the reply and ignore any text received after cancellation or closure.

        End the reply: finish the last line and leave a blank one. Text fed after this
        (a cancelled stream still arriving) is dropped.
        """
        if self.closed:
            return
        self.closed = True
        if not self.started:
            return
        if self._line:
            self._finish_line(self._line)
            self._line = ""
        elif self._shown:
            sys.stdout.write("\n")
        sys.stdout.write("\n")
        sys.stdout.flush()


def print_agent_message(text: str) -> None:
    """Print the agent's reply: a cyan dot opens it, the text hangs under it.

    Prose is near-white, inline code cyan, fenced code warm with a gutter, so
    what the model says, what it quotes and what it wrote stand apart; the
    user's own line keeps the ❯ prompt.
    """
    rendered = render_markdown(visible(text)).replace(RESET, f"{RESET}{AGENT_TEXT}")
    for i, line in enumerate(rendered.split("\n")):
        lead = f"{AGENT_MARK} " if i == 0 else "  "
        print(f"{lead}{AGENT_TEXT}{line}{RESET}")
    print()


# -----------------------------------------------------------------------------------------------
# Parallel subagents: tagged output and a pausable Escape listener
# -----------------------------------------------------------------------------------------------
# When one reply makes several task calls, wrencode runs the subagents at the same
# time, each in its own thread. Their output is tagged [1], [2]... and written a
# whole line at a time; approvals take turns (_confirm_from_subagent).
class _AgentStdout:
    """Stdout for a parallel batch: each subagent's lines are tagged and kept whole."""

    def __init__(self, real: Any) -> None:
        """Initialize synchronized output buffers around the underlying stream."""
        self._real = real
        self._lock = threading.Lock()
        self._partial: dict[int, str] = {}
        self._owner: int | None = None  # thread at an approval prompt
        self._held: list[str] = []

    def write(self, text: str) -> int:
        """Write complete tagged lines, buffering other agents during an approval."""
        tag = _agent_tag()
        me = threading.get_ident()
        with self._lock:
            if not tag or me == self._owner:
                self._real.write(text)
                return len(text)
            *lines, rest = (self._partial.get(me, "") + text).split("\n")
            self._partial[me] = rest
            for line in lines:
                tagged = f"{DIM}[{tag}]{RESET} {line.replace(chr(13), '')}\n"
                if self._owner is None:
                    self._real.write(tagged)
                else:
                    self._held.append(tagged)
        return len(text)

    def flush(self) -> None:
        """Flush the underlying stream while holding the output lock."""
        with self._lock:
            self._real.flush()

    def hold(self) -> None:
        """Pass this thread's writes straight through; hold everyone else's."""
        with self._lock:
            self._owner = threading.get_ident()

    def release(self) -> None:
        """Release the approval owner and flush buffered subagent lines."""
        with self._lock:
            self._owner = None
            for line in self._held:
                self._real.write(line)
            self._held.clear()
            self._real.flush()

    def __getattr__(self, name: str) -> Any:
        """Delegate unsupported stream attributes to the underlying output stream."""
        return getattr(self._real, name)


class _EscWatch:
    """Escape-to-cancel listener that can pause while an approval prompt reads stdin."""

    def __init__(self) -> None:
        """Initialize an inactive Escape listener."""
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the cancellation listener when interactive input is available."""
        if self._thread is not None or not sys.stdin.isatty() or HEADLESS:
            return
        _LISTENER_STOP.clear()
        self._thread = threading.Thread(target=_cancel_listener, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the cancellation listener so another prompt can read input."""
        if self._thread is None:
            return
        _LISTENER_STOP.set()
        self._thread.join(timeout=0.5)
        self._thread = None


def _clip(text: str, width: int) -> str:
    """Cut `text` to `width` visible cells, keeping its color codes and ending in …."""
    out, seen = [], 0
    for part in re.split(r"(\x1b\[[0-9;]*m)", text):
        if part.startswith("\x1b"):
            out.append(part)
            continue
        room = width - seen
        if len(part) > room:
            out.append(part[: max(room - 1, 0)] + "…")
            seen = width
            break
        out.append(part)
        seen += len(part)
    return "".join(out)


def _pick_with_arrows(
    title: str, labels: list[str], initial: int, escape: str = "cancels"
) -> int | None:
    """Let the user choose with arrows, Enter or digits, or cancel with Escape or q.

    The arrow-key menu behind pick_from_list: ↑↓ move, Enter picks, Esc or q cancels, a
    digit jumps to that entry.
    """
    import shutil
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    sel = initial
    typed = ""
    width = (
        shutil.get_terminal_size().columns - 3
    )  # a wrapped row would break the redraw
    rows = [_clip(label, width) for label in labels]
    if title:
        print(f"{BOLD}{title}{RESET}  {DIM}↑↓ Enter · Esc {escape}{RESET}")

    def draw(first: bool) -> None:
        """Redraw the picker rows with the current selection highlighted."""
        out = "" if first else f"\033[{len(rows)}A"
        for i, label in enumerate(rows):
            out += "\r\033[K"
            if i == sel:
                out += f"{BRIGHT_CYAN}❯{RESET} {BOLD}{label}{RESET}\n"
            else:
                out += f"  {label}\n"
        sys.stdout.write(out)
        sys.stdout.flush()

    try:
        tty.setcbreak(fd)
        draw(True)
        while True:
            key = _read_tty_key(fd)
            if key in ("", "esc", "q", "ctrl_c", "ctrl_d"):
                return None
            if key == "enter":
                return sel
            if key in ("up", "down"):
                sel = (sel + (-1 if key == "up" else 1)) % len(labels)
                typed = ""
            elif key.isdigit():
                typed += key
                if typed.isdigit() and 1 <= int(typed) <= len(labels):
                    sel = int(typed) - 1
                if len(typed) >= len(str(len(labels))):
                    typed = ""
            else:
                continue
            draw(False)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def pick_from_list(
    title: str,
    options: list[str],
    *,
    labels: list[str] | None = None,
    initial_index: int = 0,
    escape: str = "cancels",
) -> int | None:
    """Pick an option with arrow keys on a terminal or a numbered prompt otherwise.

    Pick one option: arrow keys and Enter on a terminal (Esc cancels, a number jumps), a
    numbered prompt otherwise.
    """
    if not options:
        print(f"{YELLOW}No options available.{RESET}")
        return None
    labels = labels if labels is not None else options
    initial_index = max(0, min(initial_index, len(options) - 1))
    if sys.stdin.isatty() and sys.stdout.isatty():
        return _pick_with_arrows(title, labels, initial_index, escape)
    print()
    if title:
        print_system(title)
        print()
    for i, label in enumerate(labels, 1):
        prefix = BOLD if i - 1 == initial_index else ""
        suffix = RESET if i - 1 == initial_index else ""
        print("  " + prefix + str(i) + ". " + label + suffix)
    default = str(initial_index + 1)
    while True:
        raw = input(f"{BLUE}❯{RESET} number [{default}]: ").strip() or default
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"{RED}Enter a number between 1 and {len(options)}.{RESET}")
