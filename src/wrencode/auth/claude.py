"""Foreground handoff to the user's installed, unmodified Claude Code client."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

INSTALL = "Install Claude Code and put claude on PATH. See https://code.claude.com/docs/en/setup"
NOTICE = "Opening Claude Code. Its own account, billing, tools and permissions apply."


def _environment() -> dict[str, str]:
    """Exclude values loaded from dotenv or set by Wrencode during a session."""
    from .. import app

    env = {
        k: v
        for k, v in os.environ.items()
        if k in app._SHELL_KEYS and not k.startswith(("WRENCODE_", "_PYI_"))
    }
    if app._SHELL_ANTHROPIC_KEY is not None:
        env["ANTHROPIC_API_KEY"] = app._SHELL_ANTHROPIC_KEY
    if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
        original = env.pop("LD_LIBRARY_PATH_ORIG", None)
        if original is None:
            env.pop("LD_LIBRARY_PATH", None)
        else:
            env["LD_LIBRARY_PATH"] = original
    return env


def _executable() -> str:
    """Resolve the CLI on the shell PATH without implicit project-local lookup."""
    from .. import app

    cwd = Path.cwd().resolve()
    for entry in app._SHELL_PATH.split(os.pathsep):
        directory = Path(entry)
        if not directory.is_absolute() or directory.resolve() == cwd:
            continue
        found = shutil.which(str(directory / "claude"))
        if found:
            return found
    raise FileNotFoundError(INSTALL)


def _run(arguments: list[str]) -> int:
    """Leave the terminal and sign-in exchange entirely with the native client."""
    executable = _executable()
    try:
        exit_code = subprocess.run(
            [executable, *arguments], env=_environment(), check=False
        ).returncode
    except KeyboardInterrupt:
        return 130
    return 128 - exit_code if exit_code < 0 else exit_code


def authenticate(action: str) -> int:
    """Run the native authentication command for the active Claude Code profile."""
    if action not in {"login", "logout"}:
        raise ValueError("Expected login or logout")
    print(
        f"Claude Code {action} affects the current Claude Code account across this machine's CLI sessions.",
        file=sys.stderr,
    )
    return _run(["auth", action])


def status() -> tuple[int, str]:
    """Summarize only allowlisted status fields, excluding email and organization IDs."""
    try:
        path = _executable()
    except FileNotFoundError:
        return 127, INSTALL
    try:
        result = subprocess.run(
            [path, "auth", "status", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=_environment(),
            timeout=8,
            check=False,
        )
        data = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        data = None
    unavailable = (
        2,
        "Claude Code status unavailable. Run claude auth status in a terminal.",
    )
    if not isinstance(data, dict):
        return unavailable
    if data.get("loggedIn") is False and result.returncode in (0, 1):
        return 1, "Claude Code signed out. Run wrencode login claude."
    if data.get("loggedIn") is not True or result.returncode != 0:
        return unavailable
    method = data.get("authMethod")
    if method == "claude.ai":
        plan = data.get("subscriptionType")
        label = (
            plan.capitalize()
            if plan in ("pro", "max", "team", "enterprise", "ultra", "free")
            else "Claude.ai"
        )
        return 0, f"Claude Code signed in ({label})"
    if method in ("api_key", "api_key_helper"):
        return 0, "Claude Code using API key billing"
    if method == "third_party":
        return 0, "Claude Code using a third-party provider"
    return 0, "Claude Code signed in (plan unverified)"


def launch(args: list[str], model: str = "") -> int:
    """Open an independent terminal session without forwarding Wrencode policy flags."""
    if args == ["doctor"]:
        code, detail = status()
        print(detail)
        return code
    if args in (["--help"], ["-h"], ["--version"], ["-V"]):
        return _run(args)
    if args:
        raise ValueError(
            "The claude connection opens Claude Code interactively. Use -c anthropic for Wrencode prompts and verification."
        )
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError(
            "Claude Code requires an interactive terminal here. Use -c anthropic for headless Wrencode runs."
        )
    if model and model.startswith("-"):
        raise ValueError("Invalid Claude Code model")
    print(NOTICE, file=sys.stderr, flush=True)
    return _run(["--model", model] if model else [])
