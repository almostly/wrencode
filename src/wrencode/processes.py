"""Constrain inherited subprocess state and terminate owned process trees.

These helpers reduce accidental credential exposure; they do not isolate a
process from files or network resources available to the operating-system user.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
from typing import Any
from urllib.parse import urlsplit

_SECRET_NAME = re.compile(
    r"(?:^|_)(?:API_KEY|ACCESS_KEY(?:_ID)?|SECRET|TOKEN|PASSWORD|PASSWD|"
    r"PRIVATE_KEY|CREDENTIALS?|AUTHORIZATION|COOKIE)(?:_|$)",
    re.IGNORECASE,
)
_PRIVATE_NAMES = frozenset(
    {"PGPASSWORD", "SSH_AUTH_SOCK", "SSH_ASKPASS", "GIT_ASKPASS", "DATABASE_URL"}
)
_LOADER_NAMES = frozenset(
    {
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "NODE_OPTIONS",
        "PERL5OPT",
        "RUBYOPT",
        "BASH_ENV",
        "ENV",
    }
)


def child_environment() -> dict[str, str]:
    """Copy the environment without credentials, loader hooks or harness settings.

    WRENCODE_TOOL_ENV_ALLOW explicitly passes named variables from the host to
    child tools. It is read only from trusted configuration, never tool arguments.
    An approved MCP server can also supply credentials through its explicit env.
    """
    allowed = {
        name.strip()
        for name in os.environ.get("WRENCODE_TOOL_ENV_ALLOW", "").split(",")
        if name.strip()
    }
    result = {}
    for name, value in os.environ.items():
        if name in allowed:
            result[name] = value
            continue
        if (
            name.startswith("WRENCODE_")
            or name in _PRIVATE_NAMES
            or name in _LOADER_NAMES
            or _SECRET_NAME.search(name)
            or name.endswith("_DSN")
        ):
            continue
        if name.endswith(("_URL", "_URI", "_PROXY")):
            try:
                if urlsplit(value).password is not None:
                    continue
            except ValueError:
                continue
        result[name] = value
    return result


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a process and its descendants in the session created for the tool."""
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    elif os.name == "nt":
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        if proc.poll() is None:
            proc.kill()
    else:
        proc.kill()
