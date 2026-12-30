"""Permission-checked shell execution with cancellation and timeout handling."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from typing import Any

from .. import processes, ui
from ..ui import DIM, RESET
from . import _require_str


def bash(args: dict[str, Any]) -> str:
    """Run a shell command with a timeout, streaming output to the terminal."""
    from .. import app

    cmd = _require_str(args, "cmd")
    approval = ui.confirm("bash", "Run it?", cmd)
    if approval != "ok":
        return approval
    proc = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(app.workspace_root()),
        env=processes.child_environment(),
        start_new_session=os.name == "posix",
    )
    output_lines: list[str] = []

    def reader() -> None:
        """Read subprocess stdout line by line and print to terminal."""
        with contextlib.suppress(Exception):
            assert proc.stdout is not None
            for line in proc.stdout:
                output_lines.append(line)
                print(f"{DIM}│ {ui.visible(line.rstrip())}{RESET}", flush=True)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    deadline = time.monotonic() + app.BASH_TIMEOUT
    timed_out = False
    try:
        while proc.poll() is None:
            ui.check_cancelled()
            if time.monotonic() > deadline:
                processes.kill_process_tree(proc)
                timed_out = True
                break
            time.sleep(0.05)
        t.join(timeout=2.0)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)
    except BaseException:
        processes.kill_process_tree(proc)
        proc.wait()
        t.join(timeout=2.0)
        if proc.stdout is not None:
            proc.stdout.close()
        raise
    if proc.stdout is not None:
        proc.stdout.close()
    output = "".join(output_lines).strip() or "(empty)"
    if timed_out:
        return f"error: command timed out after {app.BASH_TIMEOUT}s\n{output}"
    if proc.returncode != 0:
        return f"error: command exited with status {proc.returncode}\n{output}"
    return output
