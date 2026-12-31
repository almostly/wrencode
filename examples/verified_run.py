"""Offline demo of a real CLI gate and verifier with scripted model replies."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def main() -> None:
    """Use only the fixture workspace and a local sequence of replies."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        (path / "answer.txt").write_text("42\n")
        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "BACKEND": "local",
            "MODEL": "scripted",
            "WRENCODE_WORKSPACE": root,
            "WRENCODE_NO_DOTENV": "1",
            "WRENCODE_CONFIG_DIR": str(path / "config"),
        }
        argv = [
            "wrencode",
            "-p",
            "Read answer.txt and report the value",
            "--require-tool",
            "read",
            "--verify",
            "grep -qx 42 answer.txt",
            "--max-turns",
            "4",
        ]
        replies = [
            "Done.",
            '<tool_call>{"tool":"read","args":{"path":"answer.txt"}}</tool_call>',
            "The value is 42.",
        ]
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", argv):
            from wrencode import app, backends

            print(
                "Offline replay with scripted replies. The first reply skips the required read.",
                flush=True,
            )
            with (
                patch.object(backends, "load_model", return_value=None),
                patch.object(backends, "get_response", side_effect=replies),
            ):
                app.main()


if __name__ == "__main__":
    main()
