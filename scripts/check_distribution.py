"""Install the exact built wheel into a fresh environment and exercise its CLI."""

import pathlib
import subprocess
import sys
import tempfile

from check_binary import check

wheel = pathlib.Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="wrencode-install-") as temporary:
    environment = pathlib.Path(temporary) / "venv"
    subprocess.run(
        ["uv", "venv", str(environment), "--python", sys.executable], check=True
    )
    directory = environment / ("Scripts" if sys.platform == "win32" else "bin")
    python = directory / ("python.exe" if sys.platform == "win32" else "python")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), f"{wheel}[encryption]"],
        check=True,
    )
    check(directory / ("wrencode.exe" if sys.platform == "win32" else "wrencode"))
