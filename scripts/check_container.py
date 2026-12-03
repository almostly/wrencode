"""Exercise the installed agents image under the deployment's runtime restrictions."""

from __future__ import annotations

import argparse
import pathlib
import subprocess


def check(image: str) -> None:
    """Run packaged CLI and worker checks without host credentials or network access."""
    root = pathlib.Path(__file__).resolve().parents[1]
    command = """
import os
import pathlib
import shutil
import sys
import unittest
import wrencode
assert os.getuid() == 10001, 'container must run as the unprivileged user'
assert str(pathlib.Path(wrencode.__file__).resolve()).startswith('/opt/venv/'), wrencode.__file__
assert not pathlib.Path('/var/run/docker.sock').exists()
sys.path.insert(0, '/checks/scripts')
from check_binary import check
check(pathlib.Path(shutil.which('wrencode')))
sys.path.insert(0, '/checks')
suite = unittest.defaultTestLoader.loadTestsFromNames([
    'tests.test_api', 'tests.test_custom_tools', 'tests.test_swarm',
    'tests.test_memory', 'tests.test_storage', 'tests.test_completion',
])
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.skipped:
    raise SystemExit(1)
"""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--init",
            "--network",
            "none",
            "--read-only",
            "--user",
            "10001:10001",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "128",
            "--memory",
            "1g",
            "--cpus",
            "2",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777",
            "--tmpfs",
            "/state:rw,noexec,nosuid,nodev,size=32m,uid=10001,gid=10001,mode=0700",
            "--mount",
            f"type=bind,src={root / 'tests'},dst=/checks/tests,readonly",
            "--mount",
            f"type=bind,src={root / 'scripts'},dst=/checks/scripts,readonly",
            "--entrypoint",
            "python",
            image,
            "-c",
            command,
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Image built with Dockerfile's agents target")
    check(parser.parse_args().image)
