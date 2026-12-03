"""Verify fixed artifact snapshots with trusted checks in a restricted local container."""

from __future__ import annotations

import hashlib
import math
import os
import pathlib
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass
from typing import Any


def _relative_file(name: str) -> str:
    """Accept only portable relative file paths without traversal or mount syntax."""
    path = pathlib.PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or any(part in {".", ".."} for part in name.split("/"))
        or any(char in name for char in "\\,:\n\r")
        or str(path) != name
    ):
        raise ValueError("verification files must be normalized relative paths")
    return name


def _snapshot(root: pathlib.Path, names: tuple[str, ...]) -> dict[str, bytes]:
    """Read bounded regular files without following any workspace symlinks."""
    result = {}
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in names:
            parent = os.dup(root_fd)
            try:
                parts = pathlib.PurePosixPath(name).parts
                for part in parts[:-1]:
                    child = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=parent,
                    )
                    os.close(parent)
                    parent = child
                fd = os.open(
                    parts[-1],
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=parent,
                )
                with os.fdopen(fd, "rb") as handle:
                    if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                        raise ValueError("verification requires regular files")
                    data = handle.read(1_000_001)
            finally:
                os.close(parent)
            if len(data) > 1_000_000:
                raise ValueError("verification file exceeds 1 MB")
            result[name] = data
    finally:
        os.close(root_fd)
    return result


@dataclass(frozen=True)
class PythonVerification:
    """Caller-fixed CPython image, trusted checks and candidate files; never model-configured."""

    image: str
    checks: str
    files: tuple[str, ...] = ("solution.py",)
    python_version: str = "3.12"
    timeout: float = 20
    max_attempts: int = 3
    docker_host: str = "unix:///var/run/docker.sock"
    checks_sha256: str = ""

    def __post_init__(self) -> None:
        """Pin trusted checks and require an immutable local image and bounded execution."""
        if not re.fullmatch(
            r"(?:sha256:|[A-Za-z0-9._/:-]+@sha256:)[a-f0-9]{64}", self.image
        ):
            raise ValueError("verification image must be pinned by SHA-256 digest")
        if not re.fullmatch(r"3\.[0-9]{1,2}", self.python_version):
            raise ValueError("python_version must specify the target major.minor")
        if isinstance(self.files, str):
            raise TypeError("files must be a sequence")
        object.__setattr__(self, "files", tuple(_relative_file(n) for n in self.files))
        if not 1 <= len(self.files) <= 16 or len(set(self.files)) != len(self.files):
            raise ValueError("verification requires 1-16 distinct files")
        if (
            isinstance(self.timeout, bool)
            or not math.isfinite(self.timeout)
            or not 0 < self.timeout <= 120
        ):
            raise ValueError("verification timeout must be in (0, 120]")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 10:
            raise ValueError("max_attempts must be in 1-10")
        if not self.docker_host.startswith("unix:///") or any(
            c in self.docker_host for c in "\r\n"
        ):
            raise ValueError(
                "verification requires an explicit local Unix Docker socket"
            )
        path = pathlib.Path(self.checks).expanduser().resolve(strict=True)
        data = path.read_bytes()
        if len(data) > 1_000_000:
            raise ValueError("trusted verification checks exceed 1 MB")
        digest = hashlib.sha256(data).hexdigest()
        if self.checks_sha256 and self.checks_sha256 != digest:
            raise ValueError("trusted verification checks changed after registration")
        object.__setattr__(self, "checks", str(path))
        object.__setattr__(self, "checks_sha256", digest)

    def verify(self, workspace: pathlib.Path) -> dict[str, Any]:
        """Execute a fresh snapshot and return a digest-bound receipt, failing closed."""
        receipt: dict[str, Any] = {
            "passed": False,
            "image": self.image,
            "python_version": self.python_version,
            "checks_sha256": self.checks_sha256,
        }
        try:
            data = _snapshot(workspace, self.files)
            checks = pathlib.Path(self.checks).read_bytes()
            if hashlib.sha256(checks).hexdigest() != self.checks_sha256:
                raise ValueError(
                    "trusted verification checks changed after registration"
                )
            receipt["artifacts"] = {
                n: hashlib.sha256(b).hexdigest() for n, b in data.items()
            }
            with tempfile.TemporaryDirectory(prefix="wrencode-verify-") as temporary:
                root = pathlib.Path(temporary)
                root.chmod(0o755)
                candidate, trusted = root / "candidate", root / "checks"
                candidate.mkdir(mode=0o755)
                trusted.mkdir(mode=0o755)
                for name, content in data.items():
                    path = candidate / name
                    path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                    path.write_bytes(content)
                    path.chmod(0o444)
                (trusted / "checks.py").write_bytes(checks)
                runner = pathlib.Path(__file__).with_name("_verification_runner.py")
                shutil.copyfile(runner, trusted / "runner.py")
                for path in trusted.iterdir():
                    path.chmod(0o444)
                receipt.update(self._execute(root, candidate, trusted))
            if _snapshot(workspace, self.files) != data:
                receipt.update(
                    passed=False, error="candidate changed during verification"
                )
        except Exception as exc:
            receipt.update(
                passed=False,
                error=f"verification unavailable: {type(exc).__name__}: {exc}",
            )
        return receipt

    def _execute(
        self, root: pathlib.Path, candidate: pathlib.Path, trusted: pathlib.Path
    ) -> dict[str, Any]:
        """Drain bounded diagnostics and always remove the owned container on interruption."""
        docker = shutil.which("docker")
        if not docker:
            raise RuntimeError("Docker executable unavailable")
        base = [docker, "--host", self.docker_host]
        name = "wrencode-verify-" + uuid.uuid4().hex
        nonce = uuid.uuid4().hex
        command = [
            *base,
            "run",
            "--rm",
            "--pull",
            "never",
            "--name",
            name,
            "--label",
            f"wrencode.verification.checks={self.checks_sha256}",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--pids-limit",
            "64",
            "--memory",
            "128m",
            "--memory-swap",
            "128m",
            "--cpus",
            "1",
            "--log-driver",
            "none",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--mount",
            f"type=bind,src={candidate},dst=/workspace,readonly",
            "--mount",
            f"type=bind,src={trusted},dst=/checks,readonly",
            "--workdir",
            "/workspace",
            "--entrypoint",
            "python",
            self.image,
            "-I",
            "-B",
            "/checks/runner.py",
            self.python_version,
            nonce,
        ]
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"PATH", "SYSTEMROOT", "SystemRoot", "LANG"}
        }
        env.update(HOME=str(root), DOCKER_CONFIG=str(root))
        output = bytearray()
        marker = ("WRENCODE_CHECKS_COMPLETE:" + nonce).encode()
        completed = threading.Event()
        truncated = threading.Event()
        proc = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        def drain() -> None:
            """Retain limited diagnostics while draining unlimited child output safely."""
            tail = b""
            assert proc.stdout is not None
            with proc.stdout:
                while chunk := proc.stdout.read(4096):
                    if marker in tail + chunk:
                        completed.set()
                    tail = chunk[-len(marker) :]
                    remaining = 16000 - len(output)
                    output.extend(chunk[: max(0, remaining)])
                    if len(chunk) > remaining:
                        truncated.set()

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        timed_out = False
        cleanup_ok = False
        try:
            try:
                proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            # Docker daemon owns the container: killing only its CLI would leak work.
            try:
                cleanup = subprocess.run(
                    [*base, "rm", "-f", name],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=5,
                    check=False,
                )
                cleanup_ok = (
                    cleanup.returncode == 0 or b"No such container" in cleanup.stdout
                )
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)
                reader.join(timeout=2)
        return {
            "passed": proc.returncode == 0
            and completed.is_set()
            and not timed_out
            and cleanup_ok
            and not reader.is_alive(),
            "exit_code": proc.returncode,
            "timed_out": timed_out,
            "cleanup_ok": cleanup_ok,
            "diagnostics": output.decode("utf-8", errors="replace"),
            "diagnostics_truncated": truncated.is_set(),
        }
