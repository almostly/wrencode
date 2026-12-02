"""Exercise installer verification with local assets and an isolated tool PATH."""

import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

INSTALLER = pathlib.Path(__file__).resolve().parents[1] / "install.sh"
ASSET = b"fixture executable; never executed\n"


@unittest.skipIf(os.name == "nt", "POSIX installer")
class InstallerTests(unittest.TestCase):
    def run_installer(self, mode, hash_tool=True):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name in (
                "uname",
                "head",
                "grep",
                "tr",
                "cut",
                "mkdir",
                "chmod",
                "mv",
                "rm",
            ):
                path = shutil.which(name)
                self.assertIsNotNone(path, name)
                (bin_dir / name).symlink_to(path)
            for name, script in {
                "mktemp": f"#!/bin/sh\n: > '{root}/download'\nprintf '%s\\n' '{root}/download'\n",
                "curl": f"""#!{sys.executable}
import hashlib, pathlib, sys
url, target = sys.argv[2], pathlib.Path(sys.argv[4])
asset = {ASSET!r}
if url.endswith('.sha256'):
    if {mode!r} == 'missing': sys.exit(22)
    checksum = hashlib.sha256(asset).hexdigest()
    if {mode!r} == 'mismatch': checksum = '0' * 64
    if {mode!r} == 'invalid': checksum = 'x' * 64
    target.write_text(checksum + '\\n')
else:
    target.write_bytes(asset)
""",
            }.items():
                path = bin_dir / name
                path.write_text(script)
                path.chmod(0o755)
            if hash_tool:
                path = bin_dir / "sha256sum"
                path.write_text(
                    f"#!{sys.executable}\nimport hashlib, pathlib, sys\n"
                    "print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() + '  asset')\n"
                )
                path.chmod(0o755)
            result = subprocess.run(
                ["/bin/sh", str(INSTALLER)],
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(root),
                    "WRENCODE_VERSION": "v0.4.0-rc1",
                },
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            installed = root / ".local/bin/wrencode"
            self.assertFalse((root / "download").exists())
            self.assertFalse((root / "download.sha256").exists())
            if mode == "valid" and hash_tool:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(installed.read_bytes(), ASSET)
                self.assertEqual(
                    hashlib.sha256(installed.read_bytes()).digest(),
                    hashlib.sha256(ASSET).digest(),
                )
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(installed.exists())
            return result

    def test_verified_asset_installs_and_temporary_files_are_removed(self):
        self.run_installer("valid")

    def test_missing_checksum_refuses_installation(self):
        self.assertIn("checksum download failed", self.run_installer("missing").stderr)

    def test_mismatched_checksum_refuses_installation(self):
        self.assertIn("checksum mismatch", self.run_installer("mismatch").stderr)

    def test_invalid_checksum_refuses_installation(self):
        self.assertIn("invalid SHA-256", self.run_installer("invalid").stderr)

    def test_missing_hash_utility_refuses_installation(self):
        self.assertIn(
            "need sha256sum or shasum", self.run_installer("valid", False).stderr
        )
