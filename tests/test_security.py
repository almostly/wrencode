"""Exercise subprocess, approval, search and network boundaries with local canaries."""

from __future__ import annotations

import io
import json
import os
import pathlib
import shlex
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from tests.test_mcp import FAKE_MCP_SERVER
from wrencode import app, mcp, permissions, processes, web


class TestSecurityBoundaries(unittest.TestCase):
    """Use isolated files, fake credentials and loopback fixtures for boundary tests."""

    def setUp(self):
        """Create a workspace separate from its private sibling directory."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.outside = self.root / "private"
        self.outside.mkdir()
        patch = mock.patch.dict(
            os.environ,
            {
                "WRENCODE_WORKSPACE": str(self.workspace),
                "WRENCODE_UNRESTRICTED_PATHS": "0",
                "WRENCODE_TOOL_ENV_ALLOW": "",
            },
        )
        patch.start()
        self.addCleanup(patch.stop)

    def _outside_link(self):
        """Create a workspace symlink to a private canary file."""
        secret = self.outside / "secret.txt"
        secret.write_text("BOUNDARY_CANARY\n")
        (self.workspace / "link.txt").symlink_to(secret)
        (self.workspace / "linked_dir").symlink_to(
            self.outside, target_is_directory=True
        )
        return secret

    @unittest.skipUnless(shutil.which("rg"), "ripgrep not installed")
    def test_search_ignores_ripgrep_follow_configuration(self):
        self._outside_link()
        (self.workspace / "ordinary.txt").write_text("inside_match\n")
        config = self.root / "ripgrep.conf"
        config.write_text("--follow\n")
        with mock.patch.dict(os.environ, {"RIPGREP_CONFIG_PATH": str(config)}):
            self.assertEqual(app.grep({"pat": "BOUNDARY_CANARY"}), "none")
            self.assertIn("inside_match", app.grep({"pat": "inside_match"}))

    @unittest.skipUnless(shutil.which("grep"), "grep not installed")
    def test_fallback_search_does_not_follow_outside_symlinks(self):
        self._outside_link()
        real = shutil.which
        with mock.patch.object(
            app.shutil,
            "which",
            side_effect=lambda name: None if name == "rg" else real(name),
        ):
            self.assertEqual(app.grep({"pat": "BOUNDARY_CANARY"}), "none")

    def test_edit_hint_does_not_read_outside_symlinks(self):
        self._outside_link()
        self.assertEqual(
            app._elsewhere_hint(self.workspace / "other.txt", "BOUNDARY_CANARY"), ""
        )

    def test_shell_prefix_rules_do_not_cover_redirection_or_expansion(self):
        rules = permissions.Permissions(self.root / "permissions.json", self.workspace)
        rules.add("bash(echo:*)", "allow", "user")
        self.assertIsNotNone(rules.check("bash", "echo harmless"))
        for command in (
            "echo hi > output",
            "echo hi >> output",
            "echo hi < input",
            "echo $SHELL",
            'echo "$SHELL"',
            "echo hi; (echo there)",
            "echo {a,b}",
        ):
            with self.subTest(command=command):
                self.assertIsNone(rules.check("bash", command))
        command = "echo hi > output"
        rules.add(f"bash({command})", "allow", "user")
        self.assertIsNotNone(rules.check("bash", command))

    def test_complex_shell_approval_is_literal_not_a_question_mark_glob(self):
        rules = permissions.Permissions(self.root / "permissions.json", self.workspace)
        rules.add("bash(echo $(cat?))", "allow", "user")
        self.assertIsNotNone(rules.check("bash", "echo $(cat?)"))
        self.assertIsNone(rules.check("bash", "echo $(catx)"))

    def test_verification_command_filters_inherited_credentials(self):
        code = "import os; print(os.environ.get('OPENAI_API_KEY', 'missing'))"
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "canary"}):
            passed, output = app.run_verify(
                shlex.join([sys.executable, "-I", "-c", code])
            )
        self.assertTrue(passed)
        self.assertIn("missing", output)
        self.assertNotIn("canary", output)

    def test_verification_timeout_kills_process_tree(self):
        process = mock.MagicMock()
        process.__enter__.return_value = process
        process.communicate.side_effect = [
            subprocess.TimeoutExpired("fixture", 600),
            ("", ""),
        ]
        with (
            mock.patch.object(app.subprocess, "Popen", return_value=process),
            mock.patch.object(app.processes, "kill_process_tree") as kill,
        ):
            self.assertEqual(app.run_verify("fixture"), (False, "timed out after 600s"))
        kill.assert_called_once_with(process)

    def test_child_environment_filters_credentials_and_loader_hooks(self):
        hidden = {
            name: "FAKE_CANARY"
            for name in (
                "OPENAI_API_KEY",
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
                "GITHUB_TOKEN",
                "CLAUDE_CODE_OAUTH_TOKEN",
                "PGPASSWORD",
                "SSH_AUTH_SOCK",
                "MY_PASSWORD",
                "WRENCODE_AUTO_APPROVE",
                "BASH_ENV",
                "PYTHONPATH",
            )
        }
        hidden["SERVICE_URL"] = "https://user:password@example.invalid/"
        with mock.patch.dict(
            os.environ, {**hidden, "LANG": "C", "PATH": "/bin"}, clear=True
        ):
            clean = processes.child_environment()
        for name in hidden:
            self.assertNotIn(name, clean)
        self.assertEqual(clean, {"LANG": "C", "PATH": "/bin"})

    def test_host_can_explicitly_pass_one_credential(self):
        with mock.patch.dict(
            os.environ,
            {
                "MY_TOKEN": "allowed",
                "OTHER_TOKEN": "hidden",
                "WRENCODE_TOOL_ENV_ALLOW": "MY_TOKEN",
            },
            clear=True,
        ):
            self.assertEqual(processes.child_environment(), {"MY_TOKEN": "allowed"})

    @unittest.skipUnless(os.name == "posix", "POSIX shell fixture")
    def test_shell_uses_workspace_and_does_not_inherit_api_credentials(self):
        code = "import json,os; print(json.dumps([os.getcwd(),os.environ.get('OPENAI_API_KEY'),os.environ.get('AWS_SECRET_ACCESS_KEY')]))"
        with (
            mock.patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "FAKE_API", "AWS_SECRET_ACCESS_KEY": "FAKE_CLOUD"},
            ),
            mock.patch.object(app.ui, "confirm", return_value="ok"),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            result = app.bash({"cmd": shlex.join([sys.executable, "-I", "-c", code])})
        self.assertEqual(json.loads(result), [str(self.workspace), None, None])

    @unittest.skipUnless(os.name == "posix", "POSIX process groups")
    def test_shell_timeout_kills_descendants(self):
        marker = self.workspace / "survived.txt"
        ready = self.workspace / "ready.txt"
        child = f"import pathlib,time; pathlib.Path({str(ready)!r}).touch(); time.sleep(1); pathlib.Path({str(marker)!r}).touch()"
        parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-I','-c',{child!r}]); time.sleep(30)"
        with (
            mock.patch.object(app.ui, "confirm", return_value="ok"),
            mock.patch.object(app, "BASH_TIMEOUT", 0.3),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            result = app.bash({"cmd": shlex.join([sys.executable, "-I", "-c", parent])})
        self.assertIn("timed out", result)
        self.assertTrue(ready.exists(), "the child must have started for this test")
        time.sleep(1.1)
        self.assertFalse(marker.exists(), "a descendant survived the tool timeout")

    def test_mcp_filters_ambient_tokens_but_accepts_explicit_server_credentials(self):
        script = self.workspace / "server.py"
        script.write_text(FAKE_MCP_SERVER)
        server = mcp.Server(
            "canary",
            {
                "command": sys.executable,
                "args": ["-I", str(script)],
                "env": {"EXPLICIT_TOKEN": "configured"},
            },
            "user",
        )
        self.addCleanup(server.close)
        with mock.patch.dict(
            os.environ,
            {"AWS_SECRET_ACCESS_KEY": "FAKE_CLOUD", "GITHUB_TOKEN": "FAKE_GITHUB"},
        ):
            server.connect(str(self.workspace))
        self.assertEqual(server.error, "")
        result = json.loads(
            server.call(
                "env",
                {"names": ["AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "EXPLICIT_TOKEN"]},
            )
        )
        self.assertEqual(
            result,
            {
                "AWS_SECRET_ACCESS_KEY": None,
                "GITHUB_TOKEN": None,
                "EXPLICIT_TOKEN": "configured",
            },
        )

    def test_fetch_rejects_dns_rebinding_before_reaching_loopback(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            """Return a canary if a request crosses the network boundary."""

            def log_message(self, format, *args):
                """Keep the local fixture quiet."""

            def do_GET(self):
                """Record the unexpected request and return its canary."""
                received.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"LOCAL_CANARY")

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        real = socket.getaddrinfo
        lookups = []

        def rebind(host, port, *args, **kwargs):
            """Change the fake host from public to loopback after the first lookup."""
            if host == "rebind.example":
                lookups.append(host)
                host = "93.184.216.34" if len(lookups) == 1 else "127.0.0.1"
            return real(host, port, *args, **kwargs)

        try:
            with (
                mock.patch.object(web, "ALLOW_LOCAL", False),
                mock.patch.object(socket, "getaddrinfo", side_effect=rebind),
            ):
                result = web.fetch(f"http://rebind.example:{server.server_port}/")
            self.assertNotIn("LOCAL_CANARY", result)
            self.assertIn("non-public", result)
            self.assertEqual(received, [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_remote_mcp_rejects_plaintext_before_sending_credentials(self):
        with (
            mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "0"}),
            mock.patch.object(mcp.transport, "open_url") as opened,
            self.assertRaisesRegex(ValueError, "requires HTTPS"),
        ):
            mcp._Http("http://192.0.2.1/mcp", {"Authorization": "Bearer FAKE_CANARY"})
        opened.assert_not_called()

    def test_local_mcp_and_explicit_private_http_remain_available(self):
        self.assertEqual(
            mcp._Http("http://127.0.0.1:8000/mcp", {}).url, "http://127.0.0.1:8000/mcp"
        )
        with mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "1"}):
            self.assertEqual(
                mcp._Http("http://192.0.2.1/mcp", {}).url, "http://192.0.2.1/mcp"
            )

    def test_https_connection_keeps_certificate_and_hostname_verification(self):
        connection = web._https_connection("example.com")
        self.assertEqual(connection._context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(connection._context.check_hostname)
        self.assertIs(connection._create_connection, web._connect_public)
