"""Check the foreground Claude Code handoff without touching real user accounts."""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from wrencode import app, backends, configure
from wrencode.auth import claude, manager


class TestClaudeHandoff(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        for context in (
            patch.object(backends, "CONFIG_DIR", self.root),
            patch.object(backends, "CONFIG_FILE", self.root / "config.json"),
            patch.multiple(manager, ACTIVE="previous", PENDING=""),
            patch.object(claude, "_executable", return_value="/bin/claude"),
            patch.object(claude.sys.stdin, "isatty", return_value=True),
            patch.object(claude.sys.stdout, "isatty", return_value=True),
        ):
            context.start()
            self.addCleanup(context.stop)

    def test_native_auth_owns_its_session(self):
        for action in ("login", "logout"):
            with (
                patch.object(claude, "_run", return_value=3) as run,
                self.assertRaises(SystemExit) as result,
            ):
                manager.process([action, "claude"])
            self.assertEqual(result.exception.code, 3)
            run.assert_called_once_with(["auth", action])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cli_and_named_session_preserve_terminal_and_exit_code(self):
        manager.command(
            ["connect", "review", "--backend", "claude", "--model", "sonnet"]
        )
        for args, expected in (
            (["-c", "claude"], []),
            (["--connection=review"], ["--model", "sonnet"]),
        ):
            with (
                patch.object(
                    claude.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 7),
                ) as run,
                self.assertRaises(SystemExit) as result,
            ):
                manager.process(args)
            self.assertEqual(result.exception.code, 7)
            self.assertEqual(run.call_args.args[0], ["/bin/claude", *expected])
            self.assertEqual(set(run.call_args.kwargs), {"env", "check"})
            self.assertEqual(manager.ACTIVE, "previous")

    def test_native_status_is_redacted(self):
        for method, expected in (
            ("claude.ai", "Max"),
            ("api_key", "API key"),
            ("third_party", "third-party"),
            ("unknown", "unverified"),
        ):
            raw = json.dumps(
                {
                    "loggedIn": True,
                    "authMethod": method,
                    "subscriptionType": "max",
                    "email": "sensitive",
                    "orgName": "sensitive",
                }
            )
            with (
                patch.object(
                    claude.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, raw),
                ) as run,
                redirect_stdout(io.StringIO()) as output,
            ):
                manager.command(["auth", "status"])
            self.assertIn(expected, output.getvalue())
            self.assertNotIn("sensitive", output.getvalue())
            self.assertEqual(
                run.call_args.args[0], ["/bin/claude", "auth", "status", "--json"]
            )

    def test_doctor_handles_unknown_and_signed_out(self):
        for raw, expected in ((b'{"loggedIn":false}', 1), (b"not-json", 2)):
            with (
                patch.object(
                    claude.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 1, raw),
                ),
                self.assertRaises(SystemExit) as result,
            ):
                manager.process(["-c", "claude", "doctor"])
            self.assertEqual(result.exception.code, expected)
        with patch.object(claude, "_executable", side_effect=FileNotFoundError):
            self.assertEqual(claude.status()[0], 127)

    def test_no_wrencode_policy_or_account_arguments_forwarded(self):
        with patch.object(claude, "_run") as run:
            for args in (
                ["-c", "claude", "--yes"],
                ["-c", "claude", "-p", "task"],
                ["login", "claude", "--account", "other"],
                ["login", "claude", "--file-store"],
                [
                    "connect",
                    "bad",
                    "--backend",
                    "claude",
                    "--host",
                    "https://example.org",
                ],
            ):
                with self.assertRaises(ValueError):
                    manager.process(args)
            with (
                patch.object(claude.sys.stdin, "isatty", return_value=False),
                self.assertRaises(ValueError),
            ):
                manager.process(["-c", "claude"])
            run.assert_not_called()

    def test_no_wrencode_credentials_or_dotenv(self):
        with (
            patch.dict(
                os.environ,
                {
                    "ANTHROPIC_API_KEY": "project",
                    "OPENAI_API_KEY": "project",
                    "WRENCODE_AUTO_APPROVE": "1",
                    "HOME": "/home/example",
                },
                clear=True,
            ),
            patch.object(app, "_SHELL_KEYS", {"HOME", "WRENCODE_AUTO_APPROVE"}),
            patch.object(app, "_SHELL_ANTHROPIC_KEY", None),
        ):
            self.assertEqual(claude._environment(), {"HOME": "/home/example"})
            with patch.object(app, "_SHELL_ANTHROPIC_KEY", "original"):
                self.assertEqual(claude._environment()["ANTHROPIC_API_KEY"], "original")

    def test_slash_handoff_never_sends_or_replaces_history(self):
        messages = [{"role": "user", "content": "private"}]
        with (
            patch.object(claude, "_run", return_value=0) as run,
            patch.object(app, "save_history") as save,
        ):
            outcome = app.handle_slash_command("/connection claude", messages, None)
            run.assert_called_once_with([])
            save.assert_not_called()
        self.assertEqual(outcome, ("handled", configure._MLX_UNCHANGED))
        self.assertEqual(messages[0]["content"], "private")
        self.assertEqual(manager.ACTIVE, "previous")
