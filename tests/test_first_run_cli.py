"""Exercise first-run diagnostics and argument validation without user state."""

from __future__ import annotations

import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from wrencode import app, backends, configure, ui
from wrencode.auth import claude, manager
from wrencode.cli import commands
from wrencode.profiles import ModelProfile


class TestFirstRunCli(unittest.TestCase):
    """Keep setup, provider traffic and real credentials out of CLI checks."""

    def setUp(self) -> None:
        """Use an empty home, configuration directory and workspace for each test."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = pathlib.Path(temporary.name).resolve()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        backend_state = {
            key: value for key, value in vars(backends).items() if key.isupper()
        }
        backend_state.update(
            BACKEND="",
            MODEL="",
            PROFILE=ModelProfile(),
            CONFIG_DIR=self.root / "config",
            CONFIG_FILE=self.root / "config" / "config.json",
        )
        patches = (
            mock.patch.dict(
                os.environ,
                {
                    "HOME": str(self.root),
                    "WRENCODE_NO_DOTENV": "1",
                    "WRENCODE_WORKSPACE": str(self.workspace),
                },
                clear=True,
            ),
            mock.patch.multiple(backends, **backend_state),
            mock.patch.multiple(manager, ACTIVE="", PENDING=""),
            mock.patch.object(app, "_ALLOWED_TOOLS", None),
            mock.patch.object(app, "_OUTPUT_SCHEMA", None),
            mock.patch.object(app, "_setup_theme", side_effect=AssertionError("theme")),
            mock.patch.object(
                configure, "open_url", side_effect=AssertionError("network")
            ),
            mock.patch.object(
                backends, "open_url", side_effect=AssertionError("network")
            ),
            mock.patch.object(
                backends, "load_model", side_effect=AssertionError("model")
            ),
            mock.patch.object(
                ui, "pick_from_list", side_effect=AssertionError("picker")
            ),
            mock.patch.object(ui, "ask_line", side_effect=AssertionError("prompt")),
            mock.patch("builtins.input", side_effect=AssertionError("input")),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def execute(
        self, args: list[str], *, terminal: bool = False, stdin: str = ""
    ) -> tuple[int, str, str]:
        """Run main with captured streams and an explicit terminal or pipe."""
        out, err = io.StringIO(), io.StringIO()
        incoming = io.StringIO(stdin)
        with (
            mock.patch.object(sys, "argv", ["wrencode", *args]),
            mock.patch.object(sys, "stdin", incoming),
            mock.patch.object(incoming, "isatty", return_value=terminal),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = 0
            try:
                app.main()
            except SystemExit as exc:
                code = int(exc.code or 0)
        return code, out.getvalue(), err.getvalue()

    def test_doctor_without_backend_in_terminal_or_pipe(self) -> None:
        """First-run doctor reports local facts without resolving or prompting."""
        project = self.workspace / ".wrencode"
        project.mkdir()
        (project / "permissions.json").write_text(
            json.dumps({"allow": ["bash(*)"], "deny": ["write(private)"]})
        )
        for terminal in (False, True):
            with (
                self.subTest(terminal=terminal),
                mock.patch.object(configure, "resolve_configuration") as resolve,
                mock.patch.object(
                    commands.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, b"true\n"),
                ) as git,
                mock.patch.object(
                    commands.shutil, "which", side_effect=["/bin/ollama", None]
                ) as which,
            ):
                code, out, err = self.execute(["doctor"], terminal=terminal)
                self.assertEqual((code, err), (1, ""))
                self.assertIn(f"Wrencode  {app.WRENCODE_VERSION}", out)
                self.assertIn(f"Python  {sys.version.split()[0]}", out)
                self.assertIn(f"Workspace  {self.workspace}  accessible", out)
                self.assertIn("Active permission rules  1", out)
                self.assertIn("Untrusted project allow rules are ignored", out)
                self.assertIn("Git work tree  True", out)
                self.assertIn("ollama on PATH  /bin/ollama", out)
                self.assertIn("claude on PATH  not found", out)
                self.assertIn("No backend configured.", out)
                self.assertEqual(out.count("Next step:"), 1)
                self.assertIn("`wrencode` in a terminal", out)
                self.assertIn("BACKEND and its matching API key", out)
                resolve.assert_not_called()
                self.assertEqual(
                    which.call_args_list, [mock.call("ollama"), mock.call("claude")]
                )
                self.assertEqual(
                    git.call_args.args[0], ["git", "rev-parse", "--is-inside-work-tree"]
                )
        self.assertFalse(backends.CONFIG_DIR.exists())

    def test_local_failures_still_have_one_setup_step(self) -> None:
        """An absent workspace or Git executable cannot hide the setup guidance."""
        with (
            mock.patch.dict(
                os.environ, {"WRENCODE_WORKSPACE": str(self.root / "absent")}
            ),
            mock.patch.object(
                commands.subprocess, "run", side_effect=FileNotFoundError
            ),
            mock.patch.object(commands.shutil, "which", return_value=None),
        ):
            code, out, err = self.execute(["doctor"])
        self.assertEqual((code, err), (1, ""))
        self.assertIn("unavailable", out)
        self.assertIn("Git work tree  False", out)
        self.assertEqual(out.count("Next step:"), 1)

    def test_backend_free_config_and_tools(self) -> None:
        """Read-only inspections expose no imaginary backend, model or protocol."""
        code, out, err = self.execute(["config", "show"])
        self.assertEqual((code, err), (0, ""))
        settings = json.loads(out)
        for key in ("backend", "model", "connection", "context_tokens", "native_tools"):
            self.assertIsNone(settings[key], key)
        self.assertEqual(settings["workspace"], str(self.workspace))
        self.assertIn("read", settings["tools"])
        self.assertNotIn("api_key", settings)
        code, out, err = self.execute(["tools"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Backend  not configured", out)
        self.assertIn("read", out)
        self.assertFalse(backends.CONFIG_DIR.exists())

    def test_backend_free_profile_filtering(self) -> None:
        """Profiles can filter local tools without inventing backend capabilities."""
        profile = self.root / "profile.json"
        profile.write_text(json.dumps({"model": {"tools": ["read"]}}))
        for args in (
            ["--profile", str(profile), "config", "show"],
            ["config", "show", "--profile=" + str(profile)],
        ):
            with self.subTest(args=args):
                code, out, err = self.execute(args)
                self.assertEqual((code, err), (0, ""))
                self.assertEqual(json.loads(out)["tools"], ["read"])

    def test_models_requires_backend_with_one_next_step(self) -> None:
        """A model listing cannot be fabricated from defaults on first run."""
        for terminal in (False, True):
            with self.subTest(terminal=terminal):
                code, out, err = self.execute(["models"], terminal=terminal)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("No backend configured.", err)
                self.assertIn(commands._backend_next_step(), err)
                self.assertEqual(err.count("Next step:"), 1)

    def test_configured_doctor_keeps_provider_checks(self) -> None:
        """Environment and saved backends retain the existing credential probe."""
        for saved in (False, True):
            with self.subTest(saved=saved):
                if saved:
                    backends.CONFIG_DIR.mkdir()
                    backends.CONFIG_FILE.write_text(
                        json.dumps({"backend": "anthropic"})
                    )
                    os.environ.pop("BACKEND", None)
                else:
                    os.environ["BACKEND"] = "anthropic"
                with (
                    mock.patch.object(
                        configure, "verify_api_key", return_value=("ok", "")
                    ) as probe,
                    mock.patch.object(
                        commands.subprocess, "run", side_effect=FileNotFoundError
                    ),
                    mock.patch.object(commands.shutil, "which") as which,
                ):
                    code, out, err = self.execute(["doctor"])
                self.assertEqual((code, err), (0, ""))
                self.assertIn("Backend  anthropic", out)
                self.assertIn("Credential probe  ok", out)
                self.assertNotIn("No backend configured", out)
                self.assertNotIn("Wrencode  ", out)
                probe.assert_called_once_with()
                which.assert_not_called()
                backends.BACKEND = ""

    def test_invalid_backend_is_not_treated_as_unconfigured(self) -> None:
        """Explicit invalid selections keep the resolver's own failure."""
        os.environ["BACKEND"] = "missing"
        code, out, err = self.execute(["doctor"])
        self.assertEqual(code, 1)
        self.assertIn("Unknown BACKEND", out + err)
        self.assertNotIn("No backend configured", out + err)

    def test_unknown_arguments_fail_before_all_dispatch(self) -> None:
        """Typos fail equally early with no setup and with an explicit backend."""
        cases = (
            (["docter"], "docter", "Did you mean doctor?"),
            (["--nonsense"], "--nonsense", ""),
            (["--modle", "x", "-p", "hi"], "--modle", ""),
            (
                ["--max-truns=3", "-p", "hi"],
                "--max-truns=3",
                "Did you mean --max-turns?",
            ),
            (["config", "shwo"], "shwo", "Did you mean show?"),
            (["login", "claud"], "claud", "Did you mean claude?"),
            (["auth", "staus"], "staus", "Did you mean status?"),
            (
                ["connect", "test", "--bakend", "ollama"],
                "--bakend",
                "Did you mean --backend?",
            ),
            (["doctor", "--nonsense"], "--nonsense", ""),
            (["synthesize", "--nonsense"], "--nonsense", ""),
            (["-c", "unknown", "--nonsense"], "--nonsense", ""),
            (["--help", "--nonsense"], "--nonsense", ""),
            (["--nonsense", "--uninstall"], "--nonsense", ""),
        )
        for backend in ("", "ollama"):
            for args, argument, suggestion in cases:
                with (
                    self.subTest(backend=backend, args=args),
                    mock.patch.dict(os.environ, {"BACKEND": backend}),
                    mock.patch.object(
                        manager, "process", side_effect=AssertionError("dispatch")
                    ),
                    mock.patch.object(
                        backends, "load_config", side_effect=AssertionError("config")
                    ),
                    mock.patch.object(
                        configure,
                        "resolve_configuration",
                        side_effect=AssertionError("resolve"),
                    ),
                ):
                    code, out, err = self.execute(args, terminal=True)
                self.assertEqual((code, out), (2, ""))
                self.assertIn(argument, err)
                self.assertIn(suggestion, err)
                self.assertIn("wrencode --help", err)

    def test_no_spurious_suggestion_for_unrelated_word(self) -> None:
        """An unrelated subcommand gets help guidance but no misleading correction."""
        code, _, err = self.execute(["zzzzzzzz"])
        self.assertEqual(code, 2)
        self.assertNotIn("Did you mean", err)

    def test_messages_for_sentences_and_dash_values(self) -> None:
        """A bare sentence points to -p; a dash value shows the form that works."""
        for args, expected in (
            (["fix the bug"], 'wrencode -p "..."'),
            (["--modle", "x"], "Unknown argument '--modle'."),
            (["-p", "- a list"], "Write --print=VALUE"),
            (["-p", "hi", "--temperature", "-1"], "Write --temperature=VALUE"),
        ):
            with self.subTest(args=args):
                with (
                    redirect_stderr(io.StringIO()) as err,
                    self.assertRaises(SystemExit) as stopped,
                ):
                    app._validate_cli_args(args)
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn(expected, err.getvalue())
                self.assertNotIn("--profile", err.getvalue())

    def test_forms_that_still_pass(self) -> None:
        """The equals form, a missing value and the older setup flag are accepted."""
        for args in (
            ["--print=- a list"],
            ["-p", "--max-turns", "1"],
            ["-p", "--max-turns=1"],
            ["--configure"],
        ):
            with self.subTest(args=args):
                app._validate_cli_args(args)

    def test_every_help_option_and_command_is_accepted(self) -> None:
        """Keep the validator's single table synchronized with all help spellings."""
        with redirect_stdout(io.StringIO()) as output:
            app.print_help()
        help_text = output.getvalue()
        help_flags = set(re.findall(r"(?<!\w)--?[A-Za-z][A-Za-z-]*", help_text))
        table_flags = {name for names, _, _ in app._CLI_OPTIONS for name in names}
        # Accepted for readers of earlier docs, deliberately not advertised.
        self.assertEqual(help_flags, table_flags - {"--configure"})
        section = help_text.split("Subcommands:\n", 1)[1].split("Slash commands:", 1)[0]
        help_commands = set(re.findall(r"(?m)^([a-z]+)\b", section))
        help_commands.update(re.findall(r"\|\s+([a-z]+)\b", section))
        self.assertEqual(help_commands, set(app._CLI_COMMANDS))
        for names, owners, mode in app._CLI_OPTIONS:
            owner = "run" if "*" in owners else owners[0]
            prefix = {
                "run": [],
                "login": ["login", "chatgpt"],
                "connect": ["connect", "server"],
                "synthesize": ["synthesize", "transcript.json"],
            }[owner]
            for flag in names:
                for inline in (
                    (False, True)
                    if flag.startswith("--") and mode != "flag"
                    else (False,)
                ):
                    args = [*prefix, flag]
                    if mode != "flag":
                        args = (
                            [*prefix, flag + "=value"] if inline else [*args, "value"]
                        )
                    with self.subTest(args=args):
                        app._validate_cli_args(args)
        examples = (
            ["login", "claude"],
            ["logout", "claude"],
            ["login", "chatgpt", "--account", "work", "--file-store"],
            ["login", "openai"],
            ["login", "anthropic"],
            ["login", "openrouter"],
            ["auth", "status"],
            ["auth", "reset", "chatgpt", "--account=work"],
            [
                "connect",
                "server",
                "--backend",
                "ollama",
                "--host",
                "http://localhost",
                "--model",
                "m",
                "--account",
                "work",
            ],
            ["connections"],
            ["disconnect", "server"],
            ["doctor"],
            ["config", "show"],
            ["models"],
            ["tools"],
            ["uninstall"],
            ["synthesize", "file.json"],
            ["synthesize", "merge"],
            ["synthesize", "diff"],
            ["synthesize", "log"],
        )
        self.assertEqual({args[0] for args in examples}, set(app._CLI_COMMANDS))
        for args in examples:
            with self.subTest(args=args):
                self.assertIn(args[0], help_text)
                app._validate_cli_args(args)

    def test_dash_values_and_positional_subcommand_arguments(self) -> None:
        """Retain stdin, inline dash values, parser negatives and synthesis paths."""
        examples = (
            ["-p", "-"],
            ["-p"],
            ["--print=-dash"],
            ["--temperature=-0.5", "-p", "hi"],
            ["--verify=-command", "-p", "hi"],
            ["--profile=-profile.json", "tools"],
            ["connect", "server", "--backend=ollama", "--model=-model"],
            ["connect", "server", "--backend", "ollama", "--model", "-1"],
            ["connect", "server", "--backend", "ollama", "--model", "-.5"],
            ["connect", "--backend=ollama", "--", "server"],
            ["login", "--", "chatgpt"],
            ["connections", "--"],
            ["synthesize", "a.json", "directory", "--out", "-output", "--all"],
            ["synthesize", "diff", "a.json", "-o", "-output"],
            ["synthesize", "log", "a.json", "b.json"],
            ["--profile", "profile.json", "synthesize", "--all", "-o", "out"],
            ["uninstall", "--legacy-tail", "word"],
            ["--uninstall", "--legacy-tail", "word"],
        )
        for args in examples:
            with self.subTest(args=args):
                app._validate_cli_args(args)
        with mock.patch.object(app, "run_headless", return_value=0) as run:
            self.assertEqual(self.execute(["-p", "-"], stdin="from stdin")[0], 0)
            run.assert_called_once_with("from stdin", "text", 0, None, "")

    def test_native_claude_and_login_dispatch(self) -> None:
        """Native help/version/doctor and provider login reach their existing owners."""
        for selector in (["-c", "claude"], ["--connection=review"]):
            for tail in ([], ["doctor"], ["--help"], ["-h"], ["--version"], ["-V"]):
                with (
                    self.subTest(selector=selector, tail=tail),
                    mock.patch.object(
                        manager, "settings", return_value={"backend": "claude"}
                    ),
                    mock.patch.object(claude, "launch", return_value=7) as launch,
                ):
                    self.assertEqual(self.execute([*selector, *tail])[0], 7)
                    launch.assert_called_once_with(tail, "")
        with mock.patch.object(claude, "authenticate", return_value=0) as authenticate:
            self.assertEqual(self.execute(["login", "claude"])[0], 0)
            authenticate.assert_called_once_with("login")

    def test_synthesis_dash_prefixed_input_path(self) -> None:
        """Existing dash-prefixed transcript paths remain inputs, not bad options."""
        (self.workspace / "-chat.json").write_text("[]")
        previous = pathlib.Path.cwd()
        try:
            os.chdir(self.workspace)
            with (
                mock.patch.object(configure, "resolve_configuration"),
                mock.patch.object(app.synthesize, "run_synthesize") as synthesize,
            ):
                self.assertEqual(self.execute(["synthesize", "-chat.json"])[0], 0)
                synthesize.assert_called_once_with(
                    ["-chat.json"], None, interactive=True, mode="merge"
                )
        finally:
            os.chdir(previous)

    def test_synthesize_and_uninstall_dispatch(self) -> None:
        """Validation leaves delegated output paths and uninstall tails intact."""
        args = ["synthesize", "diff", "chat.json", "--out", "-output", "--all"]
        with (
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(app.synthesize, "run_synthesize") as synthesize,
        ):
            self.assertEqual(self.execute(args)[0], 0)
            synthesize.assert_called_once_with(
                ["chat.json"], "-output", interactive=False, mode="diff"
            )
        for args in (["uninstall", "--legacy-tail"], ["--uninstall", "word"]):
            with mock.patch.object(configure, "uninstall") as uninstall:
                self.assertEqual(self.execute(args)[0], 0)
                uninstall.assert_called_once_with()
