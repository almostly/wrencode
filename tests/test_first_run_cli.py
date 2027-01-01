"""Exercise first-run diagnostics and argument validation without user state."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from wrencode import app, backends, configure, ui
from wrencode.auth import chatgpt, claude, manager, storage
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
        previous = pathlib.Path.cwd()
        os.chdir(self.workspace)
        self.addCleanup(os.chdir, previous)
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
            mock.patch.object(
                configure, "uninstall", side_effect=AssertionError("uninstall")
            ),
            mock.patch.object(
                configure,
                "choose_backend_interactive",
                side_effect=AssertionError("setup"),
            ),
            mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")),
            mock.patch.object(
                backends, "get_response", side_effect=AssertionError("provider")
            ),
            mock.patch.object(
                backends, "complete", side_effect=AssertionError("provider")
            ),
            mock.patch.object(chatgpt, "login", side_effect=AssertionError("login")),
            mock.patch.object(chatgpt, "logout", side_effect=AssertionError("logout")),
            mock.patch.object(chatgpt, "reset", side_effect=AssertionError("reset")),
            mock.patch.object(
                claude, "authenticate", side_effect=AssertionError("login/logout")
            ),
            mock.patch.object(
                storage, "native_vault", side_effect=AssertionError("keyring")
            ),
            mock.patch.object(
                manager.getpass, "getpass", side_effect=AssertionError("API key")
            ),
            mock.patch.object(
                app, "_warn_dotenv_ignored", side_effect=AssertionError("setup")
            ),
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
                if isinstance(exc.code, str):
                    print(exc.code, file=sys.stderr)
                    code = 1
                else:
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

    def doctor_credit(self, backend, model, pages):
        """Run doctor with an accepted key and the provider's account pages stubbed."""
        asked = []

        def open_url(request, timeout=0):
            """Answer an account page; anything else would be a paid or real call."""
            asked.append((request.get_method(), request.full_url))
            self.sent = dict(request.header_items())
            answer = pages[request.full_url]
            if isinstance(answer, Exception):
                raise answer
            return contextlib.nullcontext(io.BytesIO(json.dumps(answer).encode()))

        key_env = backends.BACKEND_SPECS[backend]["key_env"]
        with (
            mock.patch.dict(
                os.environ, {"BACKEND": backend, "MODEL": model, key_env: "sk-fake"}
            ),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            mock.patch.object(configure, "open_url", open_url),
            mock.patch.object(
                commands.subprocess, "run", side_effect=FileNotFoundError
            ),
        ):
            code, out, err = self.execute(["doctor"])
        backends.BACKEND = ""
        self.assertEqual(err, "")
        self.assertNotIn("sk-fake", out)
        self.assertNotIn("Credit", out)  # it is a balance, not what can be spent
        self.assertIn("Credential probe  ok", out)
        return code, out, asked

    def test_doctor_reports_the_account_balance_as_information(self) -> None:
        """What the provider's page says, in plain words, and never a verdict."""
        credits = "https://openrouter.ai/api/v1/credits"
        forbidden = urllib.error.HTTPError(credits, 403, "Forbidden", {}, None)
        unreadable = (
            "Account balance  not checked (the provider's answer could not be read)"
        )
        for data, line in (
            ({"total_credits": 10, "total_usage": 2.5}, "Account balance  $7.50\n"),
            (
                {"total_credits": "10", "total_usage": "9.998"},
                "Account balance  <$0.01\n",
            ),
            (
                {"total_credits": 10, "total_usage": 10},
                "Account balance  none left\n",
            ),
            (
                {"total_credits": 1, "total_usage": 3},
                "Account balance  in debt by $2.00; requests may fail\n",
            ),
            (
                {
                    "total_credits": 0,
                    "total_usage": 0,
                    "grant_credits": 5,
                    "grant_usage": 1,
                },
                "Account balance  none left; grants $4.00 (may be limited to some models)\n",
            ),
            # A grant given without its usage is left out, not counted in full.
            (
                {"total_credits": 2, "total_usage": 1, "grant_credits": 5},
                "Account balance  $1.00\n",
            ),
            ({}, unreadable),
            ({"total_credits": 10}, unreadable),
            ({"total_credits": 10, "total_usage": None}, unreadable),
            ({"total_credits": True, "total_usage": 0}, unreadable),
            ({"total_credits": "NaN", "total_usage": 0}, unreadable),
            ({"total_credits": "infinity", "total_usage": 0}, unreadable),
            ({"total_credits": "<b>9</b>", "total_usage": 0}, unreadable),
            ({"total_credits": [10], "total_usage": 0}, unreadable),
        ):
            for model in ("a/b", "a/b:free", "openrouter/free"):
                with self.subTest(data=data, model=model):
                    code, out, asked = self.doctor_credit(
                        "openrouter", model, {credits: {"data": data}}
                    )
                    self.assertIn(line, out)
                    self.assertEqual(code, 0)  # never decided by the balance
                    self.assertEqual(asked, [("GET", credits)])
                    self.assertNotIn("<b>", out)  # nothing the provider sent is echoed
                    self.assertNotIn("nan", out.lower())
        for pages, line in (
            (
                {credits: forbidden},
                "Account balance  not checked (this key may not read it)",
            ),
            (
                {credits: OSError("secret detail")},
                "not checked (the provider could not be asked)",
            ),
            (
                {credits: ["not", "an", "object"]},
                "not checked (the provider could not be asked)",
            ),
        ):
            with self.subTest(line=line):
                code, out, _ = self.doctor_credit("openrouter", "a/b", pages)
                self.assertIn(line, out)
                self.assertEqual(code, 0)
                self.assertNotIn("secret detail", out)
        balance = "https://api.nano-gpt.com/api/check-balance"  # the documented host
        for answer, line in (
            ({"usd_balance": "12.5"}, "USD balance  $12.50\n"),
            ({"usd_balance": "12.5", "nano_balance": "oops"}, "USD balance  $12.50\n"),
            (
                {"usd_balance": "0", "nano_balance": "2.31"},
                "USD balance  none left; Nano balance 2.31\n",
            ),
            (
                {"usd_balance": "-1", "nano_balance": 0},
                "in debt by $1.00; requests may fail; Nano balance 0\n",
            ),
            ({}, unreadable),
            ({"usd_balance": "infinity"}, unreadable),
            ({"usd_balance": False}, unreadable),
        ):
            with self.subTest(answer=answer):
                code, out, asked = self.doctor_credit(
                    "nanogpt", "m:free", {balance: answer}
                )
                self.assertIn(line, out)
                self.assertEqual((code, asked), (0, [("POST", balance)]))
                self.assertNotIn("will fail", out)  # no prediction is made
        self.assertEqual(self.sent["X-api-key"], "sk-fake")  # the documented header
        self.assertNotIn("Authorization", self.sent)

    def test_doctor_says_when_the_balance_was_not_checked(self) -> None:
        """Providers with no free balance page get a plain statement, and no request."""
        for backend in ("anthropic", "openai"):
            with self.subTest(backend=backend):
                code, out, asked = self.doctor_credit(backend, "m", {})
                self.assertEqual((code, asked), (0, []))
                self.assertIn(
                    "Account balance  not checked "
                    "(the provider offers no free way to check it)",
                    out,
                )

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
            (["mystery", "synthesize", "a"], "mystery", ""),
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
                self.assertNotIn(argument, (out + err).replace(suggestion, ""))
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
            (["--modle", "x"], "Unknown option (argument 1)."),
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

    def test_a_missing_profile_does_not_repeat_its_path(self) -> None:
        """Headless runs report a profile error without the typed value."""
        from wrencode.profiles import load_profile

        with self.assertRaises(ValueError) as raised:
            load_profile("sk-DEMOSECRET")
        self.assertIn("cannot load model profile", str(raised.exception))
        self.assertNotIn("sk-DEMOSECRET", str(raised.exception))

    def test_synthesis_never_trades_a_named_input_for_history(self) -> None:
        """A file named like a flag is read; a stray flag stops before discovery."""
        flags = ("--yes", "--auto-approve", "--configure", "--profile", "-p")
        self.addCleanup(os.chdir, pathlib.Path.cwd())
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            for flag in flags:
                with self.subTest(flag=flag):
                    with (
                        redirect_stderr(io.StringIO()) as err,
                        self.assertRaises(SystemExit) as stopped,
                    ):
                        app._validate_cli_args(["synthesize", "--all", flag])
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertTrue(err.getvalue())
                    pathlib.Path(flag).write_text("{}", encoding="utf-8")
                    parsed = app._validate_cli_args(["synthesize", "--all", flag])
                    self.assertEqual(parsed.positionals, [flag])
                    self.assertEqual(set(parsed.options), {"--all"})
                    pathlib.Path(flag).unlink()
            for inline in ("--out=public.jsonl", "--all=a.jsonl", "--print=b.jsonl"):
                with self.subTest(inline=inline):
                    pathlib.Path(inline).write_text("{}", encoding="utf-8")
                    parsed = app._validate_cli_args(["synthesize", "--all", inline])
                    self.assertEqual(parsed.positionals, [inline])
                    self.assertEqual(set(parsed.options), {"--all"})
                    pathlib.Path(inline).unlink()
            parsed = app._validate_cli_args(["synthesize", "--all", "--out=new.md"])
            self.assertEqual(parsed.options["--out"], ["new.md"])
            parsed = app._validate_cli_args(["synthesize", "a.jsonl", "--yes"])
            self.assertEqual(parsed.positionals, ["a.jsonl"])
            os.chdir(pathlib.Path(directory).parent)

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
                "connect": ["connect", "server", "--backend=ollama"],
                "synthesize": ["synthesize", "transcript.json"],
            }[owner]
            for flag in names:
                for inline in (
                    (False, True)
                    if flag.startswith("--") and mode != "flag"
                    else (False,)
                ):
                    args = [*prefix, flag]
                    value = "ollama" if flag == "--backend" else "value"
                    if mode != "flag":
                        args = (
                            [*prefix, flag + "=" + value] if inline else [*args, value]
                        )
                    if owner == "run" and flag in {
                        "--max-cost",
                        "--require-tool",
                        "--verify",
                        "--output-format",
                        "--max-turns",
                        "--temperature",
                        "--max-output-tokens",
                        "--trace",
                        "--json-schema",
                    }:
                        args.extend(["-p", "hi"])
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
            ["synthesize", "a.json", "directory", "--out=-output", "--all"],
            ["synthesize", "diff", "a.json", "--out=-output"],
            ["synthesize", "log", "a.json", "b.json"],
            ["--profile", "profile.json", "synthesize", "--all", "-o", "out"],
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
        """Only exact uninstall invocations reach the destructive action."""
        args = ["synthesize", "diff", "chat.json", "--out=-output", "--all"]
        with (
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(app.synthesize, "run_synthesize") as synthesize,
        ):
            self.assertEqual(self.execute(args)[0], 0)
            synthesize.assert_called_once_with(
                ["chat.json"], "-output", interactive=False, mode="diff"
            )
        for args in (["uninstall"], ["--uninstall"]):
            with mock.patch.object(configure, "uninstall") as uninstall:
                self.assertEqual(self.execute(args)[0], 0)
                uninstall.assert_called_once_with()

    def test_uninstall_rejects_every_extra_argument(self) -> None:
        """Malformed uninstall requests cannot reach configuration or dispatch."""
        cases = [
            ["uninstall", "--hep"],
            ["doctor", "typo", "--uninstall"],
            ["synthesize", "--out", "--uninstall"],
            ["uninstall", "doctor"],
            ["uninstall", "--help", "extra"],
            ["--uninstall", "--help", "--yes"],
            ["-c", "openai", "uninstall"],
        ]
        for spelling, extra in itertools.product(
            ("uninstall", "--uninstall"),
            ("--legacy-tail", "word", "--yes", "--version", "--uninstall"),
        ):
            cases.extend(([spelling, extra], [extra, spelling]))
        for args in cases:
            with (
                self.subTest(args=args),
                mock.patch.object(
                    manager, "process", side_effect=AssertionError("dispatch")
                ),
                mock.patch.object(
                    configure,
                    "resolve_configuration",
                    side_effect=AssertionError("resolve"),
                ),
            ):
                code, out, err = self.execute(args, terminal=True)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("wrencode --help", err)

    def test_uninstall_help_never_uninstalls(self) -> None:
        """Help is the sole allowed accompaniment to either uninstall spelling."""
        for spelling, help_flag, reverse in itertools.product(
            ("uninstall", "--uninstall"), ("--help", "-h"), (False, True)
        ):
            args = [spelling, help_flag]
            if reverse:
                args.reverse()
            with self.subTest(args=args):
                code, out, err = self.execute(args)
                self.assertEqual((code, err), (0, ""))
                self.assertIn("Usage: wrencode", out)

    def test_argument_errors_never_echo_fake_secrets(self) -> None:
        """Unknown input, conversions and argparse errors redact both streams."""
        secret = "sk-DEMOSECRET"
        cases = [
            [f"--api-key={secret}"],
            [secret],
            [secret, "synthesize", "a"],
            ["-p", f"--api-key={secret}"],
            ["-p", "hi", f"--temperature={secret}"],
            ["connect", "demo", "--backend", secret],
            ["-p", "hi", "--max-output-tokens", secret],
            ["-p", "hi", "--max-cost", secret],
            ["-p", "hi", "--require-tool", secret],
            ["-p", "hi", "--json-schema", secret],
            ["-p", "hi", "--output-format", secret],
            ["-p", "hi", "--max-turns", secret],
            ["login", secret],
            ["auth", "status", secret],
            ["--profile", secret, "tools"],
            ["-c", secret, "doctor"],
        ]
        for args in cases:
            with (
                self.subTest(args=args),
                mock.patch.object(
                    configure,
                    "resolve_configuration",
                    side_effect=AssertionError("resolve"),
                ),
            ):
                code, out, err = self.execute(args, terminal=True)
                self.assertEqual(code, 2)
                self.assertNotIn(secret, out)
                self.assertNotIn(secret, err)
        for args in (
            ["connect", "demo", "--backend", secret],
            ["login", secret],
            ["connections", secret],
        ):
            with (
                self.subTest(direct=args),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit) as stopped,
            ):
                manager.process(args)
            self.assertEqual(stopped.exception.code, 2)
            self.assertNotIn(secret, out.getvalue() + err.getvalue())

    def test_connection_is_removed_before_binding_values(self) -> None:
        """Restore baseline meanings when a connection interrupts a value pair."""
        for args, fmt in (
            (["-p", "-c", "openai", "hi"], "text"),
            (["--print", "--connection=openai", "hi"], "text"),
            (["--output-format", "-c", "openai", "json", "-p", "hi"], "json"),
        ):
            with (
                self.subTest(args=args),
                mock.patch.object(
                    manager, "settings", return_value={"backend": "openai"}
                ) as settings,
                mock.patch.object(app, "run_headless", return_value=0) as run,
            ):
                self.assertEqual(self.execute(args)[0], 0)
                settings.assert_called_once_with("openai")
                self.assertEqual(manager.PENDING, "openai")
                run.assert_called_once_with("hi", fmt, 0, None, "")
        with (
            mock.patch.object(manager, "settings", return_value={"backend": "openai"}),
            mock.patch.object(commands, "inspect_command", return_value=0) as inspect,
        ):
            self.assertEqual(
                self.execute(["--profile", "-c", "openai", "x", "doctor"])[0], 0
            )
            self.assertEqual(os.environ["WRENCODE_PROFILE"], "x")
            inspect.assert_called_once_with(["doctor"])

    def test_options_cannot_change_command_dispatch(self) -> None:
        """Command selection is independent of valid flag placement."""
        for args, expected in (
            (["--yes", "doctor"], ["doctor"]),
            (["--configure", "tools"], ["tools"]),
        ):
            with (
                self.subTest(args=args),
                mock.patch.object(
                    commands, "inspect_command", return_value=0
                ) as inspect,
            ):
                self.assertEqual(self.execute(args)[0], 0)
                inspect.assert_called_once_with(expected)
        with (
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(app.synthesize, "run_synthesize") as synthesize,
        ):
            self.assertEqual(self.execute(["synthesize", "--out=x", "a"])[0], 0)
            synthesize.assert_called_once_with(
                ["a"], "x", interactive=True, mode="merge"
            )
        for args in (
            ["synthesize", "--out"],
            ["synthesize", "-o"],
            ["doctor", "doctor"],
            ["tools", "doctor"],
            ["-p", "hi", "doctor"],
            ["synthesize", "--temperature=0"],
            ["--temperature=0"],
            ["--output-format=json"],
        ):
            with (
                self.subTest(args=args),
                mock.patch.object(
                    manager, "process", side_effect=AssertionError("dispatch")
                ),
            ):
                code, out, err = self.execute(args, terminal=True)
                self.assertEqual((code, out), (2, ""))
                self.assertTrue(err)
        code, out, err = self.execute(["-c", "openai", "login", "chatgpt"])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("login takes no connection", err)

    def test_parser_and_main_dispatch_agree_for_combinations(self) -> None:
        """Cross command/option/value boundaries without running any real action."""
        fragments = (
            [],
            ["--yes"],
            ["--configure"],
            ["--help"],
            ["--profile=x"],
            ["-c", "openai"],
            ["-p", "hi"],
            ["--out=x"],
            ["--uninstall"],
            ["--api-key=sk-DEMOSECRET"],
            ["doctor"],
        )
        commands_to_try = (
            [],
            ["doctor"],
            ["tools"],
            ["config", "show"],
            ["synthesize", "a"],
            ["login", "chatgpt"],
            ["uninstall"],
        )
        for prefix, command, suffix in itertools.product(
            fragments, commands_to_try, fragments
        ):
            args = [*prefix, *command, *suffix]
            with self.subTest(args=args):
                parsed = None
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    try:
                        parsed = app._validate_cli_args(args)
                    except SystemExit as exc:
                        self.assertEqual(exc.code, 2)
                with (
                    mock.patch.object(
                        manager, "settings", return_value={"backend": "openai"}
                    ),
                    mock.patch.object(manager, "command") as account,
                    mock.patch.object(
                        commands, "inspect_command", return_value=0
                    ) as inspect,
                    mock.patch.object(app.synthesize, "run_synthesize") as synthesize,
                    mock.patch.object(configure, "resolve_configuration") as resolve,
                    mock.patch.object(configure, "uninstall") as uninstall,
                    mock.patch.object(app, "print_help") as help_command,
                    mock.patch.object(
                        manager, "_parse_command", wraps=manager._parse_command
                    ) as account_parser,
                    mock.patch.object(app, "run_headless", return_value=0) as headless,
                    mock.patch.object(
                        app, "_warn_dotenv_ignored", side_effect=SystemExit(73)
                    ) as setup,
                    mock.patch.object(
                        app, "_validate_cli_args", wraps=app._validate_cli_args
                    ) as parse,
                ):
                    code, out, err = self.execute(args, terminal=True)
                    parse.assert_called_once_with(args)
                    actions = {
                        "account": account,
                        "inspect": inspect,
                        "synthesize": synthesize,
                        "uninstall": uninstall,
                        "help": help_command,
                        "headless": headless,
                        "setup": setup,
                    }
                    actual = [name for name, action in actions.items() if action.called]
                    if (
                        mock.call([parsed.command, "--help"] if parsed else [])
                        in account_parser.call_args_list
                    ):
                        actual.append("help")
                    if parsed is None:
                        self.assertEqual((code, actual), (2, []))
                        resolve.assert_not_called()
                    else:
                        if "--help" in parsed.options:
                            expected = "help"
                        elif parsed.command in {
                            "login",
                            "logout",
                            "auth",
                            "connect",
                            "connections",
                            "disconnect",
                        }:
                            expected = "account"
                        elif parsed.command in {"doctor", "tools", "models", "config"}:
                            expected = "inspect"
                        elif parsed.command != "run":
                            expected = parsed.command
                        elif "--print" in parsed.options:
                            expected = "headless"
                        else:
                            expected = "setup"
                        self.assertEqual(actual, [expected])
                    self.assertNotIn("sk-DEMOSECRET", out + err)

    def test_synthesis_mode_is_bound_only_next_to_command(self) -> None:
        """Mode-named paths select explicit content, never unrelated history."""
        project = (
            self.root / ".claude" / "projects" / str(self.workspace).replace("/", "-")
        )
        project.mkdir(parents=True)
        (project / "history.jsonl").write_text(
            json.dumps({"role": "user", "content": "PROJECT_HISTORY_TRANSCRIPT"}) + "\n"
        )
        for mode in app.synthesize.SYNTH_MODES:
            (self.workspace / mode).write_text(
                json.dumps([{"role": "user", "content": "EXPLICIT_TRANSCRIPT"}])
            )
            for args, content, expected_mode in (
                (["synthesize", "--all", mode], "EXPLICIT_TRANSCRIPT", "merge"),
                (
                    ["synthesize", "--out=result", mode, "--all"],
                    "EXPLICIT_TRANSCRIPT",
                    "merge",
                ),
                (["synthesize", mode, "--all"], "PROJECT_HISTORY_TRANSCRIPT", mode),
            ):
                with (
                    self.subTest(args=args),
                    mock.patch.object(configure, "resolve_configuration"),
                    mock.patch.object(
                        backends, "complete", return_value="{}"
                    ) as provider,
                    mock.patch.object(
                        app.synthesize,
                        "_synth_extract",
                        wraps=app.synthesize._synth_extract,
                    ) as extract,
                ):
                    code, _, err = self.execute(args)
                self.assertEqual((code, err), (0, ""))
                extract.assert_called_once()
                self.assertEqual(extract.call_args.args[0]["turns"][0]["text"], content)
                self.assertEqual(
                    provider.call_args_list[0].args[0],
                    app.synthesize.SYNTH_EXTRACT_SYS,
                )
                self.assertIn(content, provider.call_args_list[0].args[1])
                other = (
                    "PROJECT_HISTORY_TRANSCRIPT"
                    if content == "EXPLICIT_TRANSCRIPT"
                    else "EXPLICIT_TRANSCRIPT"
                )
                self.assertNotIn(other, provider.call_args_list[0].args[1])
                self.assertEqual(
                    provider.call_args_list[-1].args[0],
                    app.synthesize.SYNTH_MODES[expected_mode],
                )
                parsed = app._validate_cli_args(args)
                self.assertEqual(parsed.synth_mode, expected_mode)

    def test_synthesis_output_values_fail_before_dispatch(self) -> None:
        """Empty or separately dash-prefixed output names cannot reach providers."""
        for output in (
            ["--out="],
            ["--out", ""],
            ["-o", ""],
            ["--out", "--hep"],
            ["-o", "--hep"],
            ["--out", "-name"],
            ["--out", "--all"],
        ):
            with (
                self.subTest(output=output),
                mock.patch.object(
                    manager, "process", side_effect=AssertionError("dispatch")
                ),
                mock.patch.object(
                    configure,
                    "resolve_configuration",
                    side_effect=AssertionError("resolve"),
                ),
            ):
                code, out, err = self.execute(["synthesize", "--all", *output])
            self.assertEqual((code, out), (2, ""))
            self.assertIn("--out", err)
            if output[-1].startswith("-") and output[-1] != "--out=":
                self.assertIn("--out=NAME", err)
            else:
                self.assertIn("non-empty", err)

    def test_synthesis_dash_output_names_keep_their_meaning(self) -> None:
        """Inline dash names and the baseline literal dash are output filenames."""
        (self.workspace / "chat.json").write_text(
            json.dumps([{"role": "user", "content": "chosen transcript"}])
        )
        for option, filename in (
            (["--out=-name"], "-name"),
            (["--out", "-"], "-"),
            (["-o", "-"], "-"),
        ):
            with (
                self.subTest(option=option),
                mock.patch.object(configure, "resolve_configuration"),
                mock.patch.object(backends, "complete", return_value="{}"),
            ):
                code, _, err = self.execute(
                    ["synthesize", "--all", "chat.json", *option]
                )
            self.assertEqual((code, err), (0, ""))
            self.assertEqual((self.workspace / filename).read_text(), "{}")

    def test_schema_and_skipped_paths_never_echo_secret_forms(self) -> None:
        """File errors and skipped paths reveal neither a key nor its path wrapper."""
        secret = "sk-DEMOSECRET"
        for value in (
            secret,
            f"https://user:{secret}@host.invalid/schema",
            f"./{secret}",
        ):
            for args, expected, status in (
                (["-p", "hi", "--json-schema", value], "No such file or directory", 2),
                (["synthesize", value], "skip path 1: not found", 1),
                (["--profile", value, "tools"], "cannot load model profile", 2),
                (["-c", value, "doctor"], "1-48 lowercase", 2),
            ):
                with (
                    self.subTest(args=args),
                    mock.patch.object(
                        app.synthesize,
                        "_claude_project_dir",
                        side_effect=AssertionError("unrelated history"),
                    ),
                    mock.patch.object(configure, "resolve_configuration"),
                ):
                    code, out, err = self.execute(args)
                self.assertEqual(code, status)
                self.assertIn(expected, out + err)
                for stream in (out, err):
                    self.assertNotIn(secret, stream)
                    self.assertNotIn(value, stream)

    def test_skipped_paths_use_their_input_positions(self) -> None:
        """Skip ordinals include earlier valid paths without exposing missing names."""
        (self.workspace / "chat").write_text("chosen transcript")
        with (
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(backends, "complete", return_value="{}"),
        ):
            code, out, err = self.execute(["synthesize", "chat", "sk-DEMOSECRET"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("skip path 2: not found", out)
        self.assertNotIn("sk-DEMOSECRET", out + err)

    def test_trusted_validation_keeps_actionable_advice(self) -> None:
        """Trusted messages retain installation, reset and numeric guidance."""
        for args, expected in (
            (
                ["-p", "hi", "--temperature=sk-DEMOSECRET"],
                "--temperature must be a number",
            ),
            (
                ["-p", "hi", "--max-output-tokens=sk-DEMOSECRET"],
                "--max-output-tokens must be a whole number",
            ),
            (
                ["-p", "hi", "--temperature=nan"],
                "temperature must be finite and between 0 and 2",
            ),
            (["auth", "reset", "chatgpt"], "requires a terminal"),
            (
                ["-c", "missing", "doctor"],
                "Unknown connection. Run `wrencode connections` to list them.",
            ),
        ):
            with self.subTest(args=args):
                code, out, err = self.execute(args)
            self.assertEqual(code, 2)
            self.assertIn(expected, out + err)
            self.assertNotIn("sk-DEMOSECRET", out + err)
        with mock.patch.object(
            chatgpt, "login", side_effect=ValueError("Install the chatgpt extra")
        ):
            code, out, err = self.execute(["login", "chatgpt"])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("Install the chatgpt extra", err)

    def test_os_errors_show_only_the_reason(self) -> None:
        """Account, inspection and setup boundaries never print OS filenames."""
        for owner, attribute, args in (
            (manager, "settings", ["-c", "openai", "doctor"]),
            (commands, "inspect_command", ["doctor"]),
            (configure, "resolve_configuration", ["synthesize", "--all"]),
        ):
            with (
                self.subTest(args=args),
                mock.patch.object(
                    owner,
                    attribute,
                    side_effect=OSError(13, "Permission denied", "sk-DEMOSECRET"),
                ),
            ):
                code, out, err = self.execute(args)
            self.assertEqual((code, out), (2, ""))
            self.assertEqual(err.strip(), "Permission denied")
        (self.workspace / "sk-DEMOSECRET").write_text("chosen transcript")
        with (
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(
                app.synthesize,
                "_synth_normalize",
                side_effect=OSError(13, "Permission denied", "sk-DEMOSECRET"),
            ),
        ):
            code, out, err = self.execute(["synthesize", "sk-DEMOSECRET"])
        self.assertEqual(code, 2)
        self.assertNotIn("sk-DEMOSECRET", out + err)
        self.assertEqual(err.strip(), "Permission denied")

    def test_stored_record_errors_do_not_include_names(self) -> None:
        """Damaged records and absent API keys use fixed, useful diagnostics."""
        for text in ("{", "[]", "{}"):
            path = self.root / "sk-DEMOSECRET.json"
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError) as raised:
                storage.read(path)
            self.assertEqual(str(raised.exception), "Invalid stored record")
        with (
            mock.patch.object(storage, "native_vault") as vault,
            self.assertRaises(ValueError) as raised,
        ):
            vault.return_value.get_password.return_value = None
            storage.service_key("openai", "work")
        self.assertEqual(
            str(raised.exception),
            "No stored API key. Run `wrencode login PROVIDER --account NAME`.",
        )

    def test_account_commands_must_go_first(self) -> None:
        """Account options cannot turn a later verb into an account action."""
        cases = [
            ["--account", "work", "logout", "openai"],
            ["--file-store", "login", "chatgpt"],
        ]
        for command in (
            "login",
            "logout",
            "auth",
            "connect",
            "connections",
            "disconnect",
        ):
            cases.extend(
                [
                    ["--yes", command],
                    ["--profile", "x", command],
                    ["-c", "openai", "--account", "work", command],
                ]
            )
        for args in cases:
            with (
                self.subTest(args=args),
                mock.patch.object(
                    manager, "process", side_effect=AssertionError("account dispatch")
                ),
            ):
                code, out, err = self.execute(args, terminal=True)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("command goes first", err)
        for args in (["--profile", "x", "doctor"], ["--yes", "doctor"]):
            with (
                self.subTest(args=args),
                mock.patch.object(
                    commands, "inspect_command", return_value=0
                ) as inspect,
            ):
                self.assertEqual(self.execute(args)[0], 0)
                inspect.assert_called_once_with(["doctor"])

    def test_account_commands_keep_their_own_help(self) -> None:
        """Every account verb shows its own argparse help without dispatching."""
        for command, flag in itertools.product(
            ("login", "logout", "auth", "connect", "connections", "disconnect"),
            ("--help", "-h"),
        ):
            with (
                self.subTest(command=command, flag=flag),
                mock.patch.object(
                    manager, "process", side_effect=AssertionError("account dispatch")
                ),
            ):
                code, out, err = self.execute([command, flag])
            self.assertEqual((code, err), (0, ""))
            self.assertIn(f"usage: wrencode {command}", out)
            self.assertNotIn("Subcommands:", out)
            if command == "login":
                self.assertIn("--file-store", out)
            if command == "connect":
                self.assertIn("--backend", out)
