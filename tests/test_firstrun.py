"""The first-run menu: each path, a rejected key, and Escape at each step."""

from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from wrencode import backends, configure, firstrun, ui
from wrencode.auth import chatgpt, claude, manager

from .support import strip_ansi

ESC = None  # what the picker returns for Escape
MENU = ["ollama", "chatgpt", "claude", "key", "more"]


def found(*models: str, reachable: bool = True) -> configure.ModelDiscovery:
    """Build what the Ollama probe reports."""
    return configure.ModelDiscovery(list(models), reachable, "" if reachable else "no")


class FirstRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = pathlib.Path(tmp.name).resolve() / "config"
        self.config.mkdir()
        self.titles: list[str] = []
        self.shown: list[list[str]] = []
        for patch in (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.multiple(
                backends, **{k: v for k, v in vars(backends).items() if k.isupper()}
            ),
            mock.patch.multiple(manager, ACTIVE="", PENDING=""),
            mock.patch.object(sys.stdin, "isatty", return_value=True),
            mock.patch.object(
                configure, "discover_ollama_models", return_value=found(reachable=False)
            ),
            mock.patch.object(configure, "missing_packages", return_value=""),
            mock.patch.object(claude, "_executable", side_effect=FileNotFoundError),
            mock.patch.object(ui, "ask_line", side_effect=AssertionError("asked")),
            mock.patch("getpass.getpass", side_effect=AssertionError("asked for key")),
            mock.patch("builtins.input", side_effect=AssertionError("asked")),
            mock.patch.object(
                configure, "verify_api_key", side_effect=AssertionError("checked")
            ),
            mock.patch.object(chatgpt, "login", side_effect=AssertionError("login")),
            mock.patch.object(claude, "launch", side_effect=AssertionError("launch")),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        backends.CONFIG_DIR = self.config
        backends.CONFIG_FILE = self.config / "config.json"
        backends.BACKEND = ""

    def saved(self) -> dict:
        """Return the saved config, or {} when nothing was written."""
        if not backends.CONFIG_FILE.exists():
            return {}
        return json.loads(backends.CONFIG_FILE.read_text())

    def menu(self, *choices, run=firstrun.run) -> str:
        """Answer each picker in turn and return what was printed.

        A choice is an index, ESC, or one of MENU's names for the top menu.
        Every answer must be used, and no picker may go unanswered.
        """
        answers = list(choices)

        def pick(title, options, **kwargs):
            self.titles.append(title)
            self.shown.append([strip_ansi(x) for x in kwargs.get("labels") or options])
            self.assertTrue(answers, f"unexpected picker: {title}")
            answer = answers.pop(0)
            return MENU.index(answer) if isinstance(answer, str) else answer

        self.left = None
        with (
            mock.patch.object(ui, "pick_from_list", pick),
            redirect_stdout(io.StringIO()) as out,
        ):
            try:
                run()
            except SystemExit as stop:
                self.left = stop.code
        self.assertEqual(answers, [], "answers left over")
        return strip_ansi(out.getvalue())

    def leaves(self, *choices) -> str:
        """Run the menu, ending with Escape at the top, and check nothing is saved."""
        out = self.menu(*choices, ESC)
        self.assertEqual(self.left, 0)
        self.assertIn("Nothing was set up or saved.", out)
        self.assertEqual(self.saved(), {})
        return out

    # --- the menu itself ---------------------------------------------------------------

    def test_menu_is_short_plain_and_says_what_is_ready(self):
        os.environ["OPENAI_API_KEY"] = "sk-not-shown"
        (self.config / "auth").mkdir()
        (self.config / "auth" / "default.json").write_text("{}")
        with (
            mock.patch.object(
                configure, "discover_ollama_models", return_value=found("a", "b")
            ),
            mock.patch.object(claude, "_executable", return_value="/bin/claude"),
            mock.patch("wrencode.transport.open_url") as network,
        ):
            out = self.leaves()
        network.assert_not_called()  # nothing but the mocked Ollama probe
        self.assertNotIn("sk-not-shown", out + repr(self.shown))
        self.assertEqual(
            self.shown[0],
            [
                "Use a local model (Ollama)  ready: 2 models installed",
                "Connect ChatGPT             ready: signed in",
                "Open Claude Code            ready: claude command found",
                "Use an API key              ready: OPENAI_API_KEY is set",
                "More providers              Bedrock, local servers, MLX and the rest",
            ],
        )
        self.assertIn("/theme light", out)  # told, not asked
        self.assertIn("BACKEND=ollama wrencode", out)
        self.assertIn("wrencode doctor", out)

    def test_menu_when_nothing_is_ready(self):
        with mock.patch.object(configure, "missing_packages", return_value="need"):
            out = self.leaves()
        self.assertEqual(
            self.shown[0],
            [
                "Use a local model (Ollama)  free, runs on this computer; not running yet",
                "Connect ChatGPT             needs an optional package",
                "Open Claude Code            claude command not found",
                "Use an API key              Anthropic, OpenAI or OpenRouter",
                "More providers              Bedrock, local servers, MLX and the rest",
            ],
        )
        self.assertIn("Nothing is ready yet", out)

    def test_the_first_ready_entry_is_preselected(self):
        seen = []

        def pick(title, options, **kwargs):
            seen.append(kwargs.get("initial_index"))

        with (
            mock.patch.object(claude, "_executable", return_value="/bin/claude"),
            mock.patch.object(ui, "pick_from_list", pick),
            redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            firstrun.run()
        self.assertEqual(seen, [2])

    # --- Ollama ------------------------------------------------------------------------

    def test_local_model_in_two_choices(self):
        with mock.patch.object(
            configure,
            "discover_ollama_models",
            side_effect=lambda *a, **k: found("llama3.2", "nomic-embed-text", "qwen"),
        ):
            out = self.menu("ollama", 1)
        self.assertEqual(self.saved(), {"backend": "ollama", "model": "qwen"})
        self.assertEqual((backends.BACKEND, backends.MODEL), ("ollama", "qwen"))
        self.assertEqual(self.shown[1], ["llama3.2", "qwen", "Use another address"])
        self.assertIn("ollama:qwen", out)
        self.assertEqual(len(self.titles), 2)

    def test_ollama_without_models_shows_the_pull_command_and_goes_back(self):
        with mock.patch.object(
            configure, "discover_ollama_models", return_value=found()
        ):
            out = self.leaves("ollama", 2)  # Back
        self.assertIn("has no models yet", out)
        self.assertIn("ollama pull llama3.2", out)

    def test_ollama_not_running_says_how_to_start_it_and_checks_again(self):
        probes = iter(
            [found(reachable=False), found(reachable=False), found("llama3.2")]
        )
        with mock.patch.object(
            configure,
            "discover_ollama_models",
            side_effect=lambda *a, **k: next(probes),
        ):
            out = self.menu("ollama", 0, 0)  # Check again, then the model
        self.assertIn("is not answering at http://localhost:11434", out)
        self.assertIn("ollama serve", out)
        self.assertEqual(self.saved(), {"backend": "ollama", "model": "llama3.2"})

    def test_ollama_at_another_address_is_saved_and_used_next_time(self):
        hosts = []

        def probe(host="", timeout=5):
            hosts.append(host)
            return found("phi") if host else found(reachable=False)

        with (
            mock.patch.object(configure, "discover_ollama_models", probe),
            mock.patch.object(ui, "ask_line", return_value="127.0.0.1:9999"),
        ):
            self.menu("ollama", 1, 0)  # another address, then the model
        self.assertEqual(hosts[-1], "http://127.0.0.1:9999")
        self.assertEqual(
            self.saved(),
            {
                "backend": "ollama",
                "model": "phi",
                "ollama_host": "http://127.0.0.1:9999",
            },
        )
        backends.BACKEND = backends.API_BASE = ""
        configure.resolve_configuration()  # the next start
        self.assertEqual(backends.API_BASE, "http://127.0.0.1:9999/v1/chat/completions")
        os.environ["OLLAMA_HOST"] = "http://env:1"  # the environment still wins
        configure.resolve_configuration()
        self.assertEqual(backends.API_BASE, "http://env:1/v1/chat/completions")

    def test_a_bad_ollama_address_is_refused_and_nothing_changes(self):
        with (
            mock.patch.object(ui, "ask_line", return_value="ftp://x y"),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(firstrun._ask_host(), "")

    def test_escape_in_each_ollama_step_goes_back_to_the_menu(self):
        with mock.patch.object(
            configure, "discover_ollama_models", return_value=found("llama3.2")
        ):
            self.leaves("ollama", ESC)
        self.assertEqual(self.titles[-1], self.titles[0])  # the top menu again
        self.titles.clear()
        self.leaves("ollama", ESC)  # from "not running"
        self.assertEqual(self.titles[-1], self.titles[0])

    # --- API key -----------------------------------------------------------------------

    def key_run(self, keys, checks, *choices, answers=(), model="gpt-x", leaves=False):
        """Go through "Use an API key" for OpenAI with scripted keys and checks."""
        keys, checks, answers = iter(keys), iter(checks), iter(answers)
        with (
            mock.patch("getpass.getpass", side_effect=lambda *a: next(keys)),
            mock.patch.object(
                configure, "verify_api_key", side_effect=lambda: next(checks)
            ),
            mock.patch.object(ui, "ask_line", side_effect=lambda *a: next(answers)),
            mock.patch.object(configure, "pick_model_interactive", return_value=model),
        ):
            run = self.leaves if leaves else self.menu
            out = run("key", 1, *choices)
        self.assertEqual(list(keys) + list(checks) + list(answers), [])
        return out

    def test_an_accepted_key_is_saved_after_the_check(self):
        out = self.key_run(["sk-good"], [("ok", "")])
        self.assertEqual(
            self.saved(), {"backend": "openai", "model": "gpt-x", "api_key": "sk-good"}
        )
        self.assertIn("OPENAI_API_KEY accepted", out)
        self.assertLess(out.index("accepted"), out.index("Saved to"))
        self.assertEqual(
            self.shown[1],
            ["Anthropic (Claude)", "OpenAI (GPT)", "OpenRouter (many models, one key)"],
        )

    def test_a_rejected_key_is_never_written(self):
        writes = []
        real = backends.save_config
        with mock.patch.object(
            backends, "save_config", lambda cfg: (writes.append(cfg), real(cfg))
        ):
            out = self.key_run(
                ["sk-bad", "sk-worse", ""],
                [("invalid", "HTTP 401"), ("invalid", "HTTP 401")],
                leaves=True,
            )
        self.assertEqual(writes, [])
        self.assertFalse(backends.CONFIG_FILE.exists())
        self.assertEqual(out.count("was rejected (HTTP 401). Nothing was saved."), 2)
        self.assertNotIn("sk-bad", out)
        self.assertEqual(backends.BACKEND, "")  # the session is as it was
        self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_a_rejected_key_then_a_good_one(self):
        self.key_run(["sk-bad", "sk-good"], [("invalid", "HTTP 401"), ("ok", "")])
        self.assertEqual(self.saved()["api_key"], "sk-good")

    def test_three_rejections_stop_asking(self):
        self.key_run(["a", "b", "c"], [("invalid", "HTTP 401")] * 3, leaves=True)

    def test_no_key_entered_goes_back(self):
        out = self.key_run([""], [("invalid", "no key")], leaves=True)
        self.assertIn("No key entered. Nothing was saved.", out)

    def test_a_key_that_cannot_be_checked_is_the_users_choice(self):
        out = self.key_run(
            ["sk-x"], [("unknown", "timed out")], answers=["n"], leaves=True
        )
        self.assertIn("Could not check OPENAI_API_KEY (timed out)", out)
        self.key_run(["sk-x"], [("unknown", "timed out")], answers=["y"])
        self.assertEqual(self.saved()["api_key"], "sk-x")

    def test_escape_at_each_key_step_goes_back(self):
        self.leaves("key", ESC)  # the provider list
        self.key_run(["sk-good"], [("ok", "")], model=None, leaves=True)  # the model
        with (
            mock.patch("getpass.getpass", side_effect=KeyboardInterrupt),
        ):
            self.leaves("key", 1)  # Ctrl-C at the key itself

    def test_a_rejected_key_leaves_a_good_saved_config_alone(self):
        good = {"backend": "anthropic", "model": "claude-x", "api_key": "sk-kept"}
        backends.save_config(good)
        backends.apply_backend("anthropic", "claude-x", "sk-kept")
        os.environ["OPENAI_API_KEY"] = "sk-env"
        keys = iter(["sk-bad", ""])
        with (
            mock.patch("getpass.getpass", side_effect=lambda *a: next(keys)),
            mock.patch.object(
                configure, "verify_api_key", return_value=("invalid", "HTTP 401")
            ),
            redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(configure.setup_backend("openai"))
        self.assertEqual(self.saved(), good)
        self.assertEqual(
            (backends.BACKEND, backends.MODEL, backends.API_KEY),
            ("anthropic", "claude-x", "sk-kept"),
        )
        self.assertEqual(os.environ["OPENAI_API_KEY"], "sk-env")

    def test_backend_command_also_checks_before_saving(self):
        good = {"backend": "ollama", "model": "llama3.2"}
        backends.save_config(good)
        backends.apply_backend("ollama", "llama3.2")
        names = configure.available_backends()
        keys = iter(["sk-bad", ""])
        with (
            mock.patch.object(ui, "pick_from_list", return_value=names.index("openai")),
            mock.patch("getpass.getpass", side_effect=lambda *a: next(keys)),
            mock.patch.object(
                configure, "verify_api_key", return_value=("invalid", "HTTP 401")
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            state = configure.switch_backend_runtime()
        self.assertIs(state, configure._MLX_UNCHANGED)
        self.assertEqual(self.saved(), good)
        self.assertEqual(backends.BACKEND, "ollama")
        self.assertIn("Cancelled.", out.getvalue())

    def test_a_provider_with_no_check_is_saved_with_a_note(self):
        with (
            mock.patch("getpass.getpass", return_value="tk-1"),
            mock.patch.object(configure, "pick_model_interactive", return_value="m"),
            mock.patch.object(
                configure, "verify_api_key", return_value=("unknown", "")
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertTrue(configure.setup_backend("tinker"))
        self.assertIn("cannot be checked for tinker", out.getvalue())
        self.assertEqual(self.saved()["api_key"], "tk-1")

    def test_bedrock_without_credentials_is_not_saved(self):
        with (
            mock.patch.object(
                configure,
                "verify_api_key",
                return_value=("invalid", "no AWS credentials"),
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertFalse(configure.setup_backend("bedrock"))
        self.assertIn("AWS_ACCESS_KEY_ID", out.getvalue())
        self.assertEqual(self.saved(), {})

    # --- ChatGPT -----------------------------------------------------------------------

    def test_chatgpt_already_signed_in_is_one_choice(self):
        (self.config / "auth").mkdir()
        (self.config / "auth" / "default.json").write_text("{}")
        self.menu("chatgpt")
        self.assertEqual(self.saved(), {"backend": "chatgpt", "model": ""})
        self.assertEqual(backends.BACKEND, "chatgpt")
        backends.BACKEND = ""
        configure.resolve_configuration()  # the next start needs no menu
        self.assertEqual(backends.BACKEND, "chatgpt")

    def test_chatgpt_signs_in_then_saves(self):
        with mock.patch.object(chatgpt, "login", side_effect=None) as login:
            out = self.menu("chatgpt", 0)
        login.assert_called_once_with("default")
        self.assertIn("opens your browser", out)
        self.assertEqual(self.saved()["backend"], "chatgpt")

    def test_chatgpt_escape_failure_and_interrupt_save_nothing(self):
        self.leaves("chatgpt", ESC)
        self.leaves("chatgpt", 1)  # Back
        for error, said in (
            (ValueError("Wrong ChatGPT account"), "did not complete: Wrong ChatGPT"),
            (KeyboardInterrupt(), "Sign-in cancelled"),
        ):
            with mock.patch.object(chatgpt, "login", side_effect=error):
                self.assertIn(said, self.leaves("chatgpt", 0))

    def test_chatgpt_without_its_package_gives_the_command_and_goes_back(self):
        with mock.patch.object(
            configure, "missing_packages", wraps=None, return_value="X: pip install Y"
        ):
            out = self.leaves("chatgpt")
        self.assertIn("X: pip install Y", out)

    # --- Claude Code -------------------------------------------------------------------

    def test_claude_code_opens_and_comes_back_to_the_menu(self):
        with (
            mock.patch.object(claude, "_executable", return_value="/bin/claude"),
            mock.patch.object(claude, "launch", side_effect=None, return_value=0) as go,
        ):
            out = self.leaves("claude")
        go.assert_called_once_with([])
        self.assertIn("Back in Wrencode setup", out)
        self.assertIn("wrencode -c claude", out)

    def test_claude_code_missing_says_how_to_get_it(self):
        self.assertIn(claude.INSTALL, self.leaves("claude"))

    # --- More providers ----------------------------------------------------------------

    def test_more_providers_offers_everything_and_escape_goes_back(self):
        self.leaves("more", ESC)
        names = configure.available_backends()
        self.assertEqual(len(self.shown[1]), len(names))
        for name in names:
            label = backends.BACKEND_SPECS[name]["label"]
            self.assertTrue(any(row.startswith(label) for row in self.shown[1]), name)

    def test_more_providers_sets_one_up(self):
        names = configure.available_backends()
        with (
            mock.patch.object(
                configure, "pick_model_interactive", return_value="served"
            ),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
        ):
            self.menu("more", names.index("openai-compatible"))
        self.assertEqual(self.saved()["backend"], "openai-compatible")

    def test_a_provider_missing_its_package_does_not_dead_end(self):
        names = configure.available_backends()
        with mock.patch.object(
            configure,
            "missing_packages",
            lambda b: "install it" if b == names[0] else "",
        ):
            out = self.leaves("more", 0)
        self.assertIn("install it", out)

    # --- who never sees the menu -------------------------------------------------------

    def test_existing_setups_and_scripts_never_see_the_menu(self):
        with mock.patch.object(firstrun, "run", side_effect=AssertionError("menu")):
            backends.save_config({"backend": "ollama", "model": "llama3.2"})
            configure.resolve_configuration()  # a saved config
            self.assertEqual(backends.BACKEND, "ollama")
            backends.CONFIG_FILE.unlink()
            os.environ["BACKEND"] = "openai"
            configure.resolve_configuration()  # BACKEND set
            self.assertEqual(backends.BACKEND, "openai")
            del os.environ["BACKEND"]
            with (
                mock.patch.object(manager, "PENDING", "chatgpt"),
                mock.patch.object(manager, "select") as select,
            ):
                configure.resolve_configuration()  # a named connection
            select.assert_called_once_with("chatgpt")
            for interactive, tty in ((False, True), (True, False)):
                with (
                    mock.patch.object(sys.stdin, "isatty", return_value=tty),
                    redirect_stdout(io.StringIO()) as out,
                    self.assertRaises(SystemExit) as stop,
                ):
                    configure.resolve_configuration(interactive=interactive)
                self.assertEqual(stop.exception.code, 1)
                self.assertIn("No backend configured.", out.getvalue())

    def test_a_new_user_at_a_terminal_gets_the_menu(self):
        with mock.patch.object(firstrun, "run") as run:
            configure.resolve_configuration()
        run.assert_called_once_with()

    # --- packages ----------------------------------------------------------------------

    def test_missing_packages_names_the_exact_command(self):
        mock.patch.stopall()
        with mock.patch("importlib.util.find_spec", return_value=None):
            said = configure.missing_packages("chatgpt")
            self.assertIn("pip install 'wrencode[chatgpt]'", said)
            self.assertIn(
                "pip install 'wrencode[mlx]'", configure.missing_packages("mlx")
            )
            with mock.patch.object(configure, "is_frozen", return_value=True):
                self.assertIn(
                    "standalone program does not carry",
                    configure.missing_packages("chatgpt"),
                )
        self.assertEqual(configure.missing_packages("ollama"), "")
        with mock.patch("importlib.util.find_spec", return_value=object()):
            self.assertEqual(configure.missing_packages("chatgpt"), "")


if __name__ == "__main__":
    unittest.main()
