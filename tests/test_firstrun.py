"""The first-run menu: each path, a rejected key, and Escape at each step."""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import termios
import textwrap
import time
import tty
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

from wrencode import backends, configure, firstrun, ui
from wrencode.auth import chatgpt, claude, manager

from .support import strip_ansi

ESC = None  # what the picker returns for Escape
# The real functions, for the tests of them: setUp replaces both for the rest.
MISSING_PACKAGES = configure.missing_packages
DISCOVER_OLLAMA = configure.discover_ollama_models
VERIFY_API_KEY = configure.verify_api_key
ASK_LINE = ui.ask_line
SRC = pathlib.Path(configure.__file__).resolve().parents[1]
ROWS = 220  # rows in the table of key combinations
MENU = ["ollama", "chatgpt", "claude", "key", "more"]


# A provider's list as it might arrive: old and new names, variants, aliases.
OPENROUTER = [
    "anthropic/claude-3-opus",
    "anthropic/claude-haiku-4.5",
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-sonnet-4.5",
    "anthropic/claude-sonnet-5.6",
    "anthropic/claude-sonnet-5.6:thinking",
    "deepseek/deepseek-chat-v3",
    "google/gemini-2.5-flash",
    "google/gemini-3-flash",
    "google/gemini-3-flash-preview",
    "google/gemini-3-pro",
    "meta-llama/llama-3.3-70b-instruct",
    "meta-llama/llama-4-70b-instruct:free",
    "openai/gpt-4o-mini",
    "openai/gpt-5.5",
    "openai/gpt-5.5-mini",
    "openai/gpt-5.5-pro",
    "openai/gpt-oss-120b",
    "qwen/qwen3-coder",
    "zzz/cheapest-alias",
]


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
        """Return the saved config, or {} when nothing was written.

        The mark saying which provider a key is for is checked here, once for
        every test, and left out of what is returned.
        """
        if not backends.CONFIG_FILE.exists():
            return {}
        cfg = json.loads(backends.CONFIG_FILE.read_text())
        owner = cfg.pop("api_key_for", None)
        if "api_key" in cfg and cfg.get("backend") and owner is not None:
            self.assertEqual(owner, backends.key_owner(cfg["backend"]))
        if "api_key" not in cfg:
            self.assertIsNone(owner)  # no key, no mark
        return cfg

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

    def test_with_ollama_host_set_the_server_listed_is_the_server_used(self):
        os.environ["OLLAMA_HOST"] = "http://127.0.0.1:7/secret-token?k=v"
        asked = []

        def probe(host="", timeout=5):
            asked.append(host)
            return found("phi")

        with mock.patch.object(configure, "discover_ollama_models", probe):
            out = self.menu("ollama", 0)
        # No other address is offered, so none can be listed and then not used.
        self.assertEqual(self.shown[1], ["phi"])
        self.assertEqual(set(asked), {""})  # only the OLLAMA_HOST server was asked
        self.assertIn("The address comes from OLLAMA_HOST", out)
        self.assertEqual(self.saved(), {"backend": "ollama", "model": "phi"})
        self.assertEqual(
            backends.API_BASE,
            "http://127.0.0.1:7/secret-token?k=v/v1/chat/completions",
        )
        # The address is shown without its path or query.
        self.assertIn("Ollama at http://127.0.0.1:7)", self.titles[1])
        self.assertNotIn("secret-token", out + repr(self.titles))
        with mock.patch.object(
            configure, "discover_ollama_models", return_value=found(reachable=False)
        ):
            out = self.menu("ollama", 1, ESC)  # Check again, Back: nothing else
        self.assertEqual(self.shown[-2], ["Check again", "Back"])
        self.assertNotIn("secret-token", out)

    def test_an_ollama_address_with_a_path_or_query_is_refused(self):
        for raw in ("http://127.0.0.1:9/tok", "127.0.0.1:9?k=v"):
            with (
                mock.patch.object(ui, "ask_line", return_value=raw),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(firstrun._ask_host(), "")
            self.assertIn("address only", out.getvalue())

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
            mock.patch.object(
                ui, "ask_line", side_effect=lambda *a, **how: next(answers)
            ),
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
        self.assertIn("OPENAI_API_KEY could not be checked for openai (timed out)", out)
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

    def test_an_unchecked_key_needs_a_plain_yes(self):
        good = {"backend": "anthropic", "model": "claude-x", "api_key": "sk-kept"}
        cases = [
            ("openai", ("unknown", ""), "", False),  # a failure with no text
            ("openai", ("unknown", ""), "n", False),
            ("openai", ("unknown", "timed out"), "maybe", False),
            ("tinker", ("unknown", ""), "", False),  # no check exists for it
            ("tinker", ("unknown", ""), "y", True),
            ("openai", ("unknown", ""), "yes", True),
        ]
        for backend, check, answer, saved in cases:
            with self.subTest(backend=backend, check=check, answer=answer):
                backends.save_config(good)
                asked = []
                with (
                    mock.patch("getpass.getpass", return_value="k-new"),
                    mock.patch.object(
                        configure, "pick_model_interactive", return_value="m"
                    ),
                    mock.patch.object(configure, "verify_api_key", return_value=check),
                    mock.patch.object(
                        ui,
                        "ask_line",
                        side_effect=lambda q, asked=asked, answer=answer, **how: (
                            asked.append(q) or answer
                        ),
                    ),
                    redirect_stdout(io.StringIO()) as out,
                ):
                    self.assertEqual(configure.setup_backend(backend), saved)
                self.assertEqual(len(asked), 1)  # always asked, once
                self.assertIn("could not be checked", out.getvalue())
                if saved:
                    self.assertEqual(self.saved()["api_key"], "k-new")
                else:
                    self.assertEqual(self.saved(), good)
        # With no one to ask, it is not saved.
        backends.save_config(good)
        with (
            mock.patch.object(sys.stdin, "isatty", return_value=False),
            mock.patch("getpass.getpass", return_value="k-new"),
            mock.patch.object(configure, "pick_model_interactive", return_value="m"),
            mock.patch.object(
                configure, "verify_api_key", return_value=("unknown", "")
            ),
            redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(configure.setup_backend("openai"))
        self.assertEqual(self.saved(), good)

    # --- one provider's key never reaches another ------------------------------------

    def sent(self) -> tuple[str, dict]:
        """Make a model request and return the address and headers it was sent with."""
        with mock.patch.object(
            backends,
            "_http_post",
            return_value={"choices": [{"message": {"content": "ok"}}]},
        ) as post:
            backends.complete("sys", "user", max_tokens=5)
        return post.call_args.args[0], post.call_args.args[2]

    def restart(self) -> None:
        """Start again from the saved file, as a new process would."""
        backends.BACKEND = backends.API_KEY = backends.API_BASE = backends.MODEL = ""
        with mock.patch.object(sys.stdin, "isatty", return_value=False):
            configure.resolve_configuration()

    def test_a_saved_key_is_not_sent_to_a_server_chosen_later(self):
        backends.save_config(
            {
                "backend": "openai",
                "model": "gpt-x",
                "api_key": "sk-openai",
                "theme": "light",
            }
        )
        backends.apply_backend("openai", "gpt-x", "sk-openai")
        os.environ["OPENAI_COMPATIBLE_BASE_URL"] = "http://127.0.0.1:9/v1"
        names = configure.available_backends()
        with (
            mock.patch.object(
                ui, "pick_from_list", return_value=names.index("openai-compatible")
            ),
            mock.patch.object(
                configure, "pick_model_interactive", return_value="served"
            ),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            redirect_stdout(io.StringIO()),
        ):
            configure.switch_backend_runtime()
        for moment in ("after the change", "after a restart"):
            with self.subTest(moment=moment):
                url, headers = self.sent()
                self.assertEqual(url, "http://127.0.0.1:9/v1/chat/completions")
                self.assertEqual(headers["Authorization"], "Bearer EMPTY")
                self.assertNotIn("sk-openai", repr(headers))
                self.assertNotIn("sk-openai", backends.CONFIG_FILE.read_text())
                self.assertEqual(
                    self.saved(),
                    {
                        "backend": "openai-compatible",
                        "model": "served",
                        "theme": "light",
                    },
                )
                self.restart()

    def test_a_saved_key_is_not_kept_for_a_provider_using_its_own_environment_key(self):
        backends.save_config(
            {
                "backend": "openai",
                "model": "gpt-x",
                "api_key": "sk-openai",
                "api_key_overrides_env": "1",
            }
        )
        backends.apply_backend("openai", "gpt-x", "sk-openai")
        os.environ["OPENROUTER_API_KEY"] = "sk-or-env"
        with (
            mock.patch("getpass.getpass", return_value=""),  # Enter: use that one
            mock.patch.object(configure, "pick_model_interactive", return_value="a/b"),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            redirect_stdout(io.StringIO()),
        ):
            self.assertTrue(configure.setup_backend("openrouter"))
        self.assertEqual(self.sent()[1]["Authorization"], "Bearer sk-or-env")
        self.assertNotIn("sk-openai", backends.CONFIG_FILE.read_text())
        self.assertNotIn("api_key", self.saved())
        del os.environ["OPENROUTER_API_KEY"]  # a later start without the variable
        self.restart()
        url, headers = self.sent()
        self.assertIn("openrouter.ai", url)
        self.assertNotIn("sk-openai", repr(headers))
        self.assertEqual(backends.API_KEY, "")

    def rechoose_openai(self, typed, accepted, answer="n"):
        """Choose OpenAI again in /backend; return the keys the check was sent with."""
        probed = []

        def probe(request, timeout=0):
            key = request.get_header("Authorization").removeprefix("Bearer ")
            probed.append(key)
            if accepted is None:
                raise TimeoutError("timed out")
            if key not in accepted:
                raise urllib.error.HTTPError(
                    request.full_url, 401, "no", {}, io.BytesIO()
                )
            return contextlib.nullcontext(io.BytesIO(b"{}"))

        names = configure.available_backends()
        with (
            mock.patch.object(ui, "pick_from_list", return_value=names.index("openai")),
            mock.patch("getpass.getpass", side_effect=[*typed, ""]),
            mock.patch.object(configure, "verify_api_key", VERIFY_API_KEY),
            mock.patch.object(configure, "open_url", probe),
            mock.patch.object(ui, "ask_line", return_value=answer),
            mock.patch.object(
                configure, "pick_model_interactive", return_value="gpt-y"
            ),
            redirect_stdout(io.StringIO()),
        ):
            configure.switch_backend_runtime()
        return probed

    def test_the_key_checked_is_the_key_used_now_and_after_a_restart(self):
        old = {
            "backend": "openai",
            "model": "gpt-x",
            "api_key": "sk-saved-A",
            "api_key_overrides_env": "1",
        }

        def start():
            """Begin from a saved key A that stands in for the environment's key B."""
            backends.save_config(old)
            os.environ["OPENAI_API_KEY"] = "sk-env-B"
            self.restart()
            self.assertEqual(backends.API_KEY, "sk-saved-A")

        def everywhere(key):
            """Check the session, the file and a fresh start all use one key."""
            self.assertEqual(self.sent()[1]["Authorization"], f"Bearer {key}")
            self.restart()
            self.assertEqual(self.sent()[1]["Authorization"], f"Bearer {key}")
            self.assertEqual(os.environ["OPENAI_API_KEY"], "sk-env-B")
            self.assertNotIn("sk-env-B", backends.CONFIG_FILE.read_text())

        start()  # Enter: use the environment key, which the provider accepts
        self.assertEqual(self.rechoose_openai([""], {"sk-env-B"}), ["sk-env-B"])
        self.assertEqual(self.saved(), {"backend": "openai", "model": "gpt-y"})
        everywhere("sk-env-B")

        start()  # the same, but the provider rejects it: the old key stays in force
        self.assertEqual(self.rechoose_openai([""], {"sk-saved-A"}), ["sk-env-B"])
        self.assertEqual(self.saved(), old)
        everywhere("sk-saved-A")

        start()  # the check cannot be made and is declined
        self.assertEqual(self.rechoose_openai([""], None), ["sk-env-B"])
        self.assertEqual(self.saved(), old)
        everywhere("sk-saved-A")

        start()  # the check cannot be made and a yes is given
        self.assertEqual(self.rechoose_openai([""], None, "yes"), ["sk-env-B"])
        everywhere("sk-env-B")

        start()  # a new key is typed: it is checked, used and saved over both
        self.assertEqual(self.rechoose_openai(["sk-new-C"], {"sk-new-C"}), ["sk-new-C"])
        self.assertEqual(self.saved(), {**old, "model": "gpt-y", "api_key": "sk-new-C"})
        everywhere("sk-new-C")

        start()  # the environment's own key, pasted, is not written to the file
        self.assertEqual(self.rechoose_openai(["sk-env-B"], {"sk-env-B"}), ["sk-env-B"])
        self.assertEqual(self.saved(), {"backend": "openai", "model": "gpt-y"})
        everywhere("sk-env-B")

        start()  # a typed key is rejected, then Enter gives up: nothing changes
        self.assertEqual(self.rechoose_openai(["sk-bad"], {"sk-saved-A"}), ["sk-bad"])
        self.assertEqual(self.saved(), old)
        everywhere("sk-saved-A")

    def test_the_environment_key_is_never_saved_from_any_prompt(self):
        old = {
            "backend": "openai",
            "model": "gpt-x",
            "api_key": "sk-saved-A",
            "api_key_overrides_env": "1",
        }
        cases = {
            "first prompt": ["sk-env-B"],
            "first retry": ["sk-bad-C", "sk-env-B"],
            "last retry": ["sk-bad-C", "sk-bad-D", "sk-env-B"],
        }
        for where, typed in cases.items():
            with self.subTest(where=where):
                backends.save_config(old)
                os.environ["OPENAI_API_KEY"] = "sk-env-B"
                self.restart()
                self.assertEqual(self.rechoose_openai(typed, {"sk-env-B"}), typed)
                self.assertEqual(self.sent()[1]["Authorization"], "Bearer sk-env-B")
                self.assertEqual(self.saved(), {"backend": "openai", "model": "gpt-y"})
                self.assertNotIn("sk-", backends.CONFIG_FILE.read_text())
                del os.environ["OPENAI_API_KEY"]  # a fresh start without it
                self.restart()
                self.assertEqual(backends.API_KEY, "")
                self.assertNotIn("sk-env-B", repr(self.sent()[1]))
        # And with no saved key to begin with, by whatever route a key is saved.
        backends.save_config({})
        os.environ["OPENAI_API_KEY"] = "sk-env-B"
        configure.persist_backend_choice(
            {"backend": "openai", "model": "m", "api_key": "sk-env-B"}
        )
        self.assertEqual(self.saved(), {"backend": "openai", "model": "m"})
        self.assertEqual(backends.API_KEY, "sk-env-B")

    # --- every combination of saved key, environment key, action and entry ------------

    ENV, SAVED, NEW, BAD, LATER = (
        "sk-env-B",
        "sk-saved-A",
        "sk-new-C",
        "sk-bad-R",
        "sk-later-X",
    )

    def expected(self, key, override, env, action, entry):
        """Say what should happen: the rules of docs/cli.md, written out plainly.

        Returns (keys typed, keys checked, key in the file, its override), or
        None for the last two when the file and session must stay untouched.
        """
        if action == "/model":
            return [], [], key, override  # not about the key: nothing changes
        if action in ("another provider", "first run"):
            key, override = "", False  # nothing saved counts for this provider
        new = (self.NEW, bool(env))  # a typed key is saved, over the environment's
        if entry == "Enter":
            if env:
                return [""], [env], "", False  # the environment's key, not saved
            if key:
                return [""], [key], key, override  # the saved key is kept
            return [""], [], None, None  # no key at all
        if entry == "typed":
            return [self.NEW], [self.NEW], *new
        if entry == "pasted env":
            return [env], [env], "", False
        if entry == "rejected, typed":
            return [self.BAD, self.NEW], [self.BAD, self.NEW], *new
        if entry == "rejected, pasted env":
            return [self.BAD, env], [self.BAD, env], "", False
        if entry == "rejected, given up":
            return [self.BAD, ""], [self.BAD], None, None
        return [self.NEW], [self.NEW], None, None  # declined: the check timed out

    def act(self, action, typed, declined):
        """Carry out one action against a fake provider; return the keys it checked."""
        probed = []

        def probe(request, timeout=0):
            key = request.get_header("Authorization").removeprefix("Bearer ")
            probed.append(key)
            if declined:
                raise TimeoutError("timed out")
            if key == self.BAD:
                raise urllib.error.HTTPError(
                    request.full_url, 401, "no", {}, io.BytesIO()
                )
            return contextlib.nullcontext(io.BytesIO(b"{}"))

        names = configure.available_backends()
        with (
            mock.patch("getpass.getpass", side_effect=[*typed, ""]),
            mock.patch.object(configure, "verify_api_key", VERIFY_API_KEY),
            mock.patch.object(configure, "open_url", probe),
            mock.patch.object(ui, "ask_line", return_value="n"),
            mock.patch.object(
                configure, "pick_model_interactive", return_value="gpt-y"
            ),
            mock.patch.object(configure, "try_reload_model"),
            redirect_stdout(io.StringIO()),
        ):
            if action == "/model":
                configure.switch_model_runtime("gpt-y")
            elif action == "first run":
                try:
                    with mock.patch.object(
                        ui, "pick_from_list", side_effect=[MENU.index("key"), 1, None]
                    ):
                        firstrun.run()
                except SystemExit:
                    pass
            else:  # /backend and /configure are one command
                with mock.patch.object(
                    ui, "pick_from_list", return_value=names.index("openai")
                ):
                    configure.switch_backend_runtime()
        return probed

    def test_every_combination_of_saved_key_environment_key_action_and_entry(self):
        saved_states = [
            ("", False),
            ("same", False),
            ("same", True),
            (self.SAVED, False),
            (self.SAVED, True),
        ]
        actions = ["/model", "/backend", "/configure", "another provider", "first run"]
        entries = [
            "Enter",
            "typed",
            "pasted env",
            "rejected, typed",
            "rejected, pasted env",
            "rejected, given up",
            "declined",
        ]
        rows = 0
        for (state, override), env, action, entry in itertools.product(
            saved_states, (None, "", self.ENV), actions, entries
        ):
            if state == "same" and not env:
                continue  # no environment key to be the same as
            key = env if state == "same" else state
            if override and not key:
                continue  # no key to override with
            if "env" in entry and not env:
                continue  # nothing to paste
            if action == "/model" and (entry != "Enter" or not key):
                continue  # /model asks nothing, and needs a working session
            if action == "first run" and key:
                continue  # a first run has no saved file
            rows += 1
            with self.subTest(
                key=key, override=override, env=env, action=action, entry=entry
            ):
                provider = "anthropic" if action == "another provider" else "openai"
                old = {"backend": provider, "model": "m-x"}
                if key:
                    old["api_key"] = key
                if override:
                    old["api_key_overrides_env"] = "1"
                os.environ.pop("OPENAI_API_KEY", None)
                if env is not None:
                    os.environ["OPENAI_API_KEY"] = env
                if action == "first run":
                    backends.CONFIG_FILE.unlink(missing_ok=True)
                    backends.BACKEND = backends.API_KEY = backends.MODEL = ""
                else:
                    backends.save_config(old)
                    self.restart()
                before = (backends.BACKEND, backends.API_KEY, self.saved())
                typed, checked, file_key, file_override = self.expected(
                    key, override, env, action, entry
                )
                self.assertEqual(self.act(action, typed, entry == "declined"), checked)
                if file_key is None:  # rejected, declined or no key: all as it was
                    self.assertEqual(
                        (backends.BACKEND, backends.API_KEY, self.saved()), before
                    )
                    continue
                now = self.saved()
                self.assertEqual(now["backend"], "openai")
                self.assertEqual(now.get("api_key", ""), file_key)
                self.assertEqual(bool(now.get("api_key_overrides_env")), file_override)
                if env and file_key != env:
                    self.assertNotIn(env, backends.CONFIG_FILE.read_text())
                # One rule reads the file: a saved key with the override, else the
                # environment's key, else the saved key.
                in_use = file_key if file_key and file_override else env or file_key
                self.assertEqual(backends.API_KEY, in_use)  # the running session
                if checked:
                    self.assertEqual(checked[-1], in_use)  # and it is the one checked
                self.restart()  # a fresh start, same environment
                self.assertEqual(backends.API_KEY, in_use)
                os.environ.pop("OPENAI_API_KEY", None)  # a start without the variable
                self.restart()
                self.assertEqual(backends.API_KEY, file_key)
                os.environ["OPENAI_API_KEY"] = self.LATER  # and with another one
                self.restart()
                self.assertEqual(
                    backends.API_KEY,
                    file_key if file_key and file_override else self.LATER,
                )
        self.assertEqual(rows, ROWS)

    # --- a session that the saved file does not describe ------------------------------

    def other_terminal(self, cfg, env=()):
        """Save a choice from a second session on the same file, then come back."""
        mine = {k: v for k, v in vars(backends).items() if k.isupper()}
        kept = dict(os.environ)
        os.environ.update(dict(env))
        try:
            with redirect_stdout(io.StringIO()):
                configure.persist_backend_choice(cfg)
        finally:
            os.environ.clear()
            os.environ.update(kept)
            vars(backends).update(mine)

    def model(self, name) -> str:
        """Run /model in the open session; return what it printed."""
        with (
            mock.patch.object(configure, "try_reload_model"),
            redirect_stdout(io.StringIO()) as out,
        ):
            configure.switch_model_runtime(name)
        return strip_ansi(out.getvalue())

    NOT_SAVED = "The saved default is not for this session's provider, key, server"

    def test_model_does_not_replace_a_default_this_session_did_not_start_from(self):
        openai = {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        backends.save_config(openai)
        os.environ["BACKEND"] = "ollama"  # this session only
        self.restart()
        self.assertEqual(backends.BACKEND, "ollama")
        before = backends.CONFIG_FILE.read_bytes()
        out = self.model("phi")
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        self.assertEqual((backends.BACKEND, backends.MODEL), ("ollama", "phi"))
        self.assertIn("phi (this session)", out)
        self.assertIn("BACKEND is set, so the saved default was left as it is.", out)
        del os.environ["BACKEND"]  # the next ordinary start
        self.restart()
        self.assertEqual(
            (backends.BACKEND, backends.MODEL, backends.API_KEY),
            ("openai", "gpt-x", "sk-saved-A"),
        )

    def test_model_does_not_overwrite_what_another_session_saved(self):
        start = {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        others = {
            "another provider": {
                "backend": "anthropic",
                "model": "claude-x",
                "api_key": "sk-ant-B",
            },
            "another key": {"backend": "openai", "model": "gpt-q", "api_key": "sk-B"},
        }
        for what, other in others.items():
            with self.subTest(what=what):
                backends.save_config(start)
                self.restart()  # the first terminal, left open
                self.other_terminal(other)
                self.assertEqual(self.saved(), other)
                before = backends.CONFIG_FILE.read_bytes()
                out = self.model("gpt-z")
                self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
                self.assertEqual(
                    (backends.BACKEND, backends.MODEL, backends.API_KEY),
                    ("openai", "gpt-z", "sk-saved-A"),
                )
                self.assertEqual(self.sent()[1]["Authorization"], "Bearer sk-saved-A")
                self.assertIn(self.NOT_SAVED, out)
                self.restart()  # a new start gets what the other session saved
                self.assertEqual(
                    (backends.BACKEND, backends.MODEL, backends.API_KEY),
                    (other["backend"], other["model"], other["api_key"]),
                )

    def test_model_saves_when_the_file_is_this_sessions_own(self):
        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        )
        self.restart()
        self.other_terminal({"backend": "openai", "model": "gpt-q"})  # model only
        out = self.model("gpt-z")
        self.assertNotIn(self.NOT_SAVED, out)
        self.assertEqual(
            self.saved(),
            {"backend": "openai", "model": "gpt-z", "api_key": "sk-saved-A"},
        )
        os.environ["OPENAI_API_KEY"] = "sk-env-B"  # a session on a key in its shell
        self.restart()
        self.assertEqual(backends.API_KEY, "sk-env-B")
        self.assertNotIn(self.NOT_SAVED, self.model("gpt-w"))
        self.assertEqual(self.saved()["model"], "gpt-w")
        self.assertEqual(self.saved()["api_key"], "sk-saved-A")
        backends.CONFIG_FILE.unlink()  # nothing saved: /model does not make a file
        self.assertIn(self.NOT_SAVED, self.model("gpt-v"))
        self.assertFalse(backends.CONFIG_FILE.exists())
        self.assertEqual(backends.MODEL, "gpt-v")

    def test_a_choice_is_saved_with_the_key_that_was_checked_not_a_newer_one(self):
        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        )
        self.restart()

        def meanwhile(backend):
            """While the model is being picked, another session saves."""
            self.other_terminal(
                {"backend": "openai", "model": "gpt-q", "api_key": "sk-B"}
            )
            cfg = backends.load_config()
            backends.save_config({**cfg, "theme": "light"})
            return "gpt-y"

        with (
            mock.patch("getpass.getpass", return_value=""),  # keep the saved key
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            mock.patch.object(configure, "pick_model_interactive", meanwhile),
            redirect_stdout(io.StringIO()),
        ):
            self.assertTrue(configure.setup_backend("openai"))
        self.assertEqual(
            self.saved(),
            {
                "backend": "openai",
                "model": "gpt-y",
                "api_key": "sk-saved-A",
                "theme": "light",
            },
        )
        self.assertEqual(backends.API_KEY, "sk-saved-A")

    def test_backend_in_the_environment_ignores_a_saved_key_override(self):
        backends.save_config(
            {
                "backend": "openai",
                "model": "gpt-x",
                "api_key": "sk-saved-A",
                "api_key_overrides_env": "1",
            }
        )
        os.environ.update(BACKEND="openai", OPENAI_API_KEY="sk-env-B")
        self.restart()
        self.assertEqual(backends.API_KEY, "sk-env-B")

    # --- choosing the environment's key says what it removes -------------------------

    def test_the_prompt_says_a_saved_key_will_be_removed(self):
        notice = "A different key is saved in"
        old = {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}

        def run(saved, typed, env="sk-env-B"):
            """Choose OpenAI again; return what was on screen at each key prompt."""
            backends.save_config(saved)
            os.environ.pop("OPENAI_API_KEY", None)
            if env:
                os.environ["OPENAI_API_KEY"] = env
            self.restart()
            seen, keys = [], iter([*typed, ""])
            with redirect_stdout(io.StringIO()) as out:

                def ask(prompt=""):
                    """Note what had been printed when the key was asked for."""
                    seen.append(strip_ansi(out.getvalue()))
                    out.seek(0)
                    out.truncate()
                    return next(keys)

                def check():
                    """Reject the bad key and accept any other."""
                    bad = backends.API_KEY == "sk-bad"
                    return ("invalid", "HTTP 401") if bad else ("ok", "")

                with (
                    mock.patch("getpass.getpass", ask),
                    mock.patch.object(configure, "verify_api_key", check),
                    mock.patch.object(
                        configure, "pick_model_interactive", return_value="gpt-y"
                    ),
                ):
                    self.assertTrue(configure.setup_backend("openai"))
            return seen

        first, retry = run(old, ["sk-bad", "sk-env-B"])  # Enter later, paste at retry
        self.assertIn(notice, first)  # before the first answer
        self.assertIn("removes it from that file", first)
        self.assertIn(notice, retry)  # and again before the retry
        self.assertNotIn("api_key", self.saved())
        # Nothing to say when nothing would be removed.
        for saved, env in (
            ({"backend": "openai", "model": "m"}, "sk-env-B"),  # no saved key
            ({**old, "api_key": "sk-env-B"}, "sk-env-B"),  # the same key
            (old, ""),  # no environment key
            ({**old, "backend": "anthropic"}, "sk-env-B"),  # another provider's
        ):
            with self.subTest(saved=saved, env=env):
                self.assertNotIn(notice, "".join(run(saved, ["sk-new-C"], env)))

    # --- /model changes the model and nothing else ------------------------------------

    def test_model_keeps_the_server_of_a_session_started_with_backend(self):
        backends.save_config(
            {
                "backend": "ollama",
                "model": "phi",
                "ollama_host": "http://10.1.2.3:11434",
            }
        )
        os.environ["BACKEND"] = "ollama"  # starts on this computer's Ollama
        self.restart()
        local = backends.API_BASE
        self.assertIn("localhost", local)
        before = backends.CONFIG_FILE.read_bytes()
        out = self.model("qwen")
        self.assertEqual((backends.API_BASE, backends.MODEL), (local, "qwen"))
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        self.assertIn("BACKEND is set, so the saved default was left as it is.", out)

    def test_model_keeps_the_workspace_when_another_session_saves_one(self):
        start = {
            "backend": "anthropic",
            "model": "claude-x",
            "api_key": "sk-ant-A",
            "anthropic_workspace_id": "wrk-A",
        }
        backends.save_config(start)
        self.restart()
        self.other_terminal({**start, "anthropic_workspace_id": "wrk-B"})
        before = backends.CONFIG_FILE.read_bytes()
        out = self.model("claude-z")
        self.assertEqual(
            (backends.ANTHROPIC_WORKSPACE_ID, backends.API_KEY, backends.MODEL),
            ("wrk-A", "sk-ant-A", "claude-z"),
        )
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        self.assertIn(self.NOT_SAVED, out)

    def test_model_changes_only_the_model_field_of_the_file(self):
        start = {
            "backend": "anthropic",
            "model": "claude-x",
            "api_key": "sk-ant-A",
            "anthropic_workspace_id": "wrk-A",
            "theme": "light",
        }
        backends.save_config(start)
        self.restart()
        base = backends.API_BASE
        self.assertNotIn(self.NOT_SAVED, self.model("claude-z"))
        self.assertEqual(self.saved(), {**start, "model": "claude-z"})
        self.assertEqual(
            (backends.ANTHROPIC_WORKSPACE_ID, backends.API_KEY, backends.API_BASE),
            ("wrk-A", "sk-ant-A", base),
        )

    # --- one way to write the settings, safe across processes -------------------------

    def children(self, *scripts, wait=20):
        """Run each script in a Python process of its own; return what each printed."""
        head = (
            "import sys, time, json, pathlib\n"
            f"sys.path.insert(0, {str(SRC)!r})\n"
            "from unittest import mock\n"
            "from wrencode import backends, configure\n"
            f"d = pathlib.Path({str(self.config)!r})\n"
            "backends.CONFIG_DIR, backends.CONFIG_FILE = d, d / 'config.json'\n"
            "def until(name, limit=10.0):\n"
            "    end = time.time() + limit\n"
            "    while time.time() < end and not (d / name).exists():\n"
            "        time.sleep(0.01)\n"
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.endswith("_API_KEY") and k not in ("BACKEND", "MODEL")
        }
        running = [
            subprocess.Popen(
                [sys.executable, "-c", head + textwrap.dedent(script)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for script in scripts
        ]
        printed = []
        for child in running:
            out, err = child.communicate(timeout=wait)
            self.assertEqual(child.returncode, 0, err)
            printed.append(out)
        return printed

    def test_another_process_cannot_save_between_the_model_check_and_its_write(self):
        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        )
        first, _ = self.children(
            """
            backends.apply_backend("openai", "gpt-x", "sk-saved-A")  # the open session
            real = configure._file_describes_session
            def slow(saved):
                answer = real(saved)
                (d / "checked").touch()  # the file has been judged...
                until("other-done", 1.5)  # ...and the other process gets its chance
                return answer
            with (
                mock.patch.object(configure, "_file_describes_session", slow),
                mock.patch.object(configure, "try_reload_model"),
            ):
                configure.switch_model_runtime("gpt-z")
            print(json.dumps([backends.API_KEY, backends.MODEL]))
            """,
            """
            until("checked")
            configure.persist_backend_choice(
                {"backend": "openai", "model": "gpt-q", "api_key": "sk-B"}
            )
            (d / "other-done").touch()
            """,
        )
        # The first session kept its own key, and the other's save, made while
        # the first was between check and write, is whole: it came after.
        self.assertEqual(json.loads(first.splitlines()[-1]), ["sk-saved-A", "gpt-z"])
        self.assertEqual(
            self.saved(), {"backend": "openai", "model": "gpt-q", "api_key": "sk-B"}
        )

    def test_two_overlapping_writers_leave_one_complete_file(self):
        short = {"backend": "ollama", "model": "phi"}
        long = {"backend": "openai", "model": "m" * 400, "api_key": "sk-long"}
        self.children(
            f"""
            real = json.dump
            def slow(value, handle, **how):
                (d / "first-open").touch()  # the file to write is open...
                until("second-done", 1.5)  # ...when the other writer comes
                real(value, handle, **how)
            with mock.patch("json.dump", slow):
                backends.save_config({short!r})
            """,
            f"""
            until("first-open")
            backends.save_config({long!r})
            (d / "second-done").touch()
            """,
        )
        self.assertIn(json.loads(backends.CONFIG_FILE.read_text()), (short, long))
        self.assertEqual(list(self.config.glob("*.tmp")), [])

    def test_a_failed_write_is_reported_and_leaves_the_old_file_whole(self):
        old = {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        backends.save_config(old)
        self.restart()
        before = backends.CONFIG_FILE.read_bytes()
        with (
            mock.patch("os.replace", side_effect=OSError("disk full")),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertFalse(backends.save_config({"backend": "ollama"}))
            with mock.patch.object(configure, "try_reload_model"):
                configure.switch_model_runtime("gpt-z")
            self.assertFalse(
                configure.persist_backend_choice({"backend": "ollama", "model": "phi"})
            )
        said = strip_ansi(out.getvalue())
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        self.assertEqual(list(self.config.glob("*.tmp")), [])
        self.assertEqual(said.count("disk full"), 3)
        self.assertIn("gpt-z (this session)", said)
        self.assertIn("The choice is in use for this session only.", said)
        self.assertEqual((backends.BACKEND, backends.MODEL), ("ollama", "phi"))

    def test_the_settings_file_is_private_and_written_under_the_lock(self):
        held = []
        real = backends._config_lock

        @contextlib.contextmanager
        def lock():
            """Note when the lock is held."""
            with real():
                held.append(True)
                try:
                    yield
                finally:
                    held.pop()

        def change(saved):
            """Decide inside the lock."""
            self.assertEqual(held, [True])
            return {**saved, "theme": "dark"}

        with mock.patch.object(backends, "_config_lock", lock):
            backends.update_config(change)
            self.assertIsNone(backends.update_config(lambda saved: None))  # declined
        self.assertEqual(self.saved(), {"theme": "dark"})
        if os.name == "posix":
            self.assertEqual(backends.CONFIG_FILE.stat().st_mode & 0o777, 0o600)

    # --- no part of a key is ever shown ------------------------------------------------

    def test_no_prompt_or_notice_shows_any_part_of_a_key(self):
        backends.save_config({"backend": "openai", "model": "gpt-x", "api_key": "Zq1x"})
        os.environ["OPENAI_API_KEY"] = "Wj7k"
        self.restart()
        prompts = []

        def ask(prompt=""):
            """Note each key prompt; reject one key, then paste the environment's."""
            prompts.append(prompt)
            return ["Xv3b", "Yp9d", "Wj7k"][len(prompts) - 1]

        def check():
            """Accept only the environment's key."""
            good = backends.API_KEY == "Wj7k"
            return ("ok", "") if good else ("invalid", "HTTP 401")

        with (
            mock.patch("getpass.getpass", ask),
            mock.patch.object(configure, "verify_api_key", check),
            mock.patch.object(configure, "pick_model_interactive", return_value="m"),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertTrue(configure.setup_backend("openai"))
        shown = strip_ansi(out.getvalue() + "".join(prompts))
        self.assertEqual(len(prompts), 3)
        self.assertIn("A different key is saved in", shown)
        for key in ("Zq1x", "Wj7k", "Xv3b", "Yp9d"):
            self.assertNotIn(key, shown)
            self.assertNotIn(key[-3:], shown)

    def test_model_on_a_connection_or_chatgpt_ignores_model_in_the_shell(self):
        saved = {"backend": "openai", "model": "gpt-x", "api_key": "sk-saved-A"}
        backends.save_config(saved)
        self.restart()
        before = backends.CONFIG_FILE.read_bytes()
        os.environ["MODEL"] = "shell-default"
        for where, active, backend in (
            ("a named connection", "work", "openai"),
            ("ChatGPT", None, "chatgpt"),
        ):
            with (
                self.subTest(where=where),
                mock.patch.object(manager, "ACTIVE", active),
                mock.patch.object(backends, "BACKEND", backend),
                mock.patch.object(backends, "MODEL", "connection-model"),
                mock.patch.object(
                    backends, "update_config", side_effect=AssertionError("lock")
                ),
            ):
                out = self.model("requested")
                self.assertEqual(backends.MODEL, "requested")  # the live model
                self.assertIn("✓ Model → requested (this session)", out)
                self.assertNotIn("shell-default", out)
                self.assertNotIn("MODEL env var", out)
            self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)

    def test_a_failed_save_is_not_called_saved(self):
        from wrencode import app

        (self.config / "auth").mkdir(parents=True, exist_ok=True)
        (self.config / "auth" / "default.json").write_text("{}")
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            out = self.menu("chatgpt")
            with redirect_stdout(io.StringIO()) as theme:
                app.handle_slash_command("/theme light", [], None)
        self.addCleanup(ui.apply_theme, "")
        self.assertEqual(backends.BACKEND, "chatgpt")  # in use all the same
        self.assertIn("The choice is in use for this session only.", out)
        self.assertNotIn("Saved to", out)
        with redirect_stdout(theme):
            app.handle_slash_command("/theme", [], None)  # asked again later
        said = strip_ansi(theme.getvalue())
        self.assertEqual(said.count("this session only; not saved"), 2)
        self.assertIn("Could not save the theme: disk full", said)
        self.assertIn("this session only; not saved", said)
        self.assertNotIn("saved by /theme", said)
        self.assertEqual(self.saved(), {})

    def test_a_file_or_link_already_at_a_temp_name_is_left_alone(self):
        backends.save_config({"backend": "ollama", "model": "phi"})
        target = self.config / "elsewhere.txt"
        target.write_text("not ours")
        # Whatever way the temp name is made, the first two tries are taken.
        taken = ["aaaa", "bbbb", f"{os.getpid()}.aaaa", f"{os.getpid()}.bbbb"]
        for n, middle in enumerate(taken):
            path = self.config / f"config.{middle}.tmp"
            if n % 2:
                path.symlink_to(target)
            else:
                path.write_text("someone else's")
        before = sorted((p.name, p.is_symlink()) for p in self.config.glob("*.tmp"))
        with (
            mock.patch.object(
                tempfile, "_get_candidate_names", lambda: iter(["aaaa", "bbbb", "cccc"])
            ),
            mock.patch("secrets.token_hex", side_effect=["aaaa", "bbbb", "cccc"]),
            contextlib.suppress(OSError),
        ):
            backends.update_config(lambda saved: {**saved, "theme": "dark"})
            backends.update_config(lambda saved: {**saved, "theme": "light"})
        after = sorted((p.name, p.is_symlink()) for p in self.config.glob("*.tmp"))
        self.assertEqual(after, before)  # every entry survives, and none is added
        self.assertEqual(
            (self.config / "config.aaaa.tmp").read_text(), "someone else's"
        )
        self.assertEqual(target.read_text(), "not ours")
        self.assertEqual(self.saved()["theme"], "light")  # and the write went through

    def test_the_temp_file_is_closed_and_removed_when_the_write_fails(self):
        backends.save_config({"backend": "ollama", "model": "phi"})
        before = backends.CONFIG_FILE.read_bytes()
        opened = []
        real = tempfile.mkstemp

        def made(**how):
            """Note the descriptor the temp file was opened on."""
            opened.append(real(**how))
            return opened[-1]

        for failing in ("os.fdopen", "json.dump", "os.replace"):
            with (
                self.subTest(failing=failing),
                mock.patch.object(tempfile, "mkstemp", made),
                mock.patch(failing, side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                backends.update_config(lambda saved: {**saved, "theme": "dark"})
            with self.assertRaises(OSError):
                os.fstat(opened[-1][0])  # the descriptor was closed
            self.assertEqual(list(self.config.glob("*.tmp")), [])
            self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)

    # --- a saved key says which provider it is for -------------------------------------

    def raw(self) -> dict:
        """Return the settings file exactly as saved, mark included."""
        return json.loads(backends.CONFIG_FILE.read_text())

    def test_a_key_is_saved_with_its_provider_and_never_read_as_anothers(self):
        configure.persist_backend_choice(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-openai"}
        )
        self.assertEqual(self.raw()["api_key_for"], "openai")
        # The file is changed by hand, or by anything else, to another provider.
        for backend in ("openrouter", "openai-compatible", "anthropic", "tinker"):
            with self.subTest(backend=backend):
                backends.save_config({**self.raw(), "backend": backend})
                self.restart()
                self.assertEqual(backends.BACKEND, backend)
                self.assertNotEqual(backends.API_KEY, "sk-openai")
                if backend != "anthropic":
                    self.assertNotIn("sk-openai", repr(self.sent()[1]))
                self.assertEqual(
                    configure._api_key_for_backend(backend), backends.API_KEY
                )
        # A key from an older version has no mark and is used as before.
        backends.save_config({"backend": "openai", "model": "m", "api_key": "sk-old"})
        self.restart()
        self.assertEqual(backends.API_KEY, "sk-old")
        configure.persist_backend_choice({"backend": "openai", "model": "m2"})
        self.assertNotIn("api_key_for", self.raw())  # not marked by a model change
        configure.persist_backend_choice(
            {"backend": "openai", "model": "m2", "api_key": "sk-old"}
        )
        self.assertEqual(self.raw()["api_key_for"], "openai")  # marked once chosen
        # The two Anthropic backends share one key and one mark.
        configure.persist_backend_choice(
            {"backend": "anthropic", "model": "claude-x", "api_key": "sk-ant"}
        )
        self.assertEqual(self.raw()["api_key_for"], "anthropic")
        configure.persist_backend_choice(
            {"backend": backends.AGENT_SDK_BACKEND, "model": "claude-x"}
        )
        self.restart()  # from the file, where only the mark says whose key it is
        self.assertEqual(backends.BACKEND, backends.AGENT_SDK_BACKEND)
        self.assertEqual(backends.API_KEY, "sk-ant")
        # Without a key there is no mark.
        configure.persist_backend_choice({"backend": "ollama", "model": "phi"})
        self.assertEqual(self.raw(), {"backend": "ollama", "model": "phi"})

    def test_a_marked_key_with_the_override_does_not_hide_the_environments_key(self):
        backends.save_config(
            {
                "backend": "openrouter",
                "model": "a/b",
                "api_key": "sk-openai",
                "api_key_for": "openai",
                "api_key_overrides_env": "1",
            }
        )
        os.environ["OPENROUTER_API_KEY"] = "sk-or-env"
        self.restart()
        self.assertEqual(backends.API_KEY, "sk-or-env")

    def test_setup_never_checks_or_keeps_a_key_marked_for_another_provider(self):
        file = {
            "backend": "openrouter",
            "model": "a/b",
            "api_key": "fake-openai",
            "api_key_for": "openai",
        }
        for mark in ("openai", "", None, False, 7):  # a broken mark vouches for nothing
            with self.subTest(mark=mark):
                backends.save_config({**file, "api_key_for": mark})
                before = backends.CONFIG_FILE.read_bytes()
                self.assertEqual(backends.saved_key(self.raw(), "openrouter"), "")
                checked = []

                def check(seen=checked):
                    """Note the key each check is made with; reject it."""
                    seen.append(backends.API_KEY)
                    return ("invalid", "no key")

                with (  # Enter at every key prompt
                    mock.patch("getpass.getpass", return_value=""),
                    mock.patch.object(ui, "ask_secret", return_value=""),
                    mock.patch.object(configure, "verify_api_key", check),
                    mock.patch.object(
                        configure, "pick_model_interactive", return_value="a/b"
                    ),
                    redirect_stdout(io.StringIO()),
                ):
                    configure.setup_backend("openrouter")
                self.assertNotIn("fake-openai", checked)
                self.assertNotEqual(backends.API_KEY, "fake-openai")
                self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        # Entering a key for this provider replaces the other one, mark and all.
        backends.save_config(file)
        with (
            mock.patch("getpass.getpass", return_value="sk-or-new"),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            mock.patch.object(configure, "pick_model_interactive", return_value="a/b"),
            redirect_stdout(io.StringIO()),
        ):
            self.assertTrue(configure.setup_backend("openrouter"))
        self.assertEqual(
            self.raw(), {**file, "api_key": "sk-or-new", "api_key_for": "openrouter"}
        )
        # And a merge never carries a foreign key along or marks it as its own.
        merged = configure._merged({"backend": "openrouter", "model": "c/d"}, file)
        self.assertEqual(merged, {"backend": "openrouter", "model": "c/d"})

    # --- a provider switch leaves the session alone until it is saved ------------------

    def test_an_interrupt_while_backend_waits_for_the_lock_keeps_the_old_provider(self):
        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-openai"}
        )
        self.restart()
        before = backends.CONFIG_FILE.read_bytes()
        session = {k: v for k, v in vars(backends).items() if k.isupper()}
        during = []

        def pick(backend):
            """Choose a model, noting which provider its list is asked of."""
            during.append((backends.BACKEND, backends.API_KEY))
            return "a/b"

        names = configure.available_backends()
        with (
            mock.patch.object(sys, "stdin", mock.Mock(isatty=lambda: True)),
            mock.patch.object(
                ui, "pick_from_list", return_value=names.index("openrouter")
            ),
            mock.patch("getpass.getpass", return_value="sk-or"),
            mock.patch.object(ui, "ask_secret", return_value="sk-or"),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            mock.patch.object(configure, "pick_model_interactive", pick),
            mock.patch.object(backends, "_config_lock", side_effect=KeyboardInterrupt),
            mock.patch.object(configure, "try_reload_model") as reload,
            redirect_stdout(io.StringIO()) as out,
            self.assertRaises(KeyboardInterrupt),
        ):
            configure.switch_backend_runtime()
        self.assertEqual(during, [("openrouter", "sk-or")])  # tried, with its own key
        reload.assert_not_called()
        self.assertNotIn("Backend →", out.getvalue())
        self.assertEqual(
            {k: v for k, v in vars(backends).items() if k.isupper()}, session
        )
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        # Gathering a choice never switches the session by itself, even when it succeeds.
        with (
            mock.patch("getpass.getpass", return_value="sk-or"),
            mock.patch.object(ui, "ask_secret", return_value="sk-or"),
            mock.patch.object(configure, "verify_api_key", return_value=("ok", "")),
            mock.patch.object(configure, "pick_model_interactive", pick),
            redirect_stdout(io.StringIO()),
        ):
            cfg = configure.gather_backend_choice("openrouter", self.raw())
        self.assertEqual(cfg["model"], "a/b")
        self.assertEqual(
            {k: v for k, v in vars(backends).items() if k.isupper()}, session
        )
        with redirect_stdout(io.StringIO()):  # saving it is what switches
            self.assertTrue(configure.persist_backend_choice(cfg, self.raw()))
        self.assertEqual((backends.BACKEND, backends.API_KEY), ("openrouter", "sk-or"))

    def test_ctrl_c_around_the_restore_after_the_model_picker_still_restores(self):
        from wrencode import app

        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-openai"}
        )
        self.restart()
        session = {k: v for k, v in vars(backends).items() if k.isupper()}
        hold = app._Transition.hold
        sent = []

        def just_before(guard):
            """Have Ctrl-C arrive after the prompts, before interrupts are held."""
            sent.append(backends.BACKEND)
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0)  # the interrupt is raised here
            hold(guard)

        def just_after(guard):
            """Have Ctrl-C arrive once interrupts are held, during the restore."""
            hold(guard)
            sent.append(backends.BACKEND)
            os.kill(os.getpid(), signal.SIGINT)

        for when in (just_before, just_after):
            for picked in ("a/b", None):  # a model chosen, and the picker cancelled
                with self.subTest(when=when.__name__, picked=picked):
                    sent.clear()
                    with (
                        mock.patch("getpass.getpass", return_value="sk-or"),
                        mock.patch.object(ui, "ask_secret", return_value="sk-or"),
                        mock.patch.object(
                            configure, "verify_api_key", return_value=("ok", "")
                        ),
                        mock.patch.object(
                            configure, "pick_model_interactive", return_value=picked
                        ),
                        mock.patch.object(app._Transition, "hold", when),
                        redirect_stdout(io.StringIO()),
                    ):
                        cfg = configure.gather_backend_choice("openrouter", self.raw())
                    self.assertEqual(sent, ["openrouter"])  # the tried one was live
                    self.assertIsNone(cfg)  # and Ctrl-C counts as a cancel
                    self.assertEqual(
                        {k: v for k, v in vars(backends).items() if k.isupper()},
                        session,
                    )
                    self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_the_profile_is_read_before_interrupts_are_held(self):
        from wrencode import app

        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-openai"}
        )
        self.restart()
        session = {k: v for k, v in vars(backends).items() if k.isupper()}
        before = backends.CONFIG_FILE.read_bytes()
        profile = self.config / "profile.json"
        profile.write_text("{}")
        os.environ["WRENCODE_PROFILE"] = str(profile)
        load, guards, held, interrupt = backends.load_profile, [], [], [False]

        def guard():
            """Hand out the real guard, keeping hold of it to look at."""
            guards.append(app._Transition())
            return guards[-1]

        def read(path):
            """Read the profile, noting whether Ctrl-C could get through."""
            held.append(guards[-1].holding)
            if interrupt[0]:
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(5)  # a file that blocks: Ctrl-C has to end the wait
                raise AssertionError("the read could not be interrupted")
            return load(path)

        choice = {"backend": "openrouter", "model": "a/b", "api_key": "sk-or"}
        with (
            mock.patch.object(configure, "_interrupt_guard", guard),
            mock.patch.object(backends, "load_profile", read),
            redirect_stdout(io.StringIO()),
        ):
            interrupt[0] = True
            with self.assertRaises(KeyboardInterrupt):
                configure.persist_backend_choice(choice, self.raw())
            self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
            self.assertEqual(
                {k: v for k, v in vars(backends).items() if k.isupper()}, session
            )
            interrupt[0] = False
            held.clear()
            self.assertTrue(configure.persist_backend_choice(choice, self.raw()))
        self.assertEqual(held, [False])  # read once, and not while held
        self.assertEqual((backends.BACKEND, backends.MODEL), ("openrouter", "a/b"))

    def test_ctrl_c_right_after_the_file_is_replaced_leaves_session_and_file_agreeing(
        self,
    ):
        backends.save_config(
            {"backend": "openai", "model": "gpt-x", "api_key": "sk-openai"}
        )
        self.restart()
        replace = os.replace

        def replaced(*names):
            """Replace the file, then have Ctrl-C arrive at once."""
            replace(*names)
            os.kill(os.getpid(), signal.SIGINT)

        choice = {"backend": "openrouter", "model": "a/b", "api_key": "sk-or"}
        with (
            mock.patch.object(os, "replace", replaced),
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),  # raised, once both have changed
        ):
            configure.persist_backend_choice(choice, self.raw())
        self.assertEqual(self.saved(), choice)
        self.assertEqual(
            (backends.BACKEND, backends.MODEL, backends.API_KEY),
            ("openrouter", "a/b", "sk-or"),
        )
        # Waiting for the lock is still interruptible, and changes nothing.
        before = backends.CONFIG_FILE.read_bytes()

        def waiting():
            """Stand in for a lock another session holds; Ctrl-C arrives meanwhile."""
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
            raise AssertionError("the wait was not interrupted")

        with (
            mock.patch.object(backends, "_config_lock", waiting),
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            configure.persist_backend_choice(
                {"backend": "openai", "model": "gpt-x", "api_key": "sk-openai"},
                self.raw(),
            )
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
        self.assertEqual((backends.BACKEND, backends.API_KEY), ("openrouter", "sk-or"))

    # --- a settings file that cannot be read is not written over ----------------------

    def test_a_settings_link_to_a_missing_file_is_not_replaced(self):
        from wrencode import app

        backends.CONFIG_FILE.unlink(missing_ok=True)
        backends.CONFIG_FILE.symlink_to(self.config / "elsewhere" / "config.json")
        backends.apply_backend("ollama", "phi")
        with redirect_stdout(io.StringIO()) as out:
            app.handle_slash_command("/theme light", [], None)
            self.assertFalse(
                configure.persist_backend_choice({"backend": "ollama", "model": "q"})
            )
        self.addCleanup(ui.apply_theme, "")
        said = strip_ansi(out.getvalue())
        self.assertTrue(backends.CONFIG_FILE.is_symlink())
        self.assertFalse(backends.CONFIG_FILE.exists())  # still pointing nowhere
        self.assertEqual(said.count("link to a file that is not there"), 2)
        self.assertNotIn("Saved", said)
        # Once the target is there, the link is an ordinary settings file again.
        (self.config / "elsewhere").mkdir()
        (self.config / "elsewhere" / "config.json").write_text('{"theme": "dark"}')
        self.assertEqual(
            backends.update_config(lambda saved: {**saved, "a": "b"}),
            {"theme": "dark", "a": "b"},
        )

    def test_an_empty_file_or_one_with_a_byte_order_mark_is_still_settings(self):
        for nothing in ("", " \n\t"):
            backends.CONFIG_FILE.write_text(nothing)
            with redirect_stdout(io.StringIO()):
                self.assertTrue(
                    configure.persist_backend_choice(
                        {"backend": "ollama", "model": "q"}
                    )
                )
            self.assertEqual(self.raw(), {"backend": "ollama", "model": "q"})
        backends.CONFIG_FILE.write_bytes(
            b'\xef\xbb\xbf{"backend": "ollama", "model": "x"}'
        )
        self.assertEqual(backends.load_config(), {"backend": "ollama", "model": "x"})
        backends.update_config(lambda saved: {**saved, "theme": "dark"})
        self.assertEqual(self.raw()["model"], "x")
        backends.CONFIG_FILE.write_bytes(b'{"backend": "\xff"}')  # not UTF-8
        self.assertEqual(backends.load_config(), {})  # starts as if unset, no crash
        with self.assertRaises(OSError):
            backends.update_config(lambda saved: saved)
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), b'{"backend": "\xff"}')

    def test_an_unreadable_settings_file_is_left_as_it_is(self):
        from wrencode import app

        for damaged in ('{"backend": "openai", "api_key": "sk-kept"', "[1, 2]"):
            with self.subTest(damaged=damaged):
                backends.CONFIG_FILE.write_text(damaged)
                before = backends.CONFIG_FILE.read_bytes()
                backends.apply_backend("ollama", "phi")
                with redirect_stdout(io.StringIO()) as out:
                    app.handle_slash_command("/theme light", [], None)
                    self.assertFalse(
                        configure.persist_backend_choice(
                            {"backend": "ollama", "model": "qwen"}
                        )
                    )
                    with mock.patch.object(configure, "try_reload_model"):
                        configure.switch_model_runtime("phi3")
                self.addCleanup(ui.apply_theme, "")
                said = strip_ansi(out.getvalue())
                self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)
                self.assertEqual(list(self.config.glob("*.tmp")), [])
                self.assertGreaterEqual(said.count("it was left as it is"), 2)
                self.assertIn("Fix or remove it", said)
                self.assertIn("this session only", said)
                self.assertEqual((backends.BACKEND, backends.MODEL), ("ollama", "phi3"))
        with self.assertRaises(OSError):
            backends.update_config(lambda saved: {**saved, "theme": "dark"})
        self.assertTrue(backends.save_config({"backend": "ollama"}))  # a whole new file
        self.assertEqual(self.saved(), {"backend": "ollama"})
        backends.CONFIG_FILE.unlink()  # none at all is simply empty
        self.assertEqual(
            backends.update_config(lambda saved: {**saved, "a": "b"}), {"a": "b"}
        )

    # --- /model interrupted while it waits for the settings lock -----------------------

    def test_an_interrupt_while_model_waits_for_the_lock_changes_nothing(self):
        backends.save_config({"backend": "ollama", "model": "phi"})
        self.restart()
        before = backends.CONFIG_FILE.read_bytes()
        with (
            mock.patch.object(backends, "_config_lock", side_effect=KeyboardInterrupt),
            mock.patch.object(configure, "try_reload_model") as reload,
            redirect_stdout(io.StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            configure.switch_model_runtime("qwen")
        reload.assert_not_called()  # no new weights, so no new model name either
        self.assertEqual(backends.MODEL, "phi")
        self.assertEqual(backends.CONFIG_FILE.read_bytes(), before)

    # --- the Anthropic workspace --------------------------------------------------------

    def test_the_model_list_asks_with_the_sessions_workspace(self):
        backends.save_config(
            {
                "backend": "anthropic",
                "model": "claude-x",
                "api_key": "sk-default",
                "anthropic_workspace_id": "wrk-default",
            }
        )
        seen = []

        def catalog(request, timeout=0):
            """Answer the model list, noting the key and workspace it was asked with."""
            sent = {k.lower(): v for k, v in request.header_items()}
            seen.append((sent.get("x-api-key"), sent.get("anthropic-workspace-id")))
            return contextlib.nullcontext(io.BytesIO(b'{"data": [{"id": "claude-x"}]}'))

        self.addCleanup(configure._LIVE.clear)
        # A named connection: its own key, and no workspace of the default account.
        with (
            mock.patch.object(manager, "ACTIVE", "work"),
            mock.patch.object(backends, "BACKEND", "anthropic"),
            mock.patch.object(backends, "API_KEY", "sk-connection"),
            mock.patch.object(backends, "ANTHROPIC_WORKSPACE_ID", ""),
            mock.patch.object(
                backends, "ANTHROPIC_MODELS_CACHE", self.config / "none-1.json"
            ),
            mock.patch.object(configure, "open_url", catalog),
        ):
            configure.fetch_anthropic_models()
        self.assertEqual(seen, [("sk-connection", None)])
        self.restart()  # the default account itself still uses its saved workspace
        with (
            mock.patch.object(
                backends, "ANTHROPIC_MODELS_CACHE", self.config / "none-2.json"
            ),
            mock.patch.object(configure, "open_url", catalog),
        ):
            configure.fetch_anthropic_models()
        self.assertEqual(seen[-1], ("sk-default", "wrk-default"))

    def test_a_workspace_from_the_environment_is_not_asked_for_again(self):
        old = {"backend": "ollama", "model": "phi"}
        backends.save_config(old)
        os.environ["ANTHROPIC_WORKSPACE_ID"] = "wrk-stale"
        checks = []

        def check():
            """Reject the workspace, noting what each check was sent with."""
            checks.append(backends.ANTHROPIC_WORKSPACE_ID)
            return ("invalid", "HTTP 400: workspace not found")

        with (
            mock.patch("getpass.getpass", return_value="sk-ant"),
            mock.patch("builtins.input", side_effect=AssertionError("asked")),
            mock.patch.object(ui, "ask_text", side_effect=AssertionError("asked")),
            mock.patch.object(configure, "verify_api_key", check),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertFalse(configure.setup_backend("anthropic"))
        self.assertEqual(checks, ["wrk-stale"])  # one check, not three with the same id
        self.assertIn("comes from ANTHROPIC_WORKSPACE_ID", strip_ansi(out.getvalue()))
        self.assertEqual(self.saved(), old)

    # --- Escape at the plain text steps -------------------------------------------------

    def test_escape_at_a_shown_prompt_goes_back_and_typing_is_echoed(self):
        answer, screen = self.secret(
            "a", "b", "backspace", "c", "enter", ask=lambda: ui.ask_text("id: ")
        )
        self.assertEqual(answer, "ac")
        self.assertIn("id: ab\b \bc", screen)  # shown as typed, and erased
        answer, screen = self.secret("x", "esc", ask=lambda: ui.ask_text("id: "))
        self.assertIsNone(answer)
        answer, _ = self.secret(
            "x", "ctrl_u", "paste:y\x1bz", "enter", ask=lambda: ui.ask_text("")
        )
        self.assertEqual(answer, "yz")  # control characters in a paste are dropped
        answer, _ = self.secret("esc", ask=lambda: ASK_LINE("q ", cancel=True))
        self.assertIsNone(answer)
        answer, _ = self.secret("n", "enter", ask=lambda: ASK_LINE("q ", cancel=True))
        self.assertEqual(answer, "n")
        with mock.patch("builtins.input", return_value=" typed "):  # no terminal
            self.assertEqual(ui.ask_text("id: "), "typed")
            self.assertEqual(ASK_LINE("q ", cancel=True), " typed ")
        with self.assertRaises(KeyboardInterrupt):
            self.secret("ctrl_c", ask=lambda: ui.ask_text("id: "))

    def test_other_keys_at_a_shown_prompt_edit_or_do_nothing(self):
        def ask():
            """Ask at a prompt that shows what is typed."""
            return ui.ask_text("id: ")

        # A key with no meaning here is ignored: it is not Escape.
        answer, _ = self.secret("a", "other", "up", "b", "enter", ask=ask)
        self.assertEqual(answer, "ab")
        answer, screen = self.secret(*"ab cd", "ctrl_w", "e", "enter", ask=ask)
        self.assertEqual(answer, "ab e")  # Ctrl+W takes the last word
        self.assertIn("ab cd" + "\b \b" * 2 + "e", screen)
        answer, screen = self.secret("日", "本", "backspace", "x", "enter", ask=ask)
        self.assertEqual(answer, "日x")
        self.assertIn("日本" + "\b \b" * 2 + "x", screen)  # two columns erased
        answer, screen = self.secret("e", "\u0301", "backspace", "enter", ask=ask)
        self.assertEqual(answer, "e")
        self.assertNotIn("\b", screen)  # a mark takes no column of its own
        # Ctrl+C at a question ends the line once and answers nothing.
        answer, screen = self.secret(
            "y", "ctrl_c", ask=lambda: ASK_LINE("q ", cancel=True)
        )
        self.assertEqual(answer, "")
        # What a terminal really sends for Page Up, F5, Alt+b and a focus report.
        for sent in (b"\x1b[5~", b"\x1b[15~", b"\x1bb", b"\x1b[I", b"\x1bOP"):
            with self.subTest(sent=sent):
                read, write = os.pipe()
                self.addCleanup(os.close, read)
                os.write(write, sent)
                os.close(write)
                self.assertEqual(ui._read_tty_key(read, unknown="other"), "other")
        read, write = os.pipe()
        self.addCleanup(os.close, read)
        os.write(write, b"\x1b")
        os.close(write)
        self.assertEqual(
            ui._read_tty_key(read, unknown="other"), "esc"
        )  # Escape itself

    def test_the_hidden_prompt_shows_nothing_of_what_is_typed(self):
        answer, screen = self.secret(*"sk-Zq9", "backspace", "7", "paste:XyW", "enter")
        self.assertEqual(answer, "sk-Zq7XyW")
        self.assertEqual(screen, "key: \n")  # the prompt and the line end, nothing else

    def test_what_was_typed_before_a_prompt_appears_is_kept(self):
        self.secret("y", "enter", ask=lambda: ui.ask_text("id: "))
        self.cbreak.assert_called_once_with(mock.ANY, termios.TCSADRAIN)

    def test_escape_at_the_custom_model_id_returns_to_the_list(self):
        backends.apply_backend("openai", "", "sk-x")
        live = ["gpt-5", "gpt-5-mini"]
        custom = len(live)
        with mock.patch.object(
            ui, "ask_text", side_effect=[None, "my-model", ""]
        ) as ask:
            model, _ = self.pick_model("openai", live, custom, custom)
            self.assertEqual(model, "my-model")  # Escape, the list again, then an id
            self.assertEqual(len(self.shown), 2)
            model, _ = self.pick_model("openai", live, custom)
            self.assertEqual(model, "gpt-5")  # Enter on an empty line takes the default
        self.assertEqual(ask.call_count, 3)

    def test_escape_at_the_other_text_steps_goes_back(self):
        backends.apply_backend("openrouter", "", "sk-x")
        many = [*OPENROUTER, *(f"x/model-{n}" for n in range(12))]
        self.pick_model("openrouter", many, ESC)
        show_all = next(
            n for n, o in enumerate(self.shown[0]) if o.startswith("Show all")
        )
        model, _ = self.pick_model("openrouter", many, show_all, ESC, typed=[None])
        self.assertIsNone(model)  # Escape at "part of a name": the short list again
        self.assertEqual(len(self.shown), 2)
        with mock.patch.object(ui, "ask_line", return_value=None) as ask:
            self.assertEqual(firstrun._ask_host(), "")  # the Ollama address
        ask.assert_called_once_with(mock.ANY, cancel=True)  # Escape is offered
        old = {"backend": "ollama", "model": "phi"}
        backends.save_config(old)
        with (  # the workspace id: Escape leaves the step, and nothing is saved
            mock.patch("getpass.getpass", return_value="sk-ant"),
            mock.patch.object(ui, "ask_text", return_value=None),
            redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(configure.setup_backend("anthropic"))
        self.assertEqual(self.saved(), old)
        backends.save_config(old)
        with (  # "Save it without checking?": Escape is a no
            mock.patch("getpass.getpass", return_value="sk-x"),
            mock.patch.object(ui, "ask_line", return_value=None),
            mock.patch.object(
                configure, "verify_api_key", return_value=("unknown", "timed out")
            ),
            redirect_stdout(io.StringIO()),
        ):
            self.assertFalse(configure.setup_backend("openai"))
        self.assertEqual(self.saved(), old)

    def test_the_same_provider_keeps_its_key_and_workspace(self):
        backends.save_config(
            {
                "backend": "anthropic",
                "model": "claude-x",
                "api_key": "sk-ant",
                "anthropic_workspace_id": "wrk",
            }
        )
        configure.persist_backend_choice({"backend": "anthropic", "model": "claude-y"})
        self.assertEqual(self.saved()["api_key"], "sk-ant")
        self.assertEqual(self.saved()["anthropic_workspace_id"], "wrk")
        configure.persist_backend_choice(
            {"backend": backends.AGENT_SDK_BACKEND, "model": "claude-y"}
        )
        self.assertEqual(self.saved()["api_key"], "sk-ant")  # one account, one key
        configure.persist_backend_choice({"backend": "ollama", "model": "phi"})
        self.assertEqual(self.saved(), {"backend": "ollama", "model": "phi"})

    # --- damaged or stale tool metadata ----------------------------------------------

    def test_damaged_or_stale_tool_metadata_is_ignored(self):
        cache = self.config / "models.json"
        side = configure._tools_cache(cache)
        self.addCleanup(configure._NO_TOOLS.clear)
        self.addCleanup(configure._LIVE.clear)
        cache.write_text(json.dumps(["a/one", "a/two"]))
        for damaged in ("null", "true", "[1, 2]", '{"a": 1}', "not json", '["a/one"]'):
            with self.subTest(damaged=damaged):
                side.write_text(damaged)
                configure._NO_TOOLS["openrouter"] = {"left/over"}
                ids = configure._fetch_hosted_models(
                    "openrouter", "https://x", cache, "X"
                )
                self.assertEqual(ids, ["a/one", "a/two"])
                expected = {"a/one"} if damaged == '["a/one"]' else set()
                self.assertEqual(configure._NO_TOOLS["openrouter"], expected)
        os.utime(side, (0, 0))  # valid, but from 1970
        configure._fetch_hosted_models("openrouter", "https://x", cache, "X")
        self.assertEqual(configure._NO_TOOLS["openrouter"], set())
        side.unlink()
        configure._NO_TOOLS["openrouter"] = {"left/over"}
        configure._fetch_hosted_models("openrouter", "https://x", cache, "X")
        self.assertEqual(configure._NO_TOOLS["openrouter"], set())

    # --- a scripted prompt never opens setup ------------------------------------------

    def test_a_headless_prompt_in_a_terminal_does_not_open_setup(self):
        from wrencode import app

        with (
            mock.patch.object(firstrun, "run", side_effect=AssertionError("setup")),
            mock.patch.object(
                configure, "discover_ollama_models", side_effect=AssertionError("probe")
            ),
            mock.patch.object(app, "_setup_permissions"),
            redirect_stdout(io.StringIO()),
            mock.patch("sys.stderr", io.StringIO()) as err,
        ):
            code = app.run_headless("hello", extensions=False)
        self.assertNotEqual(code, 0)
        self.assertIn("No backend configured.", err.getvalue())
        self.assertEqual(self.saved(), {})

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

    # --- which model is offered -------------------------------------------------------

    def test_suggestions_are_the_newest_plain_model_of_each_family(self):
        self.assertEqual(
            configure.suggested_models("openrouter", OPENROUTER),
            [
                "anthropic/claude-haiku-5.5",
                "anthropic/claude-sonnet-5.6",
                "openai/gpt-5.5-mini",
                "openai/gpt-5.5",
                "google/gemini-3-flash",
                "google/gemini-3-pro",
                "deepseek/deepseek-chat-v3",
                "qwen/qwen3-coder",
                "meta-llama/llama-3.3-70b-instruct",
            ],
        )
        # Nothing is invented: every suggestion is in the list it was given.
        self.assertEqual(configure.suggested_models("openrouter", ["a/b"]), [])
        self.assertEqual(configure.suggested_models("ollama", OPENROUTER), [])
        self.assertEqual(
            configure.suggested_models("openai", ["gpt-4o-mini", "gpt-5-mini", "o3"]),
            ["gpt-5-mini"],
        )
        only_variants = ["anthropic/claude-haiku-9:free"]
        self.assertEqual(
            configure.suggested_models("openrouter", only_variants), only_variants
        )

    def test_guard_and_tool_less_models_are_not_suggested(self):
        live = [
            "meta-llama/llama-3.3-70b-instruct",
            "meta-llama/llama-guard-4-12b",  # a safety classifier, and the newest
            "openai/gpt-5.5",
            "openai/gpt-9",  # the provider says it cannot call tools
            "openai/omni-moderation-latest",
            "qwen/qwen3-coder",
            "qwen/qwen9-embedding",
        ]
        self.addCleanup(configure._NO_TOOLS.clear)
        configure._NO_TOOLS["openrouter"] = {"openai/gpt-9"}
        self.assertEqual(
            configure.suggested_models("openrouter", live),
            ["openai/gpt-5.5", "qwen/qwen3-coder", "meta-llama/llama-3.3-70b-instruct"],
        )
        configure._NO_TOOLS.clear()  # not told: only the names can say
        self.assertIn("openai/gpt-9", configure.suggested_models("openrouter", live))
        # A family with nothing but a guard model suggests nothing, not the guard.
        self.assertEqual(
            configure.suggested_models("openrouter", ["meta-llama/llama-guard-4-12b"]),
            [],
        )
        # They all stay under "Show all".
        backends.apply_backend("openrouter", "", "sk-x")
        many = [*live, *(f"x/model-{n}" for n in range(10))]
        self.pick_model(
            "openrouter", many, len(self.short_of(many)) - 2, ESC, ESC, typed=[""]
        )
        self.assertIn("meta-llama/llama-guard-4-12b", self.shown[1])
        self.assertNotIn("meta-llama/llama-guard-4-12b", self.shown[0])

    def short_of(self, live):
        """Return the short list the picker shows for a provider's list."""
        backends.apply_backend("openrouter", "", "sk-x")
        self.pick_model("openrouter", live, ESC)
        return self.shown[0]

    def test_tool_support_is_read_from_the_catalog_and_kept_with_the_cache(self):
        reply = {
            "data": [
                {"id": "a/tools", "supported_parameters": ["tools", "temperature"]},
                {"id": "a/plain", "supported_parameters": ["temperature"]},
                {"id": "a/unsaid"},
            ]
        }
        cache = self.config / "models.json"
        self.addCleanup(configure._NO_TOOLS.clear)
        self.addCleanup(configure._LIVE.clear)
        backends.apply_backend("openrouter", "", "sk-x")
        with mock.patch.object(configure, "open_url") as opened:
            opened.return_value.__enter__.return_value = io.BytesIO(
                json.dumps(reply).encode()
            )
            ids = configure._fetch_hosted_models("openrouter", "https://x", cache, "X")
        self.assertEqual(ids, ["a/plain", "a/tools", "a/unsaid"])
        self.assertEqual(configure._NO_TOOLS["openrouter"], {"a/plain"})
        configure._NO_TOOLS.clear()  # the next run, within the cache's day
        with mock.patch.object(configure, "open_url", side_effect=AssertionError):
            configure._fetch_hosted_models("openrouter", "https://x", cache, "X")
        self.assertEqual(configure._NO_TOOLS["openrouter"], {"a/plain"})
        self.assertIsNone(configure._without_tools([{"id": "a"}]))  # not told

    def test_openrouter_fallbacks_hold_no_name_reported_missing(self):
        self.assertNotIn(
            "google/gemini-2.5-flash", backends.BACKEND_MODELS["openrouter"]
        )

    def pick_model(self, backend, live, *choices, typed=()):
        """Run the model picker over a provider's list; return (model, output)."""
        answers, typed = list(choices), iter(typed)
        self.shown.clear()
        self.initial = []

        def pick(title, options, **kwargs):
            self.shown.append(list(options))
            self.initial.append(options[kwargs.get("initial_index", 0)])
            return answers.pop(0)

        def fetch(*args):
            if live is not None:
                configure._LIVE.add(backend)
            return list(backends.BACKEND_MODELS[backend] if live is None else live)

        with (
            mock.patch.object(configure, "_fetch_hosted_models", fetch),
            mock.patch.object(configure, "fetch_openai_models", fetch),
            mock.patch.object(ui, "pick_from_list", pick),
            mock.patch.object(
                ui, "ask_line", side_effect=lambda *a, **how: next(typed)
            ),
            redirect_stdout(io.StringIO()) as out,
        ):
            model = configure.pick_model_interactive(backend)
        self.assertEqual(answers, [])
        return model, strip_ansi(out.getvalue())

    def test_a_retired_default_is_never_offered_or_preselected(self):
        default = backends.BACKEND_SPECS["openrouter"]["model"]
        live = [m for m in OPENROUTER if m != default]
        backends.apply_backend("openrouter", "", "sk-x")
        self.assertEqual(backends.MODEL, default)  # what setup starts from
        model, out = self.pick_model("openrouter", live, 0)
        self.assertEqual(model, "anthropic/claude-haiku-5.5")
        for options in self.shown:
            self.assertNotIn(default, options)
        self.assertIn(self.initial[0], live)
        self.assertIn(f"openrouter no longer lists {default}", out)
        self.assertIn("Please report this", out)

    def test_every_preselected_model_is_one_the_provider_lists(self):
        cases = {
            "openrouter": OPENROUTER,
            "openai": ["gpt-5-mini", "gpt-5", "o3"],  # the built-in default is gone
            "nanogpt": ["z/only-model"],
        }
        for backend, live in cases.items():
            with self.subTest(backend=backend):
                backends.apply_backend(backend, "", "sk-x")
                model, _ = self.pick_model(backend, live, 0)
                self.assertIn(self.initial[0], live)
                self.assertIn(model, live)

    def test_a_long_list_starts_short_and_the_rest_is_one_step_on(self):
        backends.apply_backend("openrouter", "", "sk-x")
        model, _ = self.pick_model("openrouter", OPENROUTER, 0)
        short = self.shown[0]
        self.assertEqual(len(short), 9 + 2)
        self.assertEqual(
            short[-2:], ["Show all 20 models", configure.CUSTOM_MODEL_OPTION]
        )
        self.assertNotIn("zzz/cheapest-alias", short)
        # Show all, narrowed by part of a name, then one of the matches.
        model, _ = self.pick_model(
            "openrouter",
            OPENROUTER,
            short.index("Show all 20 models"),
            1,
            typed=["gemini"],
        )
        self.assertEqual(
            self.shown[1],
            [m for m in OPENROUTER if "gemini" in m],
        )
        self.assertEqual(model, "google/gemini-3-flash")
        # A part that matches nothing asks again; Enter shows everything; Escape
        # there comes back to the short list.
        model, out = self.pick_model(
            "openrouter",
            OPENROUTER,
            len(short) - 2,
            ESC,
            ESC,
            typed=["nothing-like-this", ""],
        )
        self.assertIsNone(model)
        self.assertIn("No model name contains nothing-like-this", out)
        self.assertEqual(self.shown[1], OPENROUTER)
        self.assertEqual(self.shown[2], short)

    def test_a_short_list_and_an_offline_list_are_shown_whole(self):
        backends.apply_backend("openrouter", "", "sk-x")
        model, out = self.pick_model("openrouter", None, 0)  # provider not reached
        fallback = backends.BACKEND_MODELS["openrouter"]
        self.assertEqual(self.shown[0], [*fallback, configure.CUSTOM_MODEL_OPTION])
        self.assertEqual(model, backends.BACKEND_SPECS["openrouter"]["model"])
        self.assertNotIn("no longer lists", out)

    def test_a_model_the_user_chose_stays_offered_and_selected(self):
        backends.apply_backend("openrouter", "my/own-model", "sk-x")
        self.pick_model("openrouter", OPENROUTER[:5], 0)
        self.assertEqual(self.initial[0], "my/own-model")
        backends.apply_backend("openrouter", "qwen/qwen3-coder", "sk-x")
        self.pick_model("openrouter", OPENROUTER, 0)
        self.assertEqual(self.initial[0], "qwen/qwen3-coder")
        self.assertEqual(self.shown[0][0], "qwen/qwen3-coder")

    def test_built_in_defaults_are_in_their_own_fallback_lists(self):
        for backend, models in backends.BACKEND_MODELS.items():
            with self.subTest(backend=backend):
                self.assertEqual(backends.BACKEND_SPECS[backend]["model"], models[0])
        self.assertNotIn("claude-3-haiku", repr(backends.BACKEND_MODELS))

    # --- which local model is preselected ---------------------------------------------

    def test_ollama_preselects_the_most_capable_model_that_fits(self):
        gb = 10**9
        models = ["qwen3:0.6b", "qwen3:4b", "big:70b"]
        sizes = {"qwen3:0.6b": gb // 2, "qwen3:4b": 3 * gb, "big:70b": 40 * gb}
        with mock.patch.object(firstrun, "_memory", return_value=16 * gb):
            self.assertEqual(firstrun._preferred(models, sizes), 1)  # 70b is too big
        with mock.patch.object(firstrun, "_memory", return_value=128 * gb):
            self.assertEqual(firstrun._preferred(models, sizes), 2)
        with mock.patch.object(firstrun, "_memory", return_value=0):  # not known
            self.assertEqual(firstrun._preferred(models, sizes), 2)
        with mock.patch.object(firstrun, "_memory", return_value=gb // 10):
            self.assertEqual(firstrun._preferred(models, sizes), 0)  # nothing fits
        self.assertEqual(firstrun._preferred(models, {}), 0)  # sizes not told
        self.assertGreater(firstrun._memory(), 0)

    def test_ollama_list_shows_sizes_and_leaves_embedding_models_out(self):
        gb = 10**9
        reply = configure.ModelDiscovery(
            ["mxbai-embed-large:latest", "nomic-embed-text", "qwen3:0.6b", "qwen3:4b"],
            True,
            sizes={"qwen3:0.6b": gb // 2, "qwen3:4b": 3 * gb, "nomic-embed-text": gb},
        )
        seen = {}

        def pick(title, options, **kwargs):
            if "Choose a model" in title:
                seen.update(kwargs, options=options)
                return kwargs["initial_index"]
            return 0

        with (
            mock.patch.object(
                configure, "discover_ollama_models", side_effect=lambda *a, **k: reply
            ),
            mock.patch.object(firstrun, "_memory", return_value=16 * gb),
            mock.patch.object(ui, "pick_from_list", pick),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                strip_ansi(firstrun._ollama_entry().note), "ready: 2 models installed"
            )
            firstrun.run()
        self.assertEqual(
            seen["options"], ["qwen3:0.6b", "qwen3:4b", "Use another address"]
        )
        self.assertEqual(
            [strip_ansi(x) for x in seen["labels"]],
            [
                "qwen3:0.6b           0.5 GB",
                "qwen3:4b             3.0 GB",
                "Use another address",
            ],
        )
        self.assertEqual(self.saved()["model"], "qwen3:4b")  # Enter takes the 4b

    def test_ollama_probe_reads_sizes(self):
        body = json.dumps(
            {
                "models": [
                    {"name": "a", "size": 5},
                    {"name": "b"},
                    {"name": "c", "size": "x"},
                ]
            }
        ).encode()
        with mock.patch.object(configure, "open_url") as opened:
            opened.return_value.__enter__.return_value = io.BytesIO(body)
            reply = DISCOVER_OLLAMA("http://127.0.0.1:1")
        self.assertEqual((reply.models, reply.sizes), (["a", "b", "c"], {"a": 5}))

    # --- the hidden key prompt --------------------------------------------------------

    def secret(self, *keys, ask=None):
        """Type keys at a prompt of a terminal; return (answer, screen).

        The hidden key prompt unless `ask` gives another one to call.
        """
        feed = iter(keys)
        screen = io.StringIO()
        screen.isatty = lambda: True
        with (
            mock.patch("sys.stdout", screen),
            mock.patch("sys.stdin", mock.Mock(isatty=lambda: True, fileno=lambda: 0)),
            mock.patch.object(termios, "tcgetattr", return_value=[]),
            mock.patch.object(termios, "tcsetattr") as restored,
            mock.patch.object(tty, "setcbreak") as self.cbreak,
            mock.patch.object(
                ui, "_read_tty_key", side_effect=lambda fd, **how: next(feed)
            ),
        ):
            try:
                answer = (ask or (lambda: ui.ask_secret("key: ")))()
            finally:
                restored.assert_called_once()  # the terminal is put back
        return answer, screen.getvalue()

    def test_escape_at_the_hidden_key_prompt_goes_back(self):
        self.assertEqual(self.secret("s", "k", "esc")[0], None)
        answer, screen = self.secret("s", "k", "-", "x", "backspace", "1", "enter")
        self.assertEqual(answer, "sk-1")
        self.assertNotIn("sk-1", screen)  # never echoed
        self.assertEqual(self.secret("a", "ctrl_u", "paste: sk-2 ", "enter")[0], "sk-2")
        self.assertEqual(self.secret("enter")[0], "")
        with self.assertRaises(KeyboardInterrupt):
            self.secret("a", "ctrl_c")
        with mock.patch("getpass.getpass", side_effect=None, return_value=" typed "):
            self.assertEqual(ui.ask_secret("key: "), "typed")  # no terminal: getpass

    def test_escape_at_the_key_step_returns_to_the_menu(self):
        with mock.patch.object(ui, "ask_secret", return_value=None):
            self.leaves("key", 1)
        answers = iter(["sk-bad", None])  # Escape when asked again
        with (
            mock.patch.object(
                ui, "ask_secret", side_effect=lambda *a, **how: next(answers)
            ),
            mock.patch.object(
                configure,
                "verify_api_key",
                side_effect=None,
                return_value=("invalid", "HTTP 401"),
            ),
        ):
            self.leaves("key", 1)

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
            for interactive, terminal in ((False, True), (True, False)):
                with (
                    mock.patch.object(sys.stdin, "isatty", return_value=terminal),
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
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertIn(
                "pip install 'wrencode[chatgpt]'", MISSING_PACKAGES("chatgpt")
            )
            self.assertIn("pip install 'wrencode[mlx]'", MISSING_PACKAGES("mlx"))
            with mock.patch.object(configure, "is_frozen", return_value=True):
                self.assertIn(
                    "standalone program does not carry", MISSING_PACKAGES("chatgpt")
                )
            self.assertEqual(MISSING_PACKAGES("ollama"), "")  # needs nothing
        with mock.patch("importlib.util.find_spec", return_value=object()):
            self.assertEqual(MISSING_PACKAGES("chatgpt"), "")


if __name__ == "__main__":
    unittest.main()
