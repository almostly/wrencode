"""Per-project conversations in plain files: isolation, listing, resume and search."""

from __future__ import annotations

import io
import json
import os
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from wrencode import app, backends, history, sessions
from wrencode.auth import manager


def said(text: str) -> dict[str, str]:
    """Build one user message."""
    return {"role": "user", "content": text}


class TestProjectHistory(unittest.TestCase):
    """The interactive loop's history with no extras installed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name).resolve()
        self.config = self.root / "config"
        for name in ("one", "two"):
            (self.root / name).mkdir()
        for patch in (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.multiple(
                backends, **{k: v for k, v in vars(backends).items() if k.isupper()}
            ),
            mock.patch.multiple(manager, ACTIVE="", PENDING=""),
            mock.patch.multiple(app, _STORE=None, _SESSION_ID=None),
            mock.patch.object(history, "open_store", return_value=None),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        backends.CONFIG_DIR = self.config
        backends.BACKEND, backends.MODEL = "ollama", "fixture"

    def start(self, project: str) -> list[dict[str, str]]:
        """Launch wrencode in a project folder, as a fresh process would."""
        os.environ["WRENCODE_WORKSPACE"] = str(self.root / project)
        with redirect_stdout(io.StringIO()):
            return app._start_history()

    def run_command(self, command: str, messages: list) -> str:
        """Run a slash command and return what it printed."""
        with redirect_stdout(io.StringIO()) as out:
            app.handle_slash_command(command, messages, None)
        return out.getvalue()

    def talk(self, project: str, first: str, second: str) -> None:
        """Hold two conversations in a project and leave."""
        messages = self.start(project)
        messages.append(said(first))
        app.save_history(messages)
        self.run_command("/new", messages)
        self.assertEqual(messages, [])
        messages.append(said(second))
        app.save_history(messages)

    def test_each_project_lists_and_resumes_only_its_own(self):
        self.talk("one", "alpha plan", "alpha review")
        self.talk("two", "beta plan", "beta review")
        for project, mine, theirs in (
            ("one", "alpha", "beta"),
            ("two", "beta", "alpha"),
        ):
            messages = self.start(project)  # a restart continues the latest
            self.assertEqual(messages, [said(mine + " review")])
            listing = self.run_command("/sessions", messages)
            self.assertIn(mine + " plan", listing)
            self.assertIn(mine + " review", listing)
            self.assertNotIn(theirs, listing)
            self.assertIn("Resumed session #1", self.run_command("/resume 1", messages))
            self.assertEqual(messages, [said(mine + " plan")])
            self.assertIn("No session #3", self.run_command("/resume 3", messages))
            self.assertIn("No matches", self.run_command("/search " + theirs, messages))

    def test_new_keeps_the_previous_conversation(self):
        messages = self.start("one")
        messages.append(said("keep me"))
        for command in ("/new", "/clear", "/c"):
            printed = self.run_command(command, messages)
            self.assertEqual(messages, [])
            self.assertIn("The previous one is kept", printed)
        # Starting over again and again takes one number and writes no file.
        self.assertEqual(app._SESSION_ID, 2)
        store = app._STORE
        assert isinstance(store, sessions.FileStore)
        directory = store.directory(app._history_workspace())
        self.assertEqual(
            sorted(p.name for p in directory.iterdir()), ["1.json", "workspace.json"]
        )
        # A restart continues the latest conversation that holds a message.
        messages = self.start("one")
        self.assertEqual(messages, [said("keep me")])
        self.assertIn("keep me", self.run_command("/sessions", messages))
        self.run_command("/new", messages)
        messages.append(said("second"))
        self.run_command("/resume 1", messages)
        self.assertEqual(messages, [said("keep me")])
        self.run_command("/resume 2", messages)
        self.assertEqual(messages, [said("second")])

    def test_search_finds_a_past_conversation_by_its_words(self):
        self.talk("one", "rename the parser module", "fix the flaky upload test")
        messages = self.start("one")
        found = self.run_command("/search PARSER rename", messages)
        self.assertIn("#1", found)
        self.assertIn("rename the parser module", found)
        self.assertNotIn("upload", found)
        self.assertIn("Usage", self.run_command("/search", messages))

    def test_earlier_shared_history_is_kept_and_only_copied_on_request(self):
        self.config.mkdir()
        shared = self.config / "history.json"
        shared.write_text(json.dumps([said("from before projects")]))
        before = shared.read_bytes()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(self.start("one"), [])  # never loaded on its own
        messages: list = []
        self.assertIn("/resume legacy", self.run_command("/sessions", messages))
        copied = self.run_command("/resume legacy", messages)
        self.assertIn("Copied the earlier conversation", copied)
        self.assertEqual(messages, [said("from before projects")])
        self.assertEqual(shared.read_bytes(), before)
        self.assertEqual(self.start("one"), [said("from before projects")])
        self.assertEqual(self.start("two"), [])  # the other project did not ask
        shared.unlink()
        self.assertIn("no earlier", self.run_command("/resume legacy", []))

    def test_history_file_variable_keeps_one_file_as_before(self):
        target = self.root / "mine.json"
        os.environ["WRENCODE_HISTORY_FILE"] = str(target)
        messages = self.start("one")
        self.assertIsNone(app._STORE)
        messages.append(said("single file"))
        app.save_history(messages)
        self.assertEqual(json.loads(target.read_text()), [said("single file")])
        self.assertEqual(self.start("two"), [said("single file")])
        self.assertFalse((self.config / "sessions").exists())
        self.assertIn("WRENCODE_HISTORY_FILE", self.run_command("/sessions", messages))
        self.run_command("/clear", messages)
        self.assertEqual(json.loads(target.read_text()), [])

    def test_postgres_store_is_used_when_it_opens(self):
        store = mock.Mock()
        store.latest_session.return_value = 7
        store.load.return_value = [said("from postgres")]
        with mock.patch.object(history, "open_store", return_value=store):
            self.assertEqual(self.start("one"), [said("from postgres")])
        self.assertIs(app._STORE, store)
        store.load.assert_called_once_with(7)
        app.save_history([said("x")])
        store.save.assert_called_once_with(7, [said("x")])
        self.assertFalse((self.config / "sessions").exists())

    def test_connections_in_one_project_keep_separate_sessions(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
            manager.command(["connect", "other", "--backend", "ollama"])
        messages = self.start("one")
        messages.append(said("no connection"))
        app.save_history(messages)
        with mock.patch.object(backends, "load_model", return_value=None):
            self.run_command("/connection mini", messages)
            self.assertEqual(messages, [])
            messages.append(said("for mini"))
            self.run_command("/connection other", messages)
            self.assertEqual(messages, [])
            self.assertNotIn("mini", self.run_command("/sessions", messages))
            self.run_command("/connection mini", messages)
            self.assertEqual(messages, [said("for mini")])
        # The same connection in another project starts empty too.
        os.environ["WRENCODE_WORKSPACE"] = str(self.root / "two")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(app._start_history(), [])

    def test_starting_and_leaving_writes_nothing(self):
        messages = self.start("one")
        app.save_history(messages)
        self.run_command("/sessions", messages)
        self.assertFalse((self.config / "sessions").exists())

    def test_session_files_are_private_and_name_their_workspace(self):
        self.talk("one", "a", "b")
        store = app._STORE
        assert isinstance(store, sessions.FileStore)
        directory = store.directory(app._history_workspace())
        self.assertEqual(
            json.loads((directory / "workspace.json").read_text())["workspace"],
            str(self.root / "one"),
        )
        if os.name != "nt":
            self.assertEqual(directory.stat().st_mode & 0o077, 0)
            self.assertEqual((directory / "1.json").stat().st_mode & 0o077, 0)

    def test_core_install_has_no_dependencies(self):
        text = (pathlib.Path(__file__).parent.parent / "pyproject.toml").read_text()
        self.assertIn("\ndependencies = []\n", text)


if __name__ == "__main__":
    unittest.main()
