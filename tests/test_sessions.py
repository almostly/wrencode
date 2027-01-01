"""Per-project conversations in plain files: isolation, listing, resume and search."""

from __future__ import annotations

import io
import json
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from wrencode import app, backends, history, sessions, ui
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
            mock.patch.object(app, "_WORKSPACE", None, create=True),
            mock.patch.object(ui, "SESSION_AUTO_APPROVE", False),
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

    def workspace(self, store: sessions.FileStore) -> str:
        """Return the current workspace key, as the loop computes it for files."""
        with mock.patch.object(app, "_STORE", store):
            return app._history_workspace()

    def clear_sessions(self, *stores: sessions.FileStore, ws: str = "") -> None:
        """Remove a workspace's session files and what the stores remember of them."""
        for store in stores:
            store.__init__()  # forget what it read and wrote
            for path in store.directory(ws or self.workspace(store)).glob("*.json"):
                if path.stem.isdigit():
                    path.unlink()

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
            sorted(p.name for p in directory.iterdir()),
            [".lock", "1.json", "workspace.json"],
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

    def test_two_wrencodes_starting_together_get_their_own_sessions(self):
        os.environ["WRENCODE_WORKSPACE"] = str(self.root / "one")
        first, second = sessions.FileStore(), sessions.FileStore()
        app._STORE = first
        ws = self.workspace(first)
        a = first.new_session(ws, "b", "m")
        b = second.new_session(ws, "b", "m")
        self.assertEqual((a, b), (1, 1))  # neither has written yet
        for one, other in ((first, second), (second, first)):
            with self.subTest(first_to_save=one is first):
                self.clear_sessions(first, second, ws=ws)
                one.new_session(ws, "b", "m")
                other.new_session(ws, "b", "m")
                kept = one.save(1, [said("from one")], ws)
                moved = other.save(1, [said("from other")], ws)
                self.assertEqual((kept, moved), (1, 2))
                self.assertEqual(one.load(1, ws), [said("from one")])
                self.assertEqual(one.load(2, ws), [said("from other")])
                # Each keeps writing to its own session afterwards.
                self.assertEqual(one.save(1, [said("from one"), said("more")], ws), 1)
                self.assertEqual(other.save(2, [said("from other"), said("x")], ws), 2)

    def test_two_wrencodes_resuming_one_session_do_not_overwrite_it(self):
        os.environ["WRENCODE_WORKSPACE"] = str(self.root / "one")
        app._STORE = seed = sessions.FileStore()
        ws = self.workspace(seed)
        for first_saver in (0, 1):
            with self.subTest(first_saver=first_saver):
                self.clear_sessions(seed, ws=ws)
                seed.save(seed.new_session(ws, "b", "m"), [said("shared start")], ws)
                pair = [sessions.FileStore(), sessions.FileStore()]
                for store in pair:  # both resume the latest session
                    self.assertEqual(store.load(1, ws), [said("shared start")])
                early, late = pair[first_saver], pair[1 - first_saver]
                mine = [said("shared start"), said("early writer")]
                theirs = [said("shared start"), said("late writer")]
                self.assertEqual(early.save(1, mine, ws), 1)
                self.assertEqual(late.save(1, theirs, ws), 2)  # stale: kept apart
                self.assertEqual(seed.load(1, ws), mine)
                self.assertEqual(seed.load(2, ws), theirs)
                # Saving an untouched, empty view on quit never replaces either.
                third = sessions.FileStore()
                third.load(1, ws)
                early.save(1, [*mine, said("again")], ws)
                self.assertEqual(third.save(1, [], ws), 1)
                self.assertEqual(seed.load(1, ws), [*mine, said("again")])

    def resumed_by_two(self) -> tuple[sessions.FileStore, sessions.FileStore, str]:
        """Open one saved session in two independent wrencodes."""
        os.environ["WRENCODE_WORKSPACE"] = str(self.root / "one")
        first, second = sessions.FileStore(), sessions.FileStore()
        app._STORE = first
        ws = self.workspace(first)
        first.save(first.new_session(ws, "b", "m"), [said("seed")], ws)
        for store in (first, second):
            self.assertEqual(store.load(1, ws), [said("seed")])
        return first, second, ws

    def test_conflict_save_fails_closed_when_numbers_cannot_be_listed(self):
        first, second, ws = self.resumed_by_two()
        first.save(1, [said("seed"), said("A")], ws)
        path = first.directory(ws) / "1.json"
        before = path.read_bytes()
        theirs = [said("seed"), said("B")]
        with (
            mock.patch.object(pathlib.Path, "iterdir", side_effect=OSError("denied")),
            self.assertRaises(sessions.storage.StorageError) as raised,
        ):
            second.save(1, theirs, ws)
        self.assertIn("not saved", str(raised.exception))
        self.assertEqual(path.read_bytes(), before)  # A's work is untouched
        self.assertEqual(
            sorted(p.name for p in path.parent.glob("*.json")),
            ["1.json", "workspace.json"],
        )
        self.assertEqual(second.save(1, theirs, ws), 2)  # the retry finds a number
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(first.load(2, ws), theirs)

    def test_conflict_save_never_takes_a_number_that_is_in_use(self):
        first, second, ws = self.resumed_by_two()
        first.save(1, [said("seed"), said("A")], ws)
        taken = first.directory(ws) / "2.json"
        with mock.patch.object(second, "_unused", return_value=2):
            taken.write_text(json.dumps([said("someone else")]))
            with self.assertRaises(sessions.storage.StorageError):
                second.save(1, [said("seed"), said("B")], ws)
        self.assertEqual(json.loads(taken.read_text()), [said("someone else")])
        self.assertEqual(second.save(1, [said("seed"), said("B")], ws), 3)

    def test_leaving_an_unchanged_session_writes_nothing(self):
        first, second, ws = self.resumed_by_two()
        first.save(1, [said("seed"), said("A")], ws)
        files = sorted(p.name for p in first.directory(ws).iterdir())
        self.assertEqual(second.save(1, [said("seed")], ws), 1)  # untouched
        self.assertEqual(sorted(p.name for p in first.directory(ws).iterdir()), files)
        self.assertEqual(sessions.FileStore().latest_session(ws), 1)
        self.assertEqual(first.load(1, ws), [said("seed"), said("A")])
        # Through the loop: quit without typing, in a second wrencode.
        messages = self.start("one")
        self.assertEqual(messages, [said("seed"), said("A")])
        other = sessions.FileStore()
        other.load(1, ws)
        other.save(1, [*messages, said("newer")], ws)
        self.run_command("/quit", messages)
        self.assertEqual(self.start("one"), [said("seed"), said("A"), said("newer")])
        self.assertEqual(app._SESSION_ID, 1)
        # And an untouched empty one, started beside a session that then saved.
        empty = self.start("two")
        other.save(
            other.new_session(self.workspace(other), "b", "m"),
            [said("x")],
            self.workspace(other),
        )
        self.run_command("/quit", empty)
        self.assertEqual(self.start("two"), [said("x")])

    def test_failed_reload_keeps_the_earlier_baseline(self):
        first, second, ws = self.resumed_by_two()
        theirs = [said("seed"), said("other")]
        second.save(1, theirs, ws)
        self.assertEqual(first.save(1, [said("seed")], ws), 1)  # unchanged: no write
        with self.failing_read("load_messages"), self.assertRaises(OSError):
            first.load(1, ws)
        # The first view never took the other's messages, so its save must not
        # be written over them.
        mine = [said("seed"), said("mine")]
        self.assertEqual(first.save(1, mine, ws), 2)
        fresh = sessions.FileStore()
        self.assertEqual(fresh.load(1, ws), theirs)
        self.assertEqual(fresh.load(2, ws), mine)

    def failing_read(self, failing: str):
        """Fail a session read after its revision is taken, or the repair after it."""
        if failing == "repair_history":
            return mock.patch.object(backends, failing, side_effect=OSError("io"))
        if failing == "digest":
            digest = sessions._digest

            def interrupted(messages):
                # Ctrl-C lands while the other writer's view is being taken in.
                if any(m.get("content") == "other" for m in messages):
                    raise KeyboardInterrupt
                return digest(messages)

            return mock.patch.object(sessions, "_digest", interrupted)
        real = sessions.storage.load_messages

        def load_messages(path):
            # Only the read of the session being opened fails, not a listing.
            if sys._getframe(1).f_code.co_name in {"read", "load"}:
                raise OSError("io")
            return real(path)

        return mock.patch.object(sessions.storage, "load_messages", load_messages)

    def reload_fails_then_edit(self, command: str, failing: str) -> None:
        """Fail a reload of the open session in the loop, then type and save."""
        messages = self.start("one")
        if command.startswith("/connection"):  # be on that connection already
            with mock.patch.object(backends, "load_model", return_value=None):
                self.run_command(command, messages)
        ws = app._history_workspace()
        messages.append(said("start"))
        app.save_history(messages)
        other = sessions.FileStore()
        theirs = [*other.load(1, ws), said("other")]
        other.save(1, theirs, ws)
        error = KeyboardInterrupt if failing == "digest" else OSError
        with (
            self.failing_read(failing),
            mock.patch.object(backends, "load_model", return_value=None),
            self.assertRaises(error),
        ):
            self.run_command(command, messages)
        self.assertEqual(messages, [said("start")])  # still the earlier view
        app.save_history(messages)  # what the loop does on Ctrl-C: nothing to write
        self.assertEqual(sessions.FileStore().load(1, ws), theirs)
        messages.append(said("mine"))
        with redirect_stdout(io.StringIO()) as out:
            app.save_history(messages)
        self.assertIn("both are kept", out.getvalue())
        fresh = sessions.FileStore()
        self.assertEqual(fresh.load(1, ws), theirs)
        self.assertEqual(fresh.load(app._SESSION_ID, ws), [said("start"), said("mine")])

    def test_failed_resume_of_the_open_session_loses_neither_writer(self):
        for failing in ("load_messages", "repair_history", "digest"):
            with self.subTest(failing=failing):
                self.reload_fails_then_edit("/resume 1", failing)
                self.forget_sessions()

    def test_failed_connection_reload_loses_neither_writer(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
        for failing in ("load_messages", "repair_history", "digest"):
            with self.subTest(failing=failing):
                self.reload_fails_then_edit("/connection mini", failing)
                self.forget_sessions()
                manager.ACTIVE = ""
                backends.BACKEND, backends.MODEL = "ollama", "fixture"

    def test_interrupted_save_does_not_trust_its_own_half_done_write(self):
        first, second, ws = self.resumed_by_two()
        mine = [said("seed"), said("mine")]
        with (
            mock.patch.object(sessions, "_revision", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            first.save(1, mine, ws)  # interrupted before anything is written
        self.assertEqual(second.load(1, ws), [said("seed")])
        self.assertEqual(first.save(1, mine, ws), 1)
        # Interrupted after the file is written but before it is recorded: the
        # next save keeps what is on disk and takes another number.
        real, calls = sessions._revision, []

        def late(path):
            calls.append(path)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(path)

        more = [*mine, said("more")]
        with (
            mock.patch.object(sessions, "_revision", late),
            self.assertRaises(KeyboardInterrupt),
        ):
            first.save(1, more, ws)
        self.assertEqual(first.save(1, [*more, said("again")], ws), 2)
        self.assertEqual(second.load(1, ws), more)

    def test_connection_switch_survives_a_failing_sdk_close(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
        messages = self.start("one")
        messages.append(said("before the switch"))
        session = mock.Mock()
        session.close.side_effect = RuntimeError("sdk gone")
        with (
            mock.patch.object(app, "_AGENT_SDK_SESSION", session),
            mock.patch.object(backends, "load_model", return_value=None),
        ):
            printed = self.run_command("/connection mini", messages)
            self.assertIsNone(app._AGENT_SDK_SESSION)  # let go of, not reused
        self.assertEqual(messages, [])
        self.assertEqual(manager.ACTIVE, "mini")
        self.assertIn("did not close cleanly", printed)
        self.assertIn("Using mini", printed)

    def forget_sessions(self) -> None:
        """Start the next case from an empty configuration directory."""
        shutil.rmtree(self.config / "sessions", ignore_errors=True)
        app._STORE = app._SESSION_ID = app._WORKSPACE = None

    def test_a_save_that_cannot_lock_is_reported_and_writes_nothing(self):
        first, second, ws = self.resumed_by_two()
        path = first.directory(ws) / "1.json"
        before = path.read_bytes()
        locker = "msvcrt.locking" if os.name == "nt" else "fcntl.flock"
        with (
            mock.patch(locker, side_effect=OSError("timed out")),
            self.assertRaises(sessions.storage.StorageError) as raised,
        ):
            second.save(1, [said("seed"), said("B")], ws)
        self.assertIn("not saved", str(raised.exception))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(second.save(1, [said("seed"), said("B")], ws), 1)

    def test_the_loop_follows_a_session_moved_by_a_conflict(self):
        messages = self.start("one")
        messages.append(said("mine"))
        other = sessions.FileStore()
        other.save(
            other.new_session(app._history_workspace(), "b", "m"),
            [said("theirs")],
            app._history_workspace(),
        )
        with redirect_stdout(io.StringIO()) as out:
            app.save_history(messages)
        self.assertEqual(app._SESSION_ID, 2)
        self.assertIn("saved as session #2; both are kept", out.getvalue())
        messages.append(said("more"))
        app.save_history(messages)
        self.assertEqual(self.start("one"), [said("mine"), said("more")])
        listing = self.run_command("/sessions", [])
        self.assertIn("theirs", listing)

    def test_failed_resume_leaves_the_open_session_in_place(self):
        self.talk("one", "first conversation", "second conversation")
        messages = self.start("one")
        self.assertEqual(app._SESSION_ID, 2)
        with (
            mock.patch.object(app, "_read_view", side_effect=OSError("disk")),
            self.assertRaises(OSError),
        ):
            self.run_command("/resume 1", messages)
        self.assertEqual(app._SESSION_ID, 2)
        messages.append(said("still the second"))
        app.save_history(messages)
        store = app._STORE
        assert isinstance(store, sessions.FileStore)
        ws = app._history_workspace()
        self.assertEqual(store.load(1, ws), [said("first conversation")])
        self.assertEqual(len(store.load(2, ws)), 2)

    def test_folder_named_like_a_connection_suffix_stays_separate(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
        messages = self.start("one")
        with mock.patch.object(backends, "load_model", return_value=None):
            self.run_command("/connection mini", messages)
        messages.append(said("named connection in one"))
        app.save_history(messages)
        sibling = "one#connection=" + manager.history_key()
        (self.root / sibling).mkdir()
        manager.ACTIVE = ""
        backends.BACKEND = "ollama"
        self.assertEqual(self.start(sibling), [])
        self.assertNotIn("named connection", self.run_command("/sessions", []))
        self.assertIn("No matches", self.run_command("/search named", []))

    def test_connection_switch_from_a_named_history_file_loads_no_earlier_file(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
        os.environ["WRENCODE_HISTORY_FILE"] = str(self.root / "mine.json")
        manager.ACTIVE = "mini"  # where the earlier version kept this connection
        earlier = app.history_file_path()
        earlier.parent.mkdir(parents=True)
        earlier.write_text(json.dumps([said("earlier connection file")]))
        manager.ACTIVE = ""
        messages = self.start("one")
        self.assertIsNone(app._STORE)
        messages.append(said("single file"))
        with mock.patch.object(backends, "load_model", return_value=None):
            self.run_command("/connection mini", messages)
            self.assertEqual(messages, [])  # as launching with -c mini does
            self.assertIsInstance(app._STORE, sessions.FileStore)
            manager.ACTIVE = "mini"
            self.assertEqual(self.start("one"), [])
            # A switch that fails goes back to the single file, store included.
            manager.ACTIVE = ""
            messages = self.start("one")
            with (
                mock.patch.object(app, "_read_view", side_effect=ValueError("no")),
                self.assertRaises(ValueError),
            ):
                self.run_command("/connection mini", messages)
            self.assertIsNone(app._STORE)
            self.assertIsNone(app._SESSION_ID)
        self.assertEqual(messages, [said("single file")])

    def test_session_files_are_private_and_name_their_workspace(self):
        self.talk("one", "a", "b")
        store = app._STORE
        assert isinstance(store, sessions.FileStore)
        directory = store.directory(app._history_workspace())
        self.assertEqual(
            json.loads((directory / "workspace.json").read_text()),
            {"folder": str(self.root / "one"), "connection": ""},
        )
        if os.name != "nt":
            self.assertEqual(directory.stat().st_mode & 0o077, 0)
            self.assertEqual((directory / "1.json").stat().st_mode & 0o077, 0)

    def test_interrupt_while_numbering_a_new_session_keeps_the_previous_one(self):
        for command in ("/new", "/clear", "/c"):
            with self.subTest(command=command):
                messages = self.start("one")
                messages.append(said("keep me"))
                app.save_history(messages)
                with (
                    mock.patch.object(
                        sessions.FileStore, "_ids", side_effect=KeyboardInterrupt
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    self.run_command(command, messages)
                app.save_history(messages)  # what the loop does on Ctrl-C
                self.assertEqual(self.everything_saved(), {"keep me"})
                self.assertEqual(self.start("one"), [said("keep me")])
                self.forget_sessions()

    def test_interrupt_just_after_the_baseline_moves_keeps_the_other_writer(self):
        def interrupting(real):
            def method(self, *args, **kwargs):
                result = real(self, *args, **kwargs)
                signal.raise_signal(signal.SIGINT)  # Ctrl-C as the call returns
                return result

            return method

        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
        for command in ("/resume 1", "/connection mini"):
            with self.subTest(command=command):
                messages = self.start("one")
                with mock.patch.object(backends, "load_model", return_value=None):
                    if command.startswith("/connection"):
                        self.run_command(command, messages)
                    ws = app._history_workspace()
                    messages.append(said("start"))
                    app.save_history(messages)
                    other = sessions.FileStore()
                    other.save(1, [*other.load(1, ws), said("other")], ws)
                    patches = [
                        mock.patch.object(
                            sessions.FileStore,
                            name,
                            interrupting(getattr(sessions.FileStore, name)),
                        )
                        for name in ("adopt", "rebase")
                        if hasattr(sessions.FileStore, name)
                    ]
                    try:
                        for patch in patches:
                            patch.start()
                        self.run_command(command, messages)
                    except KeyboardInterrupt:
                        pass
                    finally:
                        for patch in patches:
                            patch.stop()
                with redirect_stdout(io.StringIO()):
                    app.save_history(messages)  # the loop's Ctrl-C handler
                    messages.append(said("mine"))
                    app.save_history(messages)
                self.assertEqual(self.everything_saved(), {"start", "other", "mine"})
                self.forget_sessions()
                manager.ACTIVE = ""
                backends.BACKEND, backends.MODEL = "ollama", "fixture"

    def everything_saved(self) -> set[str]:
        """Collect every message text held by any session file, in any workspace."""
        found = set()
        for path in (self.config / "sessions").glob("*/*.json"):
            if path.stem.isdigit():
                found |= {m["content"] for m in json.loads(path.read_text())}
        return found

    def mixed_sessions(self, *groups: set[str]) -> list[str]:
        """Name session files holding messages from more than one conversation."""
        mixed = []
        for path in (self.config / "sessions").glob("*/*.json"):
            if path.stem.isdigit():
                texts = {m["content"] for m in json.loads(path.read_text())}
                if sum(1 for group in groups if texts & group) > 1:
                    mixed.append(str(path))
        return mixed

    def saved_sessions(self) -> dict[tuple[str, str], list[str]]:
        """Return each session file's messages, in order, by workspace and number."""
        return {
            (path.parent.name, path.stem): [
                m["content"] for m in json.loads(path.read_text())
            ]
            for path in (self.config / "sessions").glob("*/*.json")
            if path.stem.isdigit()
        }

    def assert_only_appended(self, before, extra, where):
        """Check, session by session, that one new message is all that changed.

        Every file from before is as it was, or has the new message at its end.
        A file that is new holds a conversation that existed, from its start and
        in order, or one of `extra`, with or without the new message. The new
        message was saved exactly once.
        """
        after = self.saved_sessions()
        known = [*before.values(), *extra, []]
        endings = 0
        for key, texts in after.items():
            typed = texts[-1:] == ["typed after"]
            endings += typed
            rest = texts[:-1] if typed else texts
            self.assertNotIn("typed after", rest, where)
            if key in before:
                self.assertEqual(rest, before[key], f"{key} {where}")
            else:
                self.assertTrue(
                    any(rest == old[: len(rest)] for old in known),
                    f"new session {key} holds {texts} {where}",
                )
        self.assertEqual(set(before) - set(after), set(), where)
        self.assertEqual(endings, 1, where)

    def interrupted_at_every_step(
        self, prepare, command, expected, groups=(), extra=()
    ):
        """Deliver Ctrl-C at each line a transition executes, one run per line.

        After each run the loop's own Ctrl-C handler saves, the user types one
        more message and saves again. Nothing saved before may be missing
        afterwards, and no session may hold two conversations' messages.
        """
        package = str(pathlib.Path(app.__file__).parent)
        clean = {k: v for k, v in vars(backends).items() if k.isupper()}

        def run(stop_at):
            vars(backends).update(clean)
            manager.ACTIVE = ""
            app._STORE = app._SESSION_ID = app._WORKSPACE = None
            self.forget_sessions()
            messages = prepare()
            before = self.saved_sessions()
            opened = (app._STORE, app._SESSION_ID, app._WORKSPACE, manager.ACTIVE)
            ui.SESSION_AUTO_APPROVE = True  # the user chose "allow all" here
            seen = delivered = 0

            def tracer(frame, event, arg):
                nonlocal seen
                if not frame.f_code.co_filename.startswith(package):
                    return None
                if event == "line":
                    seen += 1
                    if seen == stop_at:
                        signal.raise_signal(signal.SIGINT)
                return tracer

            handler = signal.getsignal(signal.SIGINT)
            sys.settrace(tracer)
            try:
                with (
                    redirect_stdout(io.StringIO()),
                    mock.patch.object(backends, "load_model", return_value=None),
                ):
                    app.handle_slash_command(command, messages, None)
            except KeyboardInterrupt:
                delivered += 1
            finally:
                sys.settrace(None)
            self.assertIs(signal.getsignal(signal.SIGINT), handler)
            # On this path, which has no other failure, no Ctrl-C is swallowed.
            self.assertEqual(delivered, 1 if stop_at else 0, f"at line {stop_at}")
            now = (app._STORE, app._SESSION_ID, app._WORKSPACE, manager.ACTIVE)
            if now != opened:  # another conversation: the approval ended
                self.assertFalse(ui.SESSION_AUTO_APPROVE, f"at line {stop_at}")
            with redirect_stdout(io.StringIO()):
                app.save_history(messages)  # the loop's Ctrl-C handler
                messages.append(said("typed after"))
                app.save_history(messages)
            self.assert_only_appended(before, extra, f"at line {stop_at}")
            missing = (expected | {"typed after"}) - self.everything_saved()
            self.assertFalse(
                missing, f"lost {missing} when interrupted at line {stop_at}"
            )
            self.assertEqual(self.mixed_sessions(*groups), [], f"at line {stop_at}")
            return seen

        steps = run(0)  # never interrupted: how many lines there are
        self.assertGreater(steps, 5)
        for stop_at in range(1, steps + 1):
            run(stop_at)
        return steps

    def two_conversations(self):
        """Open the second of two saved conversations."""
        self.talk("one", "first conversation", "second conversation")
        return self.start("one")

    def beside_another_writer(self):
        """Open a conversation that another wrencode has since added to."""
        messages = self.start("one")
        messages.append(said("start"))
        app.save_history(messages)
        other = sessions.FileStore()
        ws = app._history_workspace()
        other.save(1, [*other.load(1, ws), said("other")], ws)
        return messages

    def test_interrupt_at_every_step_of_new(self):
        for command in ("/new", "/clear", "/c"):
            with self.subTest(command=command):
                self.interrupted_at_every_step(
                    self.two_conversations,
                    command,
                    {"first conversation", "second conversation"},
                )

    def test_interrupt_at_every_step_of_resume(self):
        both = {"first conversation", "second conversation"}
        self.interrupted_at_every_step(
            self.two_conversations,
            "/resume 1",
            both,
            ({"first conversation"}, {"second conversation"}),
        )
        self.interrupted_at_every_step(
            self.beside_another_writer, "/resume 1", {"start", "other"}
        )

    def test_interrupt_at_every_step_of_resume_legacy(self):
        def prepare():
            self.config.mkdir(exist_ok=True)
            (self.config / "history.json").write_text(json.dumps([said("legacy")]))
            return self.two_conversations()

        self.interrupted_at_every_step(
            prepare,
            "/resume legacy",
            {"first conversation", "second conversation"},
            ({"first conversation"}, {"second conversation"}, {"legacy"}),
            extra=(["legacy"],),
        )
        self.assertEqual(
            json.loads((self.config / "history.json").read_text()), [said("legacy")]
        )

    def test_interrupt_at_every_step_of_connection(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
            manager.command(["connect", "other", "--backend", "ollama"])

        def on_mini():
            messages = self.start("one")
            with (
                redirect_stdout(io.StringIO()),
                mock.patch.object(backends, "load_model", return_value=None),
            ):
                app.handle_slash_command("/connection mini", messages, None)
                messages.append(said("for mini"))
                app.handle_slash_command("/connection other", messages, None)
            messages.append(said("for other"))
            app.save_history(messages)
            return messages

        def reloading():
            messages = on_mini()
            other = sessions.FileStore()
            ws = app._history_workspace()
            other.save(1, [*other.load(1, ws), said("added elsewhere")], ws)
            return messages

        self.interrupted_at_every_step(
            on_mini,
            "/connection mini",
            {"for mini", "for other"},
            ({"for mini"}, {"for other"}),
        )
        self.interrupted_at_every_step(
            reloading,
            "/connection other",
            {"for mini", "for other", "added elsewhere"},
            ({"for mini"}, {"for other", "added elsewhere"}),
        )

    def test_approval_and_model_do_not_outlive_an_interrupted_connection_switch(self):
        self.interrupted_switch_in_the_loop(again=False)

    def test_prompt_refresh_interrupted_after_a_switch_is_tried_again(self):
        self.interrupted_switch_in_the_loop(again=True)

    def interrupted_switch_in_the_loop(self, again: bool) -> None:
        """Run the real loop, with Ctrl-C as /connection commits its target.

        With `again`, a second Ctrl-C lands while the loop rebuilds its prompt
        for the new connection.
        """
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
            manager.command(["connect", "other", "--backend", "ollama"])
        os.environ["WRENCODE_WORKSPACE"] = str(self.root / "one")
        rebase = getattr(sessions.FileStore, "rebase", None)
        adopt = sessions.FileStore.adopt
        armed, turns, loads, second = [], [], [], []

        def prompt():
            if second:  # Ctrl-C while the loop catches up with the switch
                second.clear()
                signal.raise_signal(signal.SIGINT)
            return f"for {manager.ACTIVE}"

        def load():
            loads.append(1)
            return ("model", len(loads))  # 1 at start, then one per switch

        def interrupting(real):
            def method(self, *args, **kwargs):
                result = real(self, *args, **kwargs)
                if armed:  # Ctrl-C as the target's baseline is recorded
                    armed.clear()
                    if again:
                        second.append(True)
                    signal.raise_signal(signal.SIGINT)
                return result

            return method

        def typed(_hint):
            line = script.pop(0)
            if line == "/connection other":  # typed on mini, with "allow all" on
                ui.SESSION_AUTO_APPROVE = True
                armed.append(True)
            return line

        def turn(messages, system_prompt, mlx_state, **_):
            turns.append(
                (manager.ACTIVE, ui.SESSION_AUTO_APPROVE, system_prompt, mlx_state)
            )
            messages.append({"role": "assistant", "content": "done"})

        script = ["/connection mini", "on mini", "/connection other", "on other", "/q"]
        patches = [
            mock.patch.object(sys, "argv", ["wrencode"]),
            mock.patch.object(app.configure, "resolve_configuration"),
            mock.patch.object(app, "_setup_memory"),
            mock.patch.object(app, "_setup_permissions"),
            mock.patch.object(app, "_setup_mcp"),
            mock.patch.object(app, "SHOW_USAGE", False),
            mock.patch.object(backends, "load_model", load),
            mock.patch.object(app, "build_system_prompt", prompt),
            mock.patch.object(app, "run_agent_turn", turn),
            mock.patch.object(ui, "read_user_input", typed),
            mock.patch.object(sessions.FileStore, "adopt", interrupting(adopt)),
        ]
        if rebase is not None:
            patches.append(
                mock.patch.object(sessions.FileStore, "rebase", interrupting(rebase))
            )
        with redirect_stdout(io.StringIO()) as out:
            try:
                for patch in patches:
                    patch.start()
                app.main()
            finally:
                for patch in patches:
                    patch.stop()
        self.assertEqual(script, [], out.getvalue())
        self.assertEqual(armed + second, [])  # the interrupts were raised
        # and each reached the loop's own handler
        self.assertEqual(out.getvalue().count("(use /q to quit)"), 2 if again else 1)
        self.assertEqual(
            turns,
            [
                ("mini", False, "for mini", ("model", 2)),
                ("other", False, "for other", ("model", 3)),
            ],
        )

    def test_interrupt_at_every_step_of_startup(self):
        package = str(pathlib.Path(app.__file__).parent)
        self.talk("one", "first conversation", "second conversation")
        handler = signal.getsignal(signal.SIGINT)

        def run(stop_at):
            app._STORE = app._SESSION_ID = app._WORKSPACE = None
            seen, messages = 0, None

            def tracer(frame, event, arg):
                nonlocal seen
                if not frame.f_code.co_filename.startswith(package):
                    return None
                if event == "line":
                    seen += 1
                    if seen == stop_at:
                        signal.raise_signal(signal.SIGINT)
                return tracer

            sys.settrace(tracer)
            try:
                messages = self.start("one")
            except KeyboardInterrupt:
                pass
            finally:
                sys.settrace(None)
            self.assertIs(signal.getsignal(signal.SIGINT), handler)
            if messages is None:
                # Stopped before anything opened, or right after all of it did:
                # an interrupt during the commit is delivered once it is whole.
                opened = (app._STORE, app._SESSION_ID, app._WORKSPACE)
                self.assertIn(sum(x is not None for x in opened), (0, 3), stop_at)
                if app._SESSION_ID is not None:
                    self.assertEqual(app.load_history(), [said("second conversation")])
            else:  # opened whole, and a save changes nothing
                self.assertEqual(messages, [said("second conversation")], stop_at)
                app.save_history(messages)
            self.assertEqual(
                self.everything_saved(), {"first conversation", "second conversation"}
            )
            self.assertEqual(
                len(list((self.config / "sessions").glob("*/[0-9]*.json"))), 2
            )
            return seen

        steps = run(0)
        self.assertGreater(steps, 5)
        for stop_at in range(1, steps + 1):
            run(stop_at)

    def test_transition_guard_outside_the_main_thread_and_with_sigint_ignored(self):
        import threading

        handler = signal.getsignal(signal.SIGINT)
        result = []

        def elsewhere():
            transition = app._Transition()
            with transition:
                transition.hold()
                result.append(transition._installed)

        thread = threading.Thread(target=elsewhere)
        thread.start()
        thread.join()
        self.assertEqual(result, [False])
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            transition = app._Transition()
            with transition:
                self.assertFalse(transition._installed)
            self.assertIs(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGINT, handler)
        transition = app._Transition()
        with self.assertRaises(KeyboardInterrupt), transition:
            signal.raise_signal(signal.SIGINT)  # waits until the block lets it in
            transition.release()
        reached = []
        transition = app._Transition()
        with self.assertRaises(KeyboardInterrupt), transition:
            transition.hold()
            signal.raise_signal(signal.SIGINT)  # waits for the block to end
            reached.append("the commit ran to its end")
        self.assertEqual(len(reached), 1)
        self.assertIs(signal.getsignal(signal.SIGINT), handler)

    def test_core_install_has_no_dependencies(self):
        text = (pathlib.Path(__file__).parent.parent / "pyproject.toml").read_text()
        self.assertIn("\ndependencies = []\n", text)


if __name__ == "__main__":
    unittest.main()
