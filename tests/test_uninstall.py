"""Uninstall asks before it deletes anything."""

from __future__ import annotations

import io
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from wrencode import app, backends, configure, ui

from .support import strip_ansi


class Uninstall(unittest.TestCase):
    """Both spellings, with a settings folder that exists only for the test."""

    def setUp(self):
        """Fill a temporary settings folder with one of each kind of thing."""
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.folder = pathlib.Path(home.name).resolve() / ".wrencode"
        (self.folder / "sessions" / "project").mkdir(parents=True)
        (self.folder / "auth").mkdir()
        (self.folder / "config.json").write_text('{"api_key": "sk-fake"}')
        (self.folder / "auth" / "default.json").write_text("{}")
        (self.folder / "sessions" / "project" / "one.json").write_text("{}")
        (self.folder / "sessions" / "project" / "two.json").write_text("{}")
        (self.folder / "prices.json").write_text("{}")
        patch = mock.patch.object(backends, "CONFIG_DIR", self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def run_it(self, spelling, answer, terminal=True):
        """Run one spelling with one answer; return (output, exit status, asked)."""
        status = 0
        with (
            mock.patch.object(sys, "argv", ["wrencode", spelling]),
            mock.patch.object(sys.stdin, "isatty", return_value=terminal),
            mock.patch.object(sys.stdout, "isatty", return_value=terminal, create=True),
            mock.patch.object(ui, "ask_line", return_value=answer) as ask,
            mock.patch.object(configure, "_discard_typed_ahead") as self.discarded,
            redirect_stdout(io.StringIO()) as out,
        ):
            out.isatty = lambda: terminal
            try:
                app.main()
            except SystemExit as stop:
                status = stop.code or 0
        return strip_ansi(out.getvalue()), status, ask.call_count

    def kept(self) -> list[str]:
        """List every file still in the settings folder."""
        return sorted(
            str(f.relative_to(self.folder))
            for f in self.folder.rglob("*")
            if f.is_file()
        )

    def test_it_names_what_is_there_and_deletes_only_on_a_plain_yes(self):
        everything = self.kept()
        for spelling in ("uninstall", "--uninstall"):
            for answer in ("", "n", "no", "maybe", "yep", " ", None):  # None: Escape
                with self.subTest(spelling=spelling, answer=answer):
                    out, status, asked = self.run_it(spelling, answer)
                    self.assertEqual(asked, 1)
                    self.discarded.assert_called_once_with()  # before the question
                    self.assertEqual(self.kept(), everything)
                    self.assertIn("Nothing was deleted.", out)
                    self.assertEqual(status, 0)
        self.assertIn(f"This deletes {self.folder} and everything in it:", out)
        for kind in (
            "settings and any saved API key",
            "sign-ins and connections",
            "- conversations",
            "everything else kept there (1 more)",
            "It cannot be undone.",
        ):
            self.assertIn(kind, out)
        self.assertNotIn("sk-fake", out)
        self.assertIn("To remove the program itself:", out)  # still said

    def test_yes_deletes_for_both_spellings(self):
        for spelling, answer in (("uninstall", "y"), ("--uninstall", "YES")):
            with self.subTest(spelling=spelling):
                self.setUp()
                out, status, asked = self.run_it(spelling, answer)
                self.assertEqual((asked, status), (1, 0))
                self.assertFalse(self.folder.exists())
                self.assertIn("Removed saved config", out)

    def test_with_no_terminal_nothing_is_asked_or_deleted(self):
        everything = self.kept()
        for spelling in ("uninstall", "--uninstall"):
            with self.subTest(spelling=spelling):
                out, status, asked = self.run_it(spelling, "y", terminal=False)
                self.assertEqual(asked, 0)
                self.assertEqual(self.kept(), everything)
                self.assertEqual(status, 1)
                self.assertIn(
                    "Nothing was deleted: there is no terminal to ask in.", out
                )
                self.assertIn("- conversations", out)  # still says what is there

    def test_an_interrupt_at_the_question_deletes_nothing(self):
        everything = self.kept()
        with (
            mock.patch.object(sys.stdin, "isatty", return_value=True),
            mock.patch.object(configure, "_discard_typed_ahead"),
            mock.patch("builtins.input", side_effect=KeyboardInterrupt),
            redirect_stdout(io.StringIO()) as out,
        ):
            out.isatty = lambda: True
            configure.uninstall()
        self.assertEqual(self.kept(), everything)
        self.assertIn("Nothing was deleted.", strip_ansi(out.getvalue()))

    def test_the_list_says_what_each_thing_is(self):
        elsewhere = self.folder.parent / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "kept.json").write_text("{}")
        import shutil

        shutil.rmtree(self.folder / "sessions")
        (self.folder / "sessions").symlink_to(elsewhere)
        (self.folder / "agent_sdk_sessions.json").write_text("{}")
        out, _, _ = self.run_it("uninstall", "n")
        self.assertNotIn("- conversations", out)  # the linked ones are not deleted
        self.assertIn("links to files kept elsewhere: sessions (only the links", out)
        self.assertIn("- references to Agent SDK sessions", out)
        (self.folder / "history.json").write_text("[]")  # older conversations
        out, _, _ = self.run_it("uninstall", "y")
        self.assertIn("- conversations", out)
        self.assertFalse(self.folder.exists())
        self.assertEqual([f.name for f in elsewhere.iterdir()], ["kept.json"])

    def test_a_folder_that_changed_after_it_was_listed_is_not_deleted(self):
        real = self.folder.parent / "real"
        other = self.folder.parent / "other"
        real.mkdir()
        other.mkdir()
        self.folder.rename(real / ".wrencode")
        (other / ".wrencode").mkdir()
        (other / ".wrencode" / "precious.txt").write_text("keep")
        parent = self.folder.parent / "parent"
        parent.symlink_to(real)

        def answer(*a, **how):
            """Point the parent somewhere else while the question is open; say yes."""
            parent.unlink()
            parent.symlink_to(other)
            return "y"

        with (
            mock.patch.object(backends, "CONFIG_DIR", parent / ".wrencode"),
            mock.patch.object(sys.stdin, "isatty", return_value=True),
            mock.patch.object(ui, "ask_line", answer),
            mock.patch.object(configure, "_discard_typed_ahead"),
            redirect_stdout(io.StringIO()) as out,
            self.assertRaises(SystemExit) as stop,
        ):
            out.isatty = lambda: True
            configure.uninstall()
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("Nothing was deleted", strip_ansi(out.getvalue()))
        self.assertTrue((other / ".wrencode" / "precious.txt").exists())
        self.assertTrue((real / ".wrencode" / "config.json").exists())

    def test_a_linked_settings_folder_is_deleted_with_its_link(self):
        link = self.folder.parent / "link"
        link.symlink_to(self.folder)
        with mock.patch.object(backends, "CONFIG_DIR", link):
            out, status, _ = self.run_it("uninstall", "y")
        self.assertEqual(status, 0)
        self.assertIn(f"This deletes {self.folder} and everything in it:", out)
        self.assertFalse(self.folder.exists())
        self.assertFalse(link.is_symlink())

    def test_a_deletion_that_stops_part_way_says_so_and_fails(self):
        import shutil

        def partly(folder):
            """Remove one file, then fail as a protected folder would."""
            (pathlib.Path(folder) / "config.json").unlink()
            raise PermissionError(13, "Permission denied", str(folder))

        with mock.patch.object(shutil, "rmtree", partly):
            out, status, _ = self.run_it("uninstall", "y")
        self.assertEqual(status, 1)
        self.assertIn("The deletion did not finish: Permission denied.", out)
        self.assertIn("Some files are already gone", out)
        self.assertNotIn("Removed saved config", out)

    @unittest.skipIf(sys.platform == "win32", "needs a pseudo-terminal")
    def test_in_a_real_terminal_yes_typed_ahead_deletes_nothing(self):
        import os
        import pty
        import select
        import subprocess

        src = pathlib.Path(configure.__file__).resolve().parents[1]
        for typed_ahead, answer, gone in (
            (b"yes\r", b"\x1b", False),  # typed before the question; then Escape
            (b"yes\r", b"y\r", True),  # the same, then a yes on sight
        ):
            with self.subTest(answer=answer):
                self.setUp()
                master, slave = pty.openpty()
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import sys; from wrencode import app; "
                            "sys.argv[1:] = ['uninstall']; app.main()"
                        ),
                    ],
                    stdin=slave,
                    stdout=slave,
                    stderr=slave,
                    close_fds=True,
                    env={
                        **os.environ,
                        "HOME": str(self.folder.parent),
                        "PYTHONPATH": str(src),
                        "WRENCODE_THEME": "dark",
                    },
                )
                os.close(slave)
                os.write(master, typed_ahead)
                seen = b""
                asked = False
                try:
                    # The screen is read throughout, as a terminal would.
                    while child.poll() is None:
                        if not select.select([master], [], [], 20)[0]:
                            self.fail(f"no answer from the program: {seen!r}")
                        try:
                            seen += os.read(master, 4096)
                        except OSError:
                            break  # the program closed its side
                        if not asked and b"Delete all of this?" in seen:
                            asked = True
                            self.assertTrue(self.folder.exists())  # nothing gone yet
                            os.write(master, answer)
                    self.assertTrue(asked, seen)
                    self.assertEqual(child.wait(timeout=20), 0)
                finally:
                    child.kill()
                    child.wait()
                    os.close(master)
                self.assertEqual(self.folder.exists(), not gone)

    def test_nothing_saved_asks_nothing(self):
        import shutil

        shutil.rmtree(self.folder)
        out, status, asked = self.run_it("uninstall", "y")
        self.assertEqual((asked, status), (0, 0))
        self.assertIn("No saved config at", out)

    def test_a_keyring_reference_is_mentioned(self):
        (self.folder / "keyrefs").mkdir()
        out, _, _ = self.run_it("uninstall", "n")
        self.assertIn("Keys kept in the system keyring are not removed.", out)


if __name__ == "__main__":
    unittest.main()
