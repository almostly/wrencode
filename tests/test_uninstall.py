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
        self.folder = pathlib.Path(home.name) / ".wrencode"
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
            for answer in ("", "n", "no", "maybe", "yep", " "):
                with self.subTest(spelling=spelling, answer=answer):
                    out, status, asked = self.run_it(spelling, answer)
                    self.assertEqual(asked, 1)
                    self.assertEqual(self.kept(), everything)
                    self.assertIn("Nothing was deleted.", out)
                    self.assertEqual(status, 0)
        self.assertIn(f"This deletes {self.folder} and everything in it:", out)
        for kind in (
            "settings and any saved API key",
            "sign-ins and connections",
            "conversations (2 files)",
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
                self.assertIn(
                    "conversations (2 files)", out
                )  # still says what is there

    def test_an_interrupt_at_the_question_deletes_nothing(self):
        everything = self.kept()
        with (
            mock.patch.object(sys.stdin, "isatty", return_value=True),
            mock.patch("builtins.input", side_effect=KeyboardInterrupt),
            redirect_stdout(io.StringIO()) as out,
        ):
            out.isatty = lambda: True
            configure.uninstall()
        self.assertEqual(self.kept(), everything)
        self.assertIn("Nothing was deleted.", strip_ansi(out.getvalue()))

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
