"""Uninstall asks for the word delete before it deletes anything."""

from __future__ import annotations

import io
import os
import pathlib
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from wrencode import app, backends, configure

from .support import strip_ansi

ESC = "\x1b"


class Uninstall(unittest.TestCase):
    """Both spellings, with a settings folder that exists only for the test."""

    def setUp(self):
        """Fill a temporary settings folder with one of each kind of thing."""
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = pathlib.Path(home.name).resolve()
        self.folder = self.home / ".wrencode"
        (self.folder / "sessions" / "project").mkdir(parents=True)
        (self.folder / "auth").mkdir()
        (self.folder / "config.json").write_text('{"api_key": "sk-fake"}')
        (self.folder / "auth" / "default.json").write_text("{}")
        (self.folder / "sessions" / "project" / "one.json").write_text("{}")
        (self.folder / "prices.json").write_text("{}")
        patch = mock.patch.object(backends, "CONFIG_DIR", self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def run_it(self, spelling, line, terminal=True):
        """Run one spelling with one typed line; return (output, exit status)."""
        status = 0
        typed = mock.Mock(isatty=lambda: terminal)
        typed.fileno.side_effect = ValueError  # nothing to discard from
        typed.readline.side_effect = (
            line if callable(line) else lambda: line  # a line, or what happens
        )
        with (
            mock.patch.object(sys, "argv", ["wrencode", spelling]),
            mock.patch.object(sys, "stdin", typed),
            redirect_stdout(io.StringIO()) as out,
        ):
            out.isatty = lambda: terminal
            try:
                app.main()
            except SystemExit as stop:
                status = stop.code or 0
        self.asked = typed.readline.call_count
        return strip_ansi(out.getvalue()), status

    def kept(self) -> list[str]:
        """List every file still in the settings folder."""
        return sorted(
            str(f.relative_to(self.folder))
            for f in self.folder.rglob("*")
            if f.is_file()
        )

    def test_only_the_word_delete_deletes(self):
        everything = self.kept()
        lines = ("\n", "y\n", "yes\n", "n\n", "delet\n", "delete it\n", "deleted\n")
        odd = (f"delete{ESC}\n", f"{ESC}delete\n", "de\tlete\n", f"y{ESC}n\n", "")
        for spelling in ("uninstall", "--uninstall"):
            for line in (*lines, *odd):
                with self.subTest(spelling=spelling, line=line):
                    out, status = self.run_it(spelling, line)
                    self.assertEqual((self.asked, status), (1, 0))
                    self.assertEqual(self.kept(), everything)
                    self.assertIn("Nothing was deleted.", out)
        self.assertIn(f"This deletes {self.folder} and everything in it:", out)
        for said in (
            "- settings and any saved API key",
            "- sign-ins and connections",
            "- conversations",
            "- everything else kept there (1 more)",
            "It cannot be undone.",
            "Type delete to delete all of this, or press Enter to keep it: ",
            "To remove the program itself:",
        ):
            self.assertIn(said, out)
        self.assertNotIn("sk-fake", out)
        for spelling, line in (
            ("uninstall", "delete\n"),
            ("--uninstall", " DELETE \n"),
        ):
            with self.subTest(spelling=spelling, line=line):
                self.setUp()
                out, status = self.run_it(spelling, line)
                self.assertEqual(status, 0)
                self.assertFalse(self.folder.exists())
                self.assertIn("Removed saved config", out)

    def test_with_no_terminal_nothing_is_asked_or_deleted(self):
        everything = self.kept()
        for spelling in ("uninstall", "--uninstall"):
            with self.subTest(spelling=spelling):
                out, status = self.run_it(spelling, "delete\n", terminal=False)
                self.assertEqual((self.asked, status), (0, 1))
                self.assertEqual(self.kept(), everything)
                self.assertIn("Nothing was deleted: there is no terminal", out)
                self.assertIn("- conversations", out)  # still says what is there

    def test_an_interrupt_at_the_question_deletes_nothing(self):
        def interrupted():
            """Ctrl-C instead of an answer."""
            raise KeyboardInterrupt

        everything = self.kept()
        out, status = self.run_it("uninstall", interrupted)
        self.assertEqual(status, 0)
        self.assertEqual(self.kept(), everything)
        self.assertIn("Nothing was deleted.", out)

    def test_the_list_says_what_each_thing_is(self):
        (self.folder / "agent_sdk_sessions.json").write_text("{}")
        (self.folder / "keyrefs").mkdir()
        shutil.rmtree(self.folder / "sessions")
        (self.folder / "sessions").symlink_to(self.home)
        (self.folder / f"odd{ESC}[2Jname").symlink_to(self.folder / "config.json")
        out, _ = self.run_it("uninstall", "\n")
        self.assertNotIn("- conversations", out)  # a link is not called conversations
        self.assertIn("- links: odd", out)
        self.assertIn("sessions", out)
        self.assertNotIn(ESC, out)  # a name cannot draw on the terminal
        self.assertNotIn("not what they point to", out)  # no promise about targets
        self.assertIn("- references to Agent SDK sessions", out)
        self.assertIn("Keys kept in the system keyring are not removed.", out)
        (self.folder / "history.json").write_text("[]")  # older conversations
        self.assertIn("- conversations", self.run_it("uninstall", "\n")[0])

    def test_a_linked_settings_folder_is_left_alone(self):
        everything = self.kept()
        link = self.home / "link"
        link.symlink_to(self.folder)
        with mock.patch.object(backends, "CONFIG_DIR", link):
            out, status = self.run_it("uninstall", "delete\n")
        self.assertEqual((self.asked, status), (0, 1))
        self.assertIn(f"Nothing was deleted: {link} is a link to {self.folder}.", out)
        self.assertTrue(link.is_symlink())
        self.assertEqual(self.kept(), everything)
        link.unlink()
        link.symlink_to(self.home / "nowhere")  # one that leads nowhere, the same
        with mock.patch.object(backends, "CONFIG_DIR", link):
            out, status = self.run_it("uninstall", "delete\n")
        self.assertEqual((self.asked, status), (0, 1))
        self.assertTrue(link.is_symlink())

    def test_a_windows_junction_is_left_alone_like_a_link(self):
        everything = self.kept()
        lstat = os.lstat

        def junction(path, *a, **how):
            """Report the settings folder as Windows reports a directory junction."""
            real = lstat(path, *a, **how)
            if pathlib.Path(path) != self.folder:
                return real
            return mock.Mock(
                st_mode=real.st_mode,  # a directory: is_symlink() says no
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
            )

        with mock.patch.object(os, "lstat", junction):
            self.assertFalse(self.folder.is_symlink())
            out, status = self.run_it("uninstall", "delete\n")
        self.assertEqual((self.asked, status), (0, 1))
        self.assertIn(f"Nothing was deleted: {self.folder} is a link to", out)
        self.assertEqual(self.kept(), everything)

    def test_the_folder_is_removed_by_the_path_as_given(self):
        with mock.patch.object(shutil, "rmtree") as removed:
            self.run_it("uninstall", "delete\n")
        removed.assert_called_once_with(backends.CONFIG_DIR)  # rmtree checks it too

    def test_a_folder_that_changed_after_it_was_listed_is_not_deleted(self):
        real = self.home / "real"
        other = self.home / "other"
        real.mkdir()
        (other / ".wrencode").mkdir(parents=True)
        self.folder.rename(real / ".wrencode")
        (other / ".wrencode" / "precious.txt").write_text("keep")
        parent = self.home / "parent"
        parent.symlink_to(real)

        def answer():
            """Point the parent somewhere else while the question is open."""
            parent.unlink()
            parent.symlink_to(other)
            return "delete\n"

        with mock.patch.object(backends, "CONFIG_DIR", parent / ".wrencode"):
            out, status = self.run_it("uninstall", answer)
        self.assertEqual(status, 1)
        self.assertIn("Nothing was deleted", out)
        self.assertTrue((other / ".wrencode" / "precious.txt").exists())
        self.assertTrue((real / ".wrencode" / "config.json").exists())

    def test_a_deletion_that_fails_says_so_and_exits_nonzero(self):
        def partly(folder):
            """Remove one file, then fail as a protected folder would."""
            (pathlib.Path(folder) / "config.json").unlink()
            raise PermissionError(13, "Permission denied", str(folder))

        def not_at_all(folder):
            """Fail before anything is removed."""
            raise PermissionError(13, "Permission denied", str(folder))

        for failing in (partly, not_at_all):
            with self.subTest(failing=failing.__name__):
                with mock.patch.object(shutil, "rmtree", failing):
                    out, status = self.run_it("uninstall", "delete\n")
                self.assertEqual(status, 1)
                self.assertIn("The deletion did not finish: Permission denied.", out)
                self.assertIn("Some files may already be gone", out)
                self.assertNotIn("Removed saved config", out)

    def test_nothing_saved_asks_nothing(self):
        shutil.rmtree(self.folder)
        out, status = self.run_it("uninstall", "delete\n")
        self.assertEqual((self.asked, status), (0, 0))
        self.assertIn("No saved config at", out)

    @unittest.skipIf(sys.platform == "win32", "needs a pseudo-terminal")
    def test_in_a_real_terminal(self):
        import pty

        src = pathlib.Path(configure.__file__).resolve().parents[1]
        program = (
            "import sys; from wrencode import app; "
            "sys.argv[1:] = ['uninstall']; app.main()"
        )
        for typed_ahead, answer, gone in (
            (b"delete\r", b"\r", False),  # typed before the question, then Enter
            (b"yes\r", b"y\x1bn\r", False),  # a y, Escape and n sent together
            (b"", b"de\tlete\r", False),  # a Tab in the word
            (b"", b"\x1b\r", False),  # Escape
            (b"delete\r", b"delete\r", True),  # the word, given at the question
        ):
            with self.subTest(typed_ahead=typed_ahead, answer=answer):
                self.setUp()
                master, slave = pty.openpty()
                child = subprocess.Popen(
                    [sys.executable, "-c", program],
                    stdin=slave,
                    stdout=slave,
                    stderr=slave,
                    close_fds=True,
                    env={
                        **os.environ,
                        "HOME": str(self.home),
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
                        if not asked and b"press Enter to keep it" in seen:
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


if __name__ == "__main__":
    unittest.main()
