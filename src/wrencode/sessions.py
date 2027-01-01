"""Per-project conversations kept as plain files, with no extra to install.

Each workspace (a project folder, plus the connection when one is selected)
gets its own directory under the configuration directory, and each
conversation in it is one numbered file in the same format as history.json.
Nothing here is shared between workspaces, so a conversation started in one
project is never loaded in another.

The directory name is a hash of the workspace; `workspace.json` beside the
conversations names it in clear text. Titles, counts and search read the
conversation files themselves, so with storage encryption nothing about their
content is written outside them.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import pathlib
import sys
from collections.abc import Generator
from typing import Any

from . import backends, storage


@contextlib.contextmanager
def _locked(directory: pathlib.Path) -> Generator[None, None, None]:
    """Hold one workspace's lock across processes while a session is written."""
    with (directory / ".lock").open("a+") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(
                    handle.fileno(), msvcrt.LK_LOCK, 1
                )  # gives up after ~10 s
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:
            raise storage.StorageError(
                "could not lock this project's sessions, so the conversation was "
                "not saved; another wrencode may be saving, try again"
            ) from None
        try:
            yield
        finally:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def _digest(messages: list[dict[str, Any]]) -> str:
    """Identify a conversation's content, to tell whether it changed in memory."""
    return hashlib.sha256(
        json.dumps(messages, sort_keys=True, default=str).encode()
    ).hexdigest()


def _revision(path: pathlib.Path) -> str | None:
    """Identify a session file's exact contents; None when it does not exist."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _describe(workspace: str) -> dict[str, str]:
    """Say in clear text which folder and connection a workspace key stands for."""
    try:
        folder, connection = json.loads(workspace)
        return {"folder": str(folder), "connection": str(connection)}
    except (ValueError, TypeError):
        return {"workspace": workspace}


class FileStore:
    """Sessions for the interactive loop, with the calls the Postgres store answers."""

    files = True  # load and save need the workspace: ids are per workspace
    mirror = None

    def __init__(self) -> None:
        """Remember what each session held when this process last read or wrote it."""
        # One entry per session: the file's revision and the conversation's
        # digest at that moment. They are only ever replaced together, in one
        # assignment made after everything that can fail or be interrupted, so
        # no interruption leaves a revision that belongs to other messages.
        self._baseline: dict[tuple[str, int], tuple[str | None, str]] = {}

    @property
    def root(self) -> pathlib.Path:
        """Keep every workspace's conversations under the configuration directory."""
        return backends.CONFIG_DIR / "sessions"

    def directory(self, workspace: str) -> pathlib.Path:
        """Return the directory holding one workspace's conversations."""
        return self.root / hashlib.sha256(workspace.encode()).hexdigest()[:32]

    def _path(self, workspace: str, session_id: int) -> pathlib.Path:
        """Return one conversation's file."""
        return self.directory(workspace) / f"{int(session_id)}.json"

    def _ids(self, workspace: str) -> list[int]:
        """List a workspace's session ids, most recently saved first."""
        found = []
        try:
            entries = list(self.directory(workspace).iterdir())
        except OSError:
            return []
        for entry in entries:
            if entry.suffix == ".json" and entry.stem.isdigit():
                try:
                    found.append((entry.stat().st_mtime_ns, int(entry.stem)))
                except OSError:
                    continue
        return [session_id for _, session_id in sorted(found, reverse=True)]

    def _unused(self, workspace: str) -> int:
        """Return a number no session file has, or raise when that cannot be known.

        Unlike `_ids`, a directory that cannot be read is an error here: a
        partial listing would name a number that is already someone's session.
        """
        directory = self.directory(workspace)
        taken = [
            int(entry.stem)
            for entry in directory.iterdir()
            if entry.suffix == ".json" and entry.stem.isdigit()
        ]
        session_id = max(taken, default=0) + 1
        while (directory / f"{session_id}.json").exists():
            session_id += 1
        return session_id

    def latest_session(self, workspace: str) -> int | None:
        """Return the most recently saved session for a workspace."""
        ids = self._ids(workspace)
        return ids[0] if ids else None

    def next_number(self, workspace: str) -> int:
        """Name the next session number without recording anything about it."""
        return max(self._ids(workspace), default=0) + 1

    @staticmethod
    def baseline(
        messages: list[dict[str, Any]], revision: str | None
    ) -> tuple[str | None, str]:
        """Describe a session as read, for `rebase` to record when it is taken up."""
        return (revision, _digest(messages))

    def rebase(
        self, session_id: int, workspace: str, entry: tuple[str | None, str]
    ) -> None:
        """Record what a session held when its messages became the open ones."""
        self._baseline[workspace, session_id] = entry

    def new_session(self, workspace: str, backend: str, model: str) -> int:
        """Return the next session number. Its file appears with its first message."""
        session_id = self.next_number(workspace)
        self.rebase(session_id, workspace, self.baseline([], None))
        return session_id

    def read(
        self, session_id: int, workspace: str
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Read one conversation and the revision it was read at, changing nothing.

        What this store believes about the session moves only in `adopt`, once
        the caller has the messages in hand. A read that fails part way, or a
        caller that then keeps its earlier view, leaves the earlier baseline,
        so its next save still sees that the file is no longer what it knew.
        """
        path = self._path(workspace, session_id)
        while True:
            revision = _revision(path)
            messages = storage.load_messages(path)
            if _revision(path) == revision:  # not replaced between the two reads
                return messages, revision

    def adopt(
        self,
        session_id: int,
        workspace: str,
        messages: list[dict[str, Any]],
        revision: str | None,
    ) -> None:
        """Take these messages, read at this revision, as the session's baseline."""
        self.rebase(session_id, workspace, self.baseline(messages, revision))

    def load(self, session_id: int, workspace: str) -> list[dict[str, Any]]:
        """Read one conversation and adopt it; one not saved yet is empty."""
        messages, revision = self.read(session_id, workspace)
        self.adopt(session_id, workspace, messages, revision)
        return messages

    def save(
        self, session_id: int, messages: list[dict[str, Any]], workspace: str
    ) -> int:
        """Write a snapshot and return the session it went to.

        Nothing is written for a conversation that has not changed since this
        process loaded or saved it, so leaving an untouched session never puts
        an old copy in front of newer work.

        The snapshot goes to another, new session when the file is no longer
        what this process last read or wrote: a second wrencode took the number
        or saved the same conversation meanwhile. Neither side's messages are
        replaced. If a free number cannot be established, the save fails.
        """
        key = (workspace, session_id)
        content = _digest(messages)
        known = self._baseline.get(key)
        if known is not None and known[1] == content:
            return session_id
        path = self._path(workspace, session_id)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with _locked(path.parent):
            about = path.parent / "workspace.json"
            if not about.exists():
                about.write_text(json.dumps(_describe(workspace)))
            if known is not None and known[0] != _revision(path):
                if not messages:
                    return session_id  # nothing of ours to keep
                try:
                    session_id = self._unused(workspace)
                except OSError as err:
                    raise storage.StorageError(
                        "another wrencode changed this session and a new one could "
                        f"not be numbered ({err}); the conversation was not saved"
                    ) from None
                path = self._path(workspace, session_id)
                if path.exists():  # never write over a session that is in use
                    raise storage.StorageError(
                        f"session #{session_id} appeared while saving; try again"
                    )
            storage.save_messages(path, messages)
            written = _revision(path)
            self._baseline[workspace, session_id] = (written, content)
        return session_id

    def sessions(self, workspace: str, limit: int = 10) -> list[dict[str, Any]]:
        """List a workspace's conversations that hold at least one message."""
        rows: list[dict[str, Any]] = []
        for session_id in self._ids(workspace):
            if len(rows) >= limit:
                break
            path = self._path(workspace, session_id)
            messages = storage.load_messages(path)
            if not messages:
                continue
            title = next(
                (
                    backends.flatten_content(m.get("content") or "")
                    for m in messages
                    if m.get("role") == "user"
                ),
                "",
            )
            rows.append(
                {
                    "id": session_id,
                    "title": " ".join(title.split())[:80],
                    "model": "",
                    "updated_at": datetime.datetime.fromtimestamp(
                        path.stat().st_mtime, tz=datetime.timezone.utc
                    ).astimezone(),
                    "chats": sum(1 for m in messages if m.get("role") == "user"),
                }
            )
        return rows

    def search(
        self, workspace: str, query: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Find messages holding every word of the query, newest session first."""
        words = query.lower().split()
        hits: list[dict[str, Any]] = []
        if not words:
            return hits
        for session_id in self._ids(workspace):
            for message in reversed(self.load(session_id, workspace)):
                text = backends.flatten_content(message.get("content") or "")
                if all(word in text.lower() for word in words):
                    hits.append(
                        {
                            "session_id": session_id,
                            "role": message.get("role", ""),
                            "text": text[:160],
                        }
                    )
                    if len(hits) >= limit:
                        return hits
        return hits

    def close(self) -> None:
        """Nothing is held open between calls."""
