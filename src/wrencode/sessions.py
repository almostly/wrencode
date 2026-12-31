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

import datetime
import hashlib
import json
import pathlib
from typing import Any

from . import backends, storage


class FileStore:
    """Sessions for the interactive loop, with the calls the Postgres store answers."""

    files = True  # load and save need the workspace: ids are per workspace
    mirror = None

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

    def latest_session(self, workspace: str) -> int | None:
        """Return the most recently saved session for a workspace."""
        ids = self._ids(workspace)
        return ids[0] if ids else None

    def new_session(self, workspace: str, backend: str, model: str) -> int:
        """Return the next session number. Its file appears with its first message."""
        return max(self._ids(workspace), default=0) + 1

    def load(self, session_id: int, workspace: str) -> list[dict[str, Any]]:
        """Read one conversation; one not saved yet is empty."""
        return storage.load_messages(self._path(workspace, session_id))

    def save(
        self, session_id: int, messages: list[dict[str, Any]], workspace: str
    ) -> None:
        """Replace one conversation with a snapshot of its messages."""
        path = self._path(workspace, session_id)
        if not messages and not path.exists():
            return  # starting wrencode and leaving writes nothing
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.parent.mkdir(mode=0o700, exist_ok=True)
        about = path.parent / "workspace.json"
        if not about.exists():
            about.write_text(json.dumps({"workspace": workspace}))
        storage.save_messages(path, messages)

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
