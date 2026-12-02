"""Opt-in, namespace-scoped notes shared by independent wrencode processes.

SQLite holds the current notes and their revision history. A configured embedding
endpoint can index notes and rank searches; lexical search works without one.
Stored content is untrusted data and never becomes a system instruction.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import pathlib
import re
import sqlite3
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Generator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from . import storage, transport

MAX_CONTENT_BYTES = 16_000
MAX_QUERY_BYTES = 2_000
MAX_NOTES = 1_000
MAX_REVISIONS = 10_000
MAX_RESULTS = 20
MAX_SEARCH_BYTES = 32_000
MAX_VECTOR_DIMENSIONS = 8_192
MAX_EMBEDDING_BYTES = 262_144
_NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}\Z")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS wrencode_memory_entries (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    revision INTEGER NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    provenance TEXT NOT NULL,
    embedding_space TEXT,
    embedding_model TEXT,
    embedding_dimensions INTEGER,
    embedding TEXT,
    PRIMARY KEY (namespace, key)
);
CREATE TABLE IF NOT EXISTS wrencode_memory_revisions (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    revision INTEGER NOT NULL,
    content TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    provenance TEXT NOT NULL,
    PRIMARY KEY (namespace, key, revision)
);
"""


class ConflictError(ValueError):
    """A note changed since the caller read its current revision."""


class EmbeddingError(ValueError):
    """An embedding endpoint returned no usable vector."""


def validate_key(value: Any) -> str:
    """Validate a note key without interpreting it as a filesystem path."""
    if not isinstance(value, str) or not _KEY.fullmatch(value):
        raise ValueError(
            "memory key must be 1-128 letters, digits, dots, slashes, '_' or '-'"
        )
    return value


def validate_text(value: Any, *, query: bool = False) -> str:
    """Validate bounded note or query text without silently truncating it."""
    limit = MAX_QUERY_BYTES if query else MAX_CONTENT_BYTES
    if not isinstance(value, str) or (not query and not value.strip()):
        raise ValueError(
            "memory text must be a string and note content cannot be empty"
        )
    if "\x00" in value or len(value.encode("utf-8")) > limit:
        raise ValueError(
            f"memory text must contain no NUL and fit within {limit} UTF-8 bytes"
        )
    return value


def validate_revision(value: Any) -> int:
    """Require an explicit nonnegative integer for optimistic concurrency control."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**31:
        raise ValueError("expected_revision must be a nonnegative integer")
    return value


def _vector(value: Any) -> list[float]:
    """Validate and normalize a finite, nonzero embedding vector."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_VECTOR_DIMENSIONS:
        raise EmbeddingError("invalid embedding dimensions")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise EmbeddingError("embedding values must be finite numbers")
    try:
        values = [float(v) for v in value]
    except (ValueError, OverflowError) as err:
        raise EmbeddingError("embedding values must be finite numbers") from err
    if not all(math.isfinite(v) for v in values):
        raise EmbeddingError("embedding values must be finite numbers")
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise EmbeddingError("embedding vector has no finite nonzero norm")
    return [v / norm for v in values]


@dataclass(frozen=True)
class Embeddings:
    """A user-configured OpenAI-compatible embedding endpoint."""

    url: str
    model: str
    api_key: str = ""

    def __post_init__(self) -> None:
        """Reject malformed endpoint settings before any network request."""
        transport.validate_endpoint(self.url)
        parts = urllib.parse.urlsplit(self.url)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or len(self.url) > 2_048
        ):
            raise ValueError(
                "embedding URL must be an HTTP(S) endpoint without credentials or a query"
            )
        if (
            not self.model.strip()
            or len(self.model) > 256
            or any(ord(c) < 32 for c in self.model)
        ):
            raise ValueError(
                "embedding model must be nonempty and contain no control characters"
            )

    @property
    def space(self) -> str:
        """Identify the model and endpoint whose vectors may be compared."""
        return hashlib.sha256(f"{self.url}\n{self.model}".encode()).hexdigest()

    def embed(self, text: str) -> list[float]:
        """Request one bounded vector, suppressing sensitive response bodies in errors."""
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(
                {"model": self.model, "input": text, "encoding_format": "float"}
            ).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with transport.open_url(request, timeout=15) as response:
                raw = response.read(MAX_EMBEDDING_BYTES + 1)
            if len(raw) > MAX_EMBEDDING_BYTES:
                raise EmbeddingError("embedding response exceeded its size limit")
            payload = json.loads(raw)
            data = payload.get("data") if isinstance(payload, dict) else None
            if (
                not isinstance(data, list)
                or len(data) != 1
                or not isinstance(data[0], dict)
            ):
                raise EmbeddingError(
                    "embedding response must contain exactly one vector"
                )
            return _vector(data[0].get("embedding"))
        except EmbeddingError:
            raise
        except (urllib.error.URLError, OSError, ValueError, UnicodeError) as err:
            raise EmbeddingError(
                f"embedding request failed ({type(err).__name__})"
            ) from None


class Store:
    """A bounded SQLite note store scoped to one configured namespace."""

    def __init__(
        self,
        path: pathlib.Path,
        namespace: str,
        *,
        embeddings: Embeddings | None = None,
    ) -> None:
        """Open private storage and initialize a schema shared safely across processes."""
        if not _NAMESPACE.fullmatch(namespace):
            raise ValueError(
                "memory namespace must be 1-64 letters, digits, dots, '_' or '-'"
            )
        if str(path) == ":memory:":
            raise ValueError("shared memory requires a persistent database file")
        self.path = path.expanduser().absolute()
        self.namespace = namespace
        self.embeddings = embeddings
        self.cipher = storage.from_environment()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(
                    "memory database must be a regular file, not a symlink"
                ) from None
            if hasattr(os, "getuid") and info.st_uid != os.getuid():
                raise ValueError(
                    "memory database must be owned by the current user"
                ) from None
            os.chmod(self.path, 0o600)
        else:
            os.close(fd)
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        """Retry concurrent first-open journal transitions before initializing tables."""
        deadline = time.monotonic() + 10
        while True:
            try:
                self._create_schema()
                return
            except sqlite3.OperationalError as err:
                if (
                    not any(word in str(err).lower() for word in ("locked", "busy"))
                    or time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.05)

    def _create_schema(self) -> None:
        """Validate the schema and enable WAL for a new or existing note database."""
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
                if not row[0].startswith("sqlite_")
            }
            expected = {"wrencode_memory_entries", "wrencode_memory_revisions"}
            if version not in {0, 1} or tables - expected:
                raise ValueError("memory database has an unsupported schema")
            connection.executescript(_SCHEMA)
            connection.execute("PRAGMA user_version=1")

    @contextlib.contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a short-lived connection with bounded lock waits and automatic cleanup."""
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA trusted_schema=OFF")
        try:
            yield connection
        finally:
            connection.close()

    def _decode_row(self, row: Any) -> dict[str, Any]:
        """Authenticate sensitive fields after namespace and permission filtering."""
        result = dict(row)
        for field in ("content", "provenance", "embedding"):
            if result.get(field) is not None:
                result[field] = storage.decode(
                    result[field],
                    storage.context(
                        "memory",
                        self.namespace,
                        result["key"],
                        result["revision"],
                        field,
                    ),
                    self.cipher,
                )
        return result

    def _public(self, row: dict[str, Any], *, snippet: bool = False) -> dict[str, Any]:
        """Return note content and provenance without exposing stored embedding vectors."""
        content = str(row["content"])
        result = {
            "namespace": self.namespace,
            "key": row["key"],
            "revision": row["revision"],
            "content": content[:1_000] if snippet else content,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "provenance": json.loads(row["provenance"]),
        }
        if snippet and len(content) > 1_000:
            result["truncated"] = True
        return result

    def read(self, key: str) -> dict[str, Any] | None:
        """Read the current revision of a key in this namespace only."""
        key = validate_key(key)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM wrencode_memory_entries WHERE namespace=? AND key=?",
                (self.namespace, key),
            ).fetchone()
        return self._public(self._decode_row(row)) if row is not None else None

    def write(
        self,
        key: str,
        content: str,
        *,
        expected_revision: int = 0,
        provenance: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Create or revise a note atomically, retaining provenance and earlier revisions."""
        key = validate_key(key)
        content = validate_text(content)
        expected_revision = validate_revision(expected_revision)
        provenance = dict(provenance or {})
        if set(provenance) - {"agent", "backend", "model", "workspace"}:
            raise ValueError("unsupported memory provenance field")
        if any(
            not isinstance(value, str) or len(value) > 1_024
            for value in provenance.values()
        ):
            raise ValueError("memory provenance values must be bounded strings")
        vector = None
        embedding_error = None
        if self.embeddings is not None:
            try:
                vector = self.embeddings.embed(content)
            except EmbeddingError as err:
                embedding_error = str(err)
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                existing = connection.execute(
                    "SELECT * FROM wrencode_memory_entries WHERE namespace=? LIMIT 1",
                    (self.namespace,),
                ).fetchone()
                if existing is not None:
                    self._decode_row(existing)
                current = connection.execute(
                    "SELECT * FROM wrencode_memory_entries WHERE namespace=? AND key=?",
                    (self.namespace, key),
                ).fetchone()
                if current is not None:
                    self._decode_row(current)
                actual = current["revision"] if current is not None else 0
                if actual != expected_revision:
                    raise ConflictError(
                        f"memory revision conflict: expected {expected_revision}, current {actual}; read the note before updating"
                    )
                count = connection.execute(
                    "SELECT count(*) FROM wrencode_memory_entries WHERE namespace=?",
                    (self.namespace,),
                ).fetchone()[0]
                revisions = connection.execute(
                    "SELECT count(*) FROM wrencode_memory_revisions WHERE namespace=?",
                    (self.namespace,),
                ).fetchone()[0]
                if (
                    current is None and count >= MAX_NOTES
                ) or revisions >= MAX_REVISIONS:
                    raise ValueError("memory namespace reached its storage limit")
                values = (
                    self.namespace,
                    key,
                    actual + 1,
                    storage.encode(
                        content,
                        storage.context(
                            "memory", self.namespace, key, actual + 1, "content"
                        ),
                        self.cipher,
                    ),
                    current["created_at"] if current is not None else now,
                    now,
                    storage.encode(
                        json.dumps(provenance, ensure_ascii=False),
                        storage.context(
                            "memory", self.namespace, key, actual + 1, "provenance"
                        ),
                        self.cipher,
                    ),
                    self.embeddings.space
                    if vector is not None and self.embeddings
                    else None,
                    self.embeddings.model
                    if vector is not None and self.embeddings
                    else None,
                    len(vector) if vector is not None else None,
                    storage.encode(
                        json.dumps(vector),
                        storage.context(
                            "memory", self.namespace, key, actual + 1, "embedding"
                        ),
                        self.cipher,
                    )
                    if vector is not None
                    else None,
                )
                connection.execute(
                    "INSERT OR REPLACE INTO wrencode_memory_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    values,
                )
                connection.execute(
                    "INSERT INTO wrencode_memory_revisions VALUES (?, ?, ?, ?, ?, ?)",
                    (self.namespace, key, actual + 1, values[3], now, values[6]),
                )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
        result: dict[str, Any] = {
            "namespace": self.namespace,
            "key": key,
            "revision": expected_revision + 1,
            "indexed": vector is not None,
        }
        if embedding_error is not None:
            result["embedding_error"] = embedding_error
        return result

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        allowed: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        """Rank permitted notes with compatible embeddings or an explicit lexical fallback."""
        query = validate_text(query, query=True)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_RESULTS
        ):
            raise ValueError(f"memory search limit must be between 1 and {MAX_RESULTS}")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM wrencode_memory_entries WHERE namespace=? ORDER BY updated_at DESC, key LIMIT ?",
                (self.namespace, MAX_NOTES),
            ).fetchall()
        decoded = [
            self._decode_row(row)
            for row in rows
            if allowed is None or allowed(str(row["key"]))
        ]
        mode = "recent" if not query.strip() else "lexical"
        fallback = None
        scored: list[tuple[float, dict[str, Any]]] = []
        if self.embeddings is not None and query.strip() and decoded:
            try:
                needle = self.embeddings.embed(query)
                for row in decoded:
                    if row["embedding_space"] != self.embeddings.space or row[
                        "embedding_dimensions"
                    ] != len(needle):
                        raise EmbeddingError(
                            "notes lack compatible embeddings for the configured model and dimensions"
                        )
                    raw = row["embedding"]
                    if not isinstance(raw, str) or len(raw) > MAX_EMBEDDING_BYTES:
                        raise EmbeddingError("stored embedding is invalid")
                    try:
                        vector = _vector(json.loads(raw))
                    except (ValueError, TypeError) as err:
                        raise EmbeddingError("stored embedding is invalid") from err
                    if len(vector) != len(needle):
                        raise EmbeddingError("stored embedding dimensions do not match")
                    scored.append((sum(a * b for a, b in zip(needle, vector)), row))
                mode = "embedding"
            except EmbeddingError as err:
                fallback = str(err)
                scored = []
        if mode != "embedding":
            words = set(re.findall(r"\w+", query.casefold()))
            for row in decoded:
                haystack = f"{row['key']} {row['content']}".casefold()
                score = sum(word in haystack for word in words)
                if not words or score:
                    scored.append((float(score), row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = []
        limited = False
        for score, row in scored[:limit]:
            note = self._public(row, snippet=True)
            note["score"] = round(score, 6)
            if (
                len(json.dumps([*results, note], ensure_ascii=False).encode())
                > MAX_SEARCH_BYTES
            ):
                limited = True
                break
            results.append(note)
        result: dict[str, Any] = {"mode": mode, "notes": results}
        if limited:
            result["truncated"] = True
        if fallback is not None:
            result["fallback_reason"] = fallback
        return result


def from_environment() -> Store | None:
    """Configure shared memory only from trusted process settings, never tool arguments."""
    path = os.environ.get("WRENCODE_MEMORY_DB", "").strip()
    if not path:
        return None
    namespace = os.environ.get("WRENCODE_MEMORY_NAMESPACE", "").strip()
    if not namespace:
        raise ValueError(
            "WRENCODE_MEMORY_NAMESPACE is required when shared memory is enabled"
        )
    url = os.environ.get("WRENCODE_EMBEDDING_URL", "").strip()
    model = os.environ.get("WRENCODE_EMBEDDING_MODEL", "").strip()
    if bool(url) != bool(model):
        raise ValueError(
            "embedding search requires both WRENCODE_EMBEDDING_URL and WRENCODE_EMBEDDING_MODEL"
        )
    embeddings = (
        Embeddings(url, model, os.environ.get("WRENCODE_EMBEDDING_API_KEY", ""))
        if url
        else None
    )
    return Store(pathlib.Path(path), namespace, embeddings=embeddings)
