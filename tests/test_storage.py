"""Authenticated storage integrity and persistence boundaries."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock

from wrencode import app, history, memory, storage

try:
    import cryptography
except ImportError:
    cryptography = None


@unittest.skipIf(cryptography is None, "encryption extra not installed")
class TestEncryptedStorage(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = pathlib.Path(self.temporary.name)
        self.key = self.root / "key"
        self.key.write_bytes(base64.urlsafe_b64encode(os.urandom(32)))
        patch = mock.patch.dict(
            os.environ, {"WRENCODE_STORAGE_KEY_FILE": str(self.key)}
        )
        patch.start()
        self.addCleanup(patch.stop)
        self.cipher = storage.from_environment()

    def test_cipher_random_nonce_and_authenticated_context(self):
        first = self.cipher.seal("canary-secret", storage.context("a", "b"))
        second = self.cipher.seal("canary-secret", storage.context("a", "b"))
        self.assertNotEqual(first, second)
        self.assertNotIn("canary-secret", first)
        self.assertEqual(
            self.cipher.open(first, storage.context("a", "b")), "canary-secret"
        )
        with self.assertRaises(storage.StorageError):
            self.cipher.open(first, storage.context("a", "c"))
        encoded = bytearray(base64.urlsafe_b64decode(first[len(storage.PREFIX) :]))
        encoded[-1] ^= 1
        with self.assertRaises(storage.StorageError):
            self.cipher.open(
                storage.PREFIX + base64.urlsafe_b64encode(encoded).decode(),
                storage.context("a", "b"),
            )
        with self.assertRaises(storage.StorageError):
            storage.Cipher(os.urandom(32)).open(first, storage.context("a", "b"))

    def test_plaintext_downgrade_and_missing_key_rejected(self):
        with self.assertRaisesRegex(storage.StorageError, "plaintext"):
            self.cipher.open("untrusted plaintext", "context")
        sealed = self.cipher.seal("message", "context")
        with self.assertRaisesRegex(storage.StorageError, "requires"):
            storage.decode(sealed, "context", None)
        self.assertEqual(storage.decode("plain", "context", None), "plain")

    def test_bad_key_configuration_fails_before_history_fallback(self):
        for data in (
            b"invalid key",
            base64.urlsafe_b64encode(b"too short"),
            base64.urlsafe_b64encode(os.urandom(32)) + b" " * 130,
        ):
            self.key.write_bytes(data)
            with self.assertRaises(storage.StorageError):
                history.open_store()

    def test_json_roundtrip_wrong_key_preserves_existing_snapshot(self):
        path = self.root / "history.json"
        messages = [{"role": "user", "content": "conversation-canary"}]
        with (
            mock.patch.object(app, "_STORE", None),
            mock.patch.object(app, "history_file_path", return_value=path),
        ):
            app.save_history(messages)
            before = path.read_bytes()
            self.assertNotIn(b"conversation-canary", before)
            self.assertEqual(app.load_history(), messages)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.key.write_bytes(base64.urlsafe_b64encode(os.urandom(32)))
            with self.assertRaises(storage.StorageError):
                app.load_history()
            with self.assertRaises(storage.StorageError):
                app.save_history([])
            self.assertEqual(path.read_bytes(), before)
        with mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": ""}):
            with self.assertRaises(storage.StorageError):
                storage.load_messages(path)
            with self.assertRaises(storage.StorageError):
                storage.save_messages(path, [])

    def test_plain_json_backwards_compatible_and_encrypted_mode_refuses_migration(self):
        path = self.root / "history.json"
        with mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": ""}):
            storage.save_messages(path, [{"role": "user", "content": "old"}])
            self.assertEqual(storage.load_messages(path)[0]["content"], "old")
            self.assertIsInstance(json.loads(path.read_text()), list)
        with self.assertRaisesRegex(storage.StorageError, "plaintext"):
            storage.load_messages(path)
        with self.assertRaisesRegex(storage.StorageError, "plaintext"):
            storage.save_messages(path, [])

    def test_memory_payloads_revisions_vectors_and_scope_authenticated(self):
        path = self.root / "memory.db"
        embeddings = memory.Embeddings("https://example.test/embeddings", "test")
        store = memory.Store(path, "one", embeddings=embeddings)
        with mock.patch.object(memory.Embeddings, "embed", return_value=[1.0, 0.0]):
            store.write(
                "note", "note-canary", provenance={"agent": "provenance-canary"}
            )
            store.write("note", "updated-canary", expected_revision=1)
            self.assertEqual(store.search("note")["mode"], "embedding")
        self.assertEqual(
            memory.Store(path, "one").read("note")["content"], "updated-canary"
        )
        with sqlite3.connect(path) as connection:
            rows = connection.execute(
                "SELECT content,provenance,embedding FROM wrencode_memory_entries"
            ).fetchall()
            for field in rows[0]:
                self.assertTrue(field.startswith(storage.PREFIX))
            revisions = connection.execute(
                "SELECT content,provenance FROM wrencode_memory_revisions"
            ).fetchall()
            self.assertTrue(
                all(
                    field.startswith(storage.PREFIX)
                    for row in revisions
                    for field in row
                )
            )
            connection.execute("UPDATE wrencode_memory_entries SET namespace='two'")
        with self.assertRaises(storage.StorageError):
            memory.Store(path, "two").read("note")
        self.assertNotIn(b"canary", path.read_bytes())

    def test_memory_tamper_fails_before_replacing_note(self):
        path = self.root / "memory.db"
        store = memory.Store(path, "one")
        store.write("note", "secret")
        with sqlite3.connect(path) as connection:
            connection.execute(
                "UPDATE wrencode_memory_entries SET content='tampered plaintext'"
            )
        with self.assertRaises(storage.StorageError):
            store.read("note")
        with self.assertRaises(storage.StorageError):
            store.search("secret")
        self.assertEqual(store.search("secret", allowed=lambda key: False)["notes"], [])
        with self.assertRaises(storage.StorageError):
            store.write("note", "replacement", expected_revision=1)

    def test_memory_wrong_key_cannot_overwrite_or_add_note(self):
        path = self.root / "memory.db"
        memory.Store(path, "one").write("note", "old")
        self.key.write_bytes(base64.urlsafe_b64encode(os.urandom(32)))
        other = memory.Store(path, "one")
        with self.assertRaises(storage.StorageError):
            other.write("note", "new", expected_revision=1)
        with self.assertRaises(storage.StorageError):
            other.write("new", "new")
        with sqlite3.connect(path) as connection:
            self.assertEqual(
                connection.execute(
                    "SELECT revision FROM wrencode_memory_entries"
                ).fetchall(),
                [(1,)],
            )

    def test_postgres_payload_format_no_plaintext_search_copy(self):
        store = history.Store("unused")
        message = {"role": "user", "content": "postgres-canary"}
        payload, text = store._message_fields(message, "session-id", 3)
        self.assertEqual(text, "")
        self.assertNotIn("postgres-canary", payload)
        self.assertEqual(store._message(json.loads(payload), "session-id", 3), message)
        with self.assertRaises(storage.StorageError):
            store._message(json.loads(payload), "other-session", 3)
        with self.assertRaisesRegex(storage.StorageError, "unavailable"):
            store.search("workspace", "canary")
        fake = mock.Mock()
        fake.save.side_effect = storage.StorageError("wrong key")
        with (
            mock.patch.object(app, "_STORE", fake),
            mock.patch.object(app, "_SESSION_ID", 1),
            self.assertRaises(storage.StorageError),
        ):
            app.save_history([])


class TestPlaintextMarkers(unittest.TestCase):
    def test_reserved_markers_roundtrip_without_poisoning_notes(self):
        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": ""}),
        ):
            store = memory.Store(pathlib.Path(root) / "notes.db", "test")
            for i, content in enumerate(
                (
                    "wrencode:encrypted:v1:example",
                    "wrencode:encrypted:future",
                    "wrencode:plaintext:v1:literal",
                )
            ):
                store.write(f"note-{i}", content)
                self.assertEqual(store.read(f"note-{i}")["content"], content)
            store.write("ordinary", "still works")
            self.assertEqual(len(store.search("")["notes"]), 4)

    def test_escaped_plaintext_still_fails_in_encrypted_mode(self):
        payload = storage.encode("wrencode:encrypted:v1:literal", "fixture", None)
        self.assertEqual(
            storage.decode(payload, "fixture", None), "wrencode:encrypted:v1:literal"
        )
        cipher = mock.Mock()
        cipher.open.side_effect = storage.StorageError("plaintext refused")
        with self.assertRaises(storage.StorageError):
            storage.decode(payload, "fixture", cipher)
