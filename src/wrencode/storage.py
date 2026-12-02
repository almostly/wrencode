"""Optional authenticated encryption for persisted conversation and note payloads.

Keys live outside data stores. Encrypted mode requires fresh or explicitly migrated storage. This module does
not migrate old records, backups or journals.
Identifiers, timestamps, workspace paths and model names remain visible metadata.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import pathlib
import tempfile
from typing import Any

PREFIX = "wrencode:encrypted:v1:"
_ENCRYPTED = "wrencode:encrypted:"
_PLAINTEXT = "wrencode:plaintext:v1:"


class StorageError(RuntimeError):
    """An encryption configuration or authentication failure that must not be ignored."""


class Cipher:
    """Encrypt UTF-8 payloads with AES-256-GCM and contextual authenticated data."""

    def __init__(self, key: bytes) -> None:
        """Load the optional cryptography implementation with a validated 256-bit key."""
        if len(key) != 32:
            raise StorageError("storage encryption requires a 32-byte key")
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError:
            raise StorageError(
                "storage encryption requires the wrencode[encryption] extra"
            ) from None
        self._aes = AESGCM(key)

    def seal(self, text: str, context: str) -> str:
        """Encrypt a payload with a fresh nonce and bind it to its logical location."""
        nonce = os.urandom(12)
        encrypted = self._aes.encrypt(nonce, text.encode(), context.encode())
        return PREFIX + base64.urlsafe_b64encode(nonce + encrypted).decode()

    def open(self, text: str, context: str) -> str:
        """Authenticate encrypted payloads and reject plaintext downgrades."""
        if not text.startswith(_ENCRYPTED):
            raise StorageError(
                "encrypted mode refuses plaintext: use fresh or explicitly migrated storage"
            )
        if not text.startswith(PREFIX):
            raise StorageError("unsupported storage encryption version")
        try:
            data = base64.b64decode(text[len(PREFIX) :], altchars=b"-_", validate=True)
            if len(data) < 28:
                raise ValueError("short ciphertext")
            return self._aes.decrypt(data[:12], data[12:], context.encode()).decode()
        except Exception:
            raise StorageError(
                "storage authentication failed: wrong key, context or damaged ciphertext"
            ) from None


def from_environment() -> Cipher | None:
    """Read an explicitly configured key file without generating or storing a key."""
    path = os.environ.get("WRENCODE_STORAGE_KEY_FILE", "")
    if not path:
        return None
    try:
        with pathlib.Path(path).expanduser().open("rb") as handle:
            encoded = handle.read(129)
        if len(encoded) > 128:
            raise ValueError("oversized key file")
        encoded = encoded.strip()
        key = base64.b64decode(encoded, altchars=b"-_", validate=True)
    except (OSError, ValueError, binascii.Error):
        raise StorageError("cannot read a valid storage encryption key file") from None
    return Cipher(key)


def encode(text: str, context: str, cipher: Cipher | None) -> str:
    """Encrypt new content when configured, otherwise preserve the plaintext format."""
    if cipher is not None:
        return cipher.seal(text, context)
    if text.startswith((_ENCRYPTED, _PLAINTEXT)):
        return _PLAINTEXT + base64.urlsafe_b64encode(text.encode()).decode()
    return text


def decode(text: str, context: str, cipher: Cipher | None) -> str:
    """Reject encrypted content without a key instead of treating it as empty data."""
    if cipher is not None:
        return cipher.open(text, context)
    if text.startswith(_ENCRYPTED):
        raise StorageError("encrypted storage requires WRENCODE_STORAGE_KEY_FILE")
    if text.startswith(_PLAINTEXT):
        try:
            return base64.b64decode(
                text[len(_PLAINTEXT) :], altchars=b"-_", validate=True
            ).decode()
        except (ValueError, UnicodeError):
            raise StorageError("saved plaintext envelope is damaged") from None
    return text


def context(*parts: Any) -> str:
    """Encode logical record coordinates without ambiguous delimiter boundaries."""
    return json.dumps(["wrencode-storage-v1", *parts], separators=(",", ":"))


def load_messages(path: pathlib.Path) -> list[dict[str, Any]]:
    """Load JSON history and fail explicitly on encrypted or malformed saved data."""
    cipher = from_environment()
    try:
        text = path.read_text()
    except FileNotFoundError:
        return []
    try:
        messages = json.loads(decode(text, context("history-json"), cipher))
        if not isinstance(messages, list) or any(
            not isinstance(m, dict) for m in messages
        ):
            raise ValueError("invalid messages")
        return messages
    except (ValueError, UnicodeError):
        raise StorageError("saved conversation has invalid message data") from None


def save_messages(path: pathlib.Path, messages: list[dict[str, Any]]) -> None:
    """Authenticate any old history and atomically replace it with a private snapshot."""
    cipher = from_environment()
    if path.exists():
        decode(path.read_text(), context("history-json"), cipher)
    payload = encode(json.dumps(messages), context("history-json"), cipher)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".history-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
