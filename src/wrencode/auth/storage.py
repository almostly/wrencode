"""Atomic connection settings and protected, per-account credential records."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any


def name(value: str) -> str:
    """Restrict user-facing aliases to a single portable filename."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", value):
        raise ValueError("Use 1-48 lowercase letters, digits, underscores or hyphens")
    return value


def read(path: Path) -> dict[str, Any]:
    """Distinguish a missing record from damaged state."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        raise ValueError(f"Invalid record in {path.name}") from None
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Invalid record in {path.name}")
    return data


def write(path: Path, data: dict[str, Any]) -> None:
    """Replace one JSON document with an owner-only file in the same directory."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def native_vault() -> Any:
    """Open the platform credential store without loading third-party plugins."""
    try:
        vault: Any
        if sys.platform == "darwin":
            from keyring.backends.macOS import Keyring

            vault = Keyring()
        elif os.name == "nt":
            from keyring.backends.Windows import WinVaultKeyring

            vault = WinVaultKeyring()
        else:
            from keyring.backends.SecretService import Keyring as SecretService

            vault = SecretService()
        return vault
    except Exception:
        raise ValueError(
            "Install the chatgpt extra and unlock the operating system credential store"
        ) from None


def service_key(
    provider: str, account: str, *, action: str = "read", value: str = ""
) -> str:
    """Access only keys explicitly associated with the selected provider and account."""
    service = "wrencode.api." + name(provider)
    account = name(account)
    vault = native_vault()
    try:
        if action == "save" and value:
            vault.set_password(service, account, value)
            return ""
        key = vault.get_password(service, account)
        if action == "delete":
            if key:
                vault.delete_password(service, account)
            return ""
    except Exception:
        raise ValueError(
            "Unable to access the requested API key in the system credential store"
        ) from None
    if not key:
        raise ValueError(
            f"No stored API key. Run wrencode login {provider} --account {account}"
        )
    return key


def cipher(host: str, *, create: bool = False) -> Any:
    """Keep large token sets out of keyring by storing only an encryption key."""
    from cryptography.fernet import Fernet

    vault = native_vault()
    try:
        key = vault.get_password("wrencode.chatgpt", host)
        if key is None and create:
            key = Fernet.generate_key().decode("ascii")
            vault.set_password("wrencode.chatgpt", host, key)
        if not key:
            raise ValueError("missing credential key")
        return Fernet(key.encode("ascii"))
    except Exception:
        raise ValueError(
            "Cannot access the system credential store. Unlock it and retry."
        ) from None


def load(path: Path, host: str) -> dict[str, Any]:
    """Authenticate an encrypted registration before trusting any of its contents."""
    data = read(path)
    if not data:
        return {}
    if "sealed" in data:
        box = cipher(host)
        try:
            data = json.loads(box.decrypt(data["sealed"].encode("ascii")))
        except Exception:
            raise ValueError(
                "Unable to authenticate the stored ChatGPT session"
            ) from None
    elif os.name == "nt" or path.stat().st_mode & 0o077:
        raise ValueError("ChatGPT file credentials must be private (mode 0600)")
    if data.get("host") != host or data.get("account") != path.stem:
        raise ValueError(
            "ChatGPT account or host does not match the stored registration"
        )
    return data


def save(path: Path, data: dict[str, Any]) -> None:
    """Persist credentials using the protection selected on initial registration."""
    if data["file_store"]:
        if os.name == "nt":
            raise ValueError("Use the system credential store on Windows")
        write(path, data)
    else:
        blob = cipher(data["host"]).encrypt(json.dumps(data).encode())
        write(path, {"sealed": blob.decode("ascii")})
