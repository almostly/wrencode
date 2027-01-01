"""Named CLI connections, account status and login dispatch."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from .. import backends
from ..transport import validate_endpoint
from . import chatgpt, claude, storage

if TYPE_CHECKING:
    from ..app import _CLIArgs

KEY_PROVIDERS = ("openai", "anthropic", "openrouter")
SHORTCUTS = ("chatgpt", "claude", *KEY_PROVIDERS)
ACTIVE = ""
PENDING = ""


def _path(alias: str) -> Path:
    """Resolve a connection name independently of the current workspace."""
    return backends.CONFIG_DIR / "connections" / (storage.name(alias) + ".json")


def _validate(data: dict[str, Any]) -> None:
    """Reject secrets, unsafe hosts and options targeting a different provider."""
    backend = data.get("backend")
    if (
        not isinstance(backend, str)
        or backend not in (*backends.BACKEND_SPECS, "claude")
        or set(data)
        - {
            "backend",
            "host",
            "account",
            "model",
        }
    ):
        raise ValueError("Invalid connection settings")
    for value in data.values():
        if not isinstance(value, str) or not value.isprintable():
            raise ValueError("Invalid connection value")
    if backend == "claude" and data.get("model", "").startswith("-"):
        raise ValueError("Invalid Claude Code model")
    if "host" in data:
        if backend != "ollama":
            raise ValueError("--host requires --backend ollama")
        host = data["host"]
        validate_endpoint(host)
        if urllib.parse.urlsplit(host).query:
            raise ValueError(
                "Ollama host must be a server URL without query parameters"
            )
    if "account" in data:
        if backend not in ("chatgpt", *KEY_PROVIDERS):
            raise ValueError("This backend does not support saved accounts")
        storage.name(data["account"])


def settings(alias: str) -> dict[str, Any]:
    """Read one explicitly selected connection, including the default plan shortcut."""
    if alias == "claude" and _path(alias).exists():
        raise ValueError(
            "An older connection uses the reserved name claude. Rename connections/claude.json before continuing."
        )
    if alias in ("chatgpt", "claude"):
        return {"backend": alias}
    if alias in KEY_PROVIDERS:
        return {"backend": alias, "account": "default"}
    path = _path(alias)
    if not path.exists():
        raise ValueError("Unknown connection. Run `wrencode connections` to list them.")
    data = storage.read(path)
    _validate(data)
    return data


def select(alias: str, *, load: bool = False) -> Any:
    """Switch atomically, retaining credentials only for their own provider."""
    global ACTIVE
    data = settings(alias)
    backend = data["backend"]
    saved = backends.load_config()
    if saved.get("backend") != backend:
        saved = {}
    previous = {key: value for key, value in vars(backends).items() if key.isupper()}
    account, pins = chatgpt.ACCOUNT, dict(chatgpt._PINNED)
    try:
        backends.apply_backend(
            backend,
            data.get("model", ""),
            backends.saved_key(saved, backend),
            saved.get("anthropic_workspace_id", ""),
            connection=data,
        )
        if backend in KEY_PROVIDERS and "account" in data:
            backends.API_KEY = storage.service_key(backend, data["account"])
            backends.ANTHROPIC_WORKSPACE_ID = ""
        chatgpt.ACCOUNT = data.get("account", "default")
        # Selecting is the explicit way to reopen an account: forget the pin
        # before the load signs in, so the load pins whoever holds the account
        # now and the caller reads that registration's history next.
        chatgpt.reopen(chatgpt.ACCOUNT)
        result = backends.load_model() if load else None
    except BaseException:
        vars(backends).update(previous)
        chatgpt.ACCOUNT = account
        chatgpt._PINNED.clear()
        chatgpt._PINNED.update(pins)
        raise
    ACTIVE = alias
    return result


def _list() -> None:
    """List connection metadata, omitting endpoints and keys."""
    print("Default account shortcuts:", ", ".join(SHORTCUTS))
    for path in sorted((backends.CONFIG_DIR / "connections").glob("*.json")):
        if path.stem == "claude":
            print("claude  legacy connection name conflict")
            continue
        data = settings(path.stem)
        print(
            path.stem, data["backend"], data.get("model", ""), data.get("account", "")
        )


def status() -> None:
    """Show local credential presence without probing external APIs."""
    saved = backends.load_config()
    for backend, spec in backends.BACKEND_SPECS.items():
        key = spec.get("key_env")
        if key and (
            os.environ.get(key)
            or (saved.get("backend") == backend and backends.saved_key(saved, backend))
        ):
            print(f"{backend}  API key configured")
    if os.getenv("AWS_PROFILE") or os.getenv("AWS_ACCESS_KEY_ID"):
        print("bedrock  AWS configuration present")
    if os.getenv("OLLAMA_HOST") or saved.get("backend") == "ollama":
        print("ollama  configured")
    for marker in sorted((backends.CONFIG_DIR / "keyrefs").glob("*/*.json")):
        print(
            storage.name(marker.parent.name),
            storage.name(marker.stem),
            "system keyring reference",
        )
    accounts = list((backends.CONFIG_DIR / "auth").glob("*.json"))
    if not accounts:
        print("chatgpt  signed out")
    for path in sorted(accounts):
        try:
            with chatgpt._locked(path.stem) as (_, _, record):
                state = (
                    "session stored" if record.get("refresh_token") else "signed out"
                )
                print("chatgpt", path.stem, state)
        except (ValueError, OSError) as exc:
            print("chatgpt  unavailable", exc)
    print("Manage ChatGPT usage at", chatgpt.USAGE)
    print("claude ", claude.status()[1])


class _ArgumentParser(argparse.ArgumentParser):
    """Keep argparse from printing unknown words or option values."""

    def error(self, message: str) -> NoReturn:
        """Replace argparse's untrusted diagnostic with fixed usage guidance."""
        self.exit(2, f"{self.prog}: invalid arguments. See `wrencode --help`.\n")


def _parse_command(args: list[str]) -> argparse.Namespace:
    """Bind account arguments without accessing configuration or providers."""
    action = args[0]
    parser = _ArgumentParser(prog=f"wrencode {action}", allow_abbrev=False)
    if action == "auth":
        parser.add_argument("action", choices=["status", "reset"])
        parser.add_argument("provider", nargs="?", choices=["chatgpt"])
        parser.add_argument("--account")
    elif action in {"login", "logout"}:
        parser.add_argument("provider", choices=SHORTCUTS)
        parser.add_argument("--account")
        if action == "login":
            parser.add_argument(
                "--file-store",
                action="store_true",
                help="Unix only: explicitly store tokens in a private plaintext file",
            )
    elif action != "connections":
        parser.add_argument("name")
        if action == "connect":
            parser.add_argument(
                "--backend",
                choices=sorted((*backends.BACKEND_SPECS, "claude")),
                required=True,
            )
            parser.add_argument("--model")
            parser.add_argument("--host")
            parser.add_argument("--account")
    return parser.parse_args(args[1:])


def command(args: list[str], *, parsed: argparse.Namespace | None = None) -> None:
    """Manage registrations and non-secret connection references."""
    action = args[0]
    opts = parsed if parsed is not None else _parse_command(args)
    if action == "auth":
        if opts.action == "status":
            if opts.provider or opts.account:
                raise ValueError("wrencode auth status takes no provider or account")
            status()
            return
        if opts.provider != "chatgpt":
            raise ValueError("Use: wrencode auth reset chatgpt [--account NAME]")
        account = storage.name("default" if opts.account is None else opts.account)
        if not sys.stdin.isatty():
            raise ValueError("Resetting a registration requires a terminal")
        print(
            f"This removes the stored ChatGPT registration for {account}. The next "
            "sign-in is not checked against the earlier account or storage choice.\n"
            "Saved conversations stay on disk but are no longer loaded for this "
            "account. Revoking the session is best effort: you may still need to "
            "disconnect Wrencode in ChatGPT settings."
        )
        if input(f"Type {account} to confirm: ").strip() != account:
            raise ValueError("Reset cancelled")
        outcome = chatgpt.reset(account)
        print(f"Removed the ChatGPT registration for {account}.")
        print(
            {
                "confirmed": "The stored session was revoked.",
                "none": "The account was already signed out, so there was no session to revoke.",
                "unconfirmed": "Revoking the stored session could not be confirmed. "
                "Disconnect Wrencode in ChatGPT settings to end it.",
                "unreadable": "The stored session could not be read, so its grant was not "
                "revoked. Disconnect Wrencode in ChatGPT settings to end it.",
            }[outcome]
        )
        print(f"Run wrencode login chatgpt --account {account} to register again.")
    elif action in {"login", "logout"}:
        if opts.provider == "claude":
            if opts.account is not None or getattr(opts, "file_store", False):
                raise ValueError(
                    "Claude Code manages its own account and credential storage"
                )
            raise SystemExit(claude.authenticate(action))
        if opts.account is None:
            opts.account = "default"
        if opts.provider in KEY_PROVIDERS:
            ref = (
                backends.CONFIG_DIR
                / "keyrefs"
                / opts.provider
                / (storage.name(opts.account) + ".json")
            )
            if action == "login":
                if opts.file_store or not sys.stdin.isatty():
                    raise ValueError(
                        "API key login requires a terminal and the system keyring"
                    )
                value = getpass.getpass(
                    f"{opts.provider} API key (separate API billing): "
                ).strip()
                if not value or not value.isascii() or not value.isprintable():
                    raise ValueError("Expected an API key")
                storage.service_key(
                    opts.provider, opts.account, action="save", value=value
                )
                storage.write(ref, {"configured": True})
                print("Saved API key to system keyring.")
            else:
                storage.service_key(opts.provider, opts.account, action="delete")
                ref.unlink(missing_ok=True)
                print(
                    "Removed local keyring entry. Existing environment and config keys are unchanged."
                )
            return
        if action == "login":
            chatgpt.login(opts.account, file_store=opts.file_store)
            if opts.account == "default":
                print("Run wrencode -c chatgpt to use this account.")
        else:
            chatgpt.logout(opts.account)
    elif action == "connections":
        _list()
    else:
        if opts.name in SHORTCUTS:
            raise ValueError("This name is reserved for the default provider account")
        path = _path(opts.name)
        if action == "disconnect":
            if not path.exists():
                raise ValueError("Unknown connection")
            path.unlink()
            print("Removed connection. Provider credentials are unchanged.")
            return
        data = {
            key: value
            for key, value in vars(opts).items()
            if key != "name" and value is not None
        }
        _validate(data)
        if path.exists():
            raise ValueError("Name in use. Choose another or disconnect it first.")
        storage.write(path, data)
        print(f"Saved {opts.name}. Run wrencode -c {opts.name} to use it.")


def process(args: list[str] | _CLIArgs) -> list[str]:
    """Handle account management before loading any project extensions."""
    global PENDING
    PENDING = ""
    if not isinstance(args, list):
        # Main has already bound every token, including account arguments.
        PENDING = storage.name(args.connection) if args.connection else ""
        if args.command in {
            "login",
            "logout",
            "auth",
            "connect",
            "connections",
            "disconnect",
        }:
            command([args.command], parsed=args.account)
            raise SystemExit(0)
        remaining = args.remaining
        if PENDING:
            target = settings(PENDING)
            if target["backend"] == "claude":
                PENDING = ""
                raise SystemExit(claude.launch(remaining, target.get("model", "")))
        return remaining
    if args and args[0] in {
        "login",
        "logout",
        "auth",
        "connect",
        "connections",
        "disconnect",
    }:
        command(args)
        raise SystemExit(0)
    remaining = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in {"-c", "--connection"} or arg.startswith("--connection="):
            if PENDING:
                raise ValueError("Select one connection")
            if "=" in arg:
                alias = arg.partition("=")[2]
            else:
                i += 1
                if i >= len(args):
                    raise ValueError("Missing connection name")
                alias = args[i]
            PENDING = storage.name(alias)
        else:
            remaining.append(arg)
        i += 1
    if PENDING:
        target = settings(PENDING)
        if target["backend"] == "claude":
            PENDING = ""
            raise SystemExit(claude.launch(remaining, target.get("model", "")))
    return remaining


def history_key() -> str:
    """Separate history by connection and destination across launches."""
    import hashlib

    if not ACTIVE and backends.BACKEND != "chatgpt":
        return ""
    fields: tuple[str, ...] = (
        ACTIVE or "chatgpt",
        backends.BACKEND,
        chatgpt.ACCOUNT,
        backends.API_BASE,
    )
    if backends.BACKEND == "chatgpt" and (mark := chatgpt.pinned(chatgpt.ACCOUNT)):
        fields += (mark,)
    return hashlib.sha256(repr(fields).encode()).hexdigest()[:32]
