"""OpenAI public client registration, browser sign-in and session renewal."""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib.util
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from ..transport import open_url
from . import storage

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
USAGE = "https://chatgpt.com/settings/usage"
TOKEN = ISSUER + "/api/accounts/oauth/token"
SCOPE = "chatgpt.tokens.use.direct"
DYNAMIC = "dynamic_agent_client"
ACCOUNT = "default"
INSTALL = "Install ChatGPT support with python3 -m pip install '.[chatgpt]' from the checkout."
RELOGIN = "Sign in again with wrencode login chatgpt for the selected account."


class Expired(ValueError):
    """The authorization server rejected the renewable grant."""


def _request(url: str, form: dict[str, str] | None = None) -> dict[str, Any]:
    """Send only to the OpenAI issuer, without logging response bodies or codes."""
    if not url.startswith(ISSUER + "/"):
        raise ValueError("Untrusted OpenID endpoint")
    req = urllib.request.Request(
        url, data=urllib.parse.urlencode(form).encode() if form else None
    )
    try:
        with open_url(req, timeout=15) as response:
            raw = response.read(2_000_000)
            if (
                not raw
                and response.status == 200
                and form
                and "token_type_hint" in form
            ):
                return {}
            result = json.loads(raw)
            if not isinstance(result, dict) or not result:
                raise ValueError("Invalid OAuth response")
            return result
    except urllib.error.HTTPError as err:
        try:
            code = json.loads(err.read(16384)).get("error")
        except (ValueError, AttributeError):
            code = ""
        if code in (
            "invalid_grant",
            "invalid_refresh_token",
            "token_expired",
            "refresh_token_expired",
            "refresh_token_invalidated",
            "refresh_token_reused",
            "invalid_client",
        ):
            raise Expired(RELOGIN) from None
        raise ValueError(f"OpenAI authorization failed (HTTP {err.code})") from None


def _endpoint(key: str) -> str:
    """Resolve the current OpenID metadata for this issuer."""
    metadata = _request(ISSUER + "/.well-known/openid-configuration")
    if metadata.get("issuer") != ISSUER or not isinstance(metadata.get(key), str):
        raise ValueError("Unexpected OpenAI issuer metadata")
    return metadata[key]


def _identity(token: str, client: str, nonce: str) -> str:
    """Verify the OpenAI ID signature, audience, issuer, expiration and pending nonce."""
    import jwt

    try:
        header = jwt.get_unverified_header(token)
        keys = _request(_endpoint("jwks_uri"))["keys"]
        key = next(
            k
            for k in keys
            if k["kid"] == header["kid"]
            and k["kty"] == "RSA"
            and k.get("use", "sig") == "sig"
        )
        claims = jwt.decode(
            token,
            jwt.PyJWK.from_dict(key).key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=client,
            options={"require": ["exp", "sub", "nonce", "iat"]},
        )
        if (
            not claims["sub"]
            or claims.get("azp", client) != client
            or not hmac.compare_digest(claims["nonce"], nonce)
        ):
            raise ValueError("Unexpected identity")
        return claims["sub"]
    except Exception:
        raise ValueError("ChatGPT identity validation failed") from None


def _authorize(
    client: str, host: str, state: str, nonce: str, verifier: str, redirect: str
) -> str:
    """Build the public client PKCE authorization request without tokens in URLs."""
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    fields = {
        "client_id": client or DYNAMIC,
        "ext_agent_host_id": host,
        "response_type": "code",
        "redirect_uri": redirect,
        "scope": f"openid profile email offline_access resource.invoke {SCOPE}",
        "resource": RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    }
    if not client:
        fields["agent_name_hint"] = "Wrencode"
    return ISSUER + "/api/accounts/authorize?" + urllib.parse.urlencode(fields)


def _callback(path: str, state: str, client: str) -> tuple[str, str] | None:
    """Ignore unrelated traffic and reject mismatched client registrations."""
    url = urllib.parse.urlsplit(path)
    params = urllib.parse.parse_qs(url.query, keep_blank_values=True)
    if url.path != "/auth/callback" or params.get("state") != [state]:
        return None
    if params.get("iss", [ISSUER]) != [ISSUER]:
        raise ValueError("Unexpected authorization issuer")
    if "error" in params:
        raise ValueError("ChatGPT authorization declined or unavailable")
    issued = params.get("client_id", [client])
    code = params.get("code", [])
    if (
        len(issued) != 1
        or not issued[0]
        or issued[0] == DYNAMIC
        or (client and issued[0] != client)
        or len(code) != 1
        or not code[0]
    ):
        raise ValueError("Invalid ChatGPT sign-in callback")
    return code[0], issued[0]


def _browser(client: str, host: str) -> tuple[dict[str, Any], str, str]:
    """Receive one matching callback on an ephemeral IPv4 loopback listener."""
    state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
    result: tuple[str, str] | None = None
    error: ValueError | None = None

    class Handler(BaseHTTPRequestHandler):
        """Keep browser callback parameters out of access logs."""

        timeout = 3

        def log_message(self, format: str, *args: Any) -> None:
            """Suppress all inherited request logging."""

        def do_GET(self) -> None:
            """Accept only the expected loopback host and state."""
            nonlocal result, error
            if self.headers.get("Host") != address:
                self.send_error(400)
                return
            try:
                result = _callback(self.path, state, client)
            except ValueError as exc:
                error = exc
            self.send_response(200 if result else 400)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(
                b"Return to Wrencode to check sign-in."
                if result
                else b"Invalid or declined sign-in."
            )

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.timeout = 1
        address = f"127.0.0.1:{server.server_port}"
        redirect = f"http://{address}/auth/callback"
        url = _authorize(client, host, state, nonce, verifier, redirect)
        print(
            "Continue with ChatGPT in your browser. Eligible requests use your plan or credits."
        )
        if not webbrowser.open(url):
            raise ValueError("Open a browser on this machine and retry sign-in")
        deadline = time.monotonic() + 180
        while not result and not error and time.monotonic() < deadline:
            server.handle_request()
    if error:
        raise error
    if not result:
        raise ValueError("ChatGPT sign-in timed out")
    code, issued = result
    tokens = _request(
        TOKEN,
        {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect,
            "client_id": issued,
            "resource": RESOURCE,
        },
    )
    return tokens, issued, nonce


@contextmanager
def _held(account: str) -> Generator[tuple[Path, str], None, None]:
    """Hold one account's lock; anything raised here is setup, not the record."""
    from .. import backends

    try:
        from filelock import FileLock
    except ImportError:
        raise ValueError(INSTALL) from None
    if any(importlib.util.find_spec(m) is None for m in ("jwt", "cryptography")):
        raise ValueError(INSTALL)
    directory = backends.CONFIG_DIR / "auth"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / (storage.name(account) + ".json")
    with FileLock(str(directory / ".lock"), timeout=10):
        meta = directory / ".host"
        if not meta.exists():
            storage.write(meta, {"id": uuid.uuid4().urn})
        host = storage.read(meta).get("id")
        if not isinstance(host, str) or not host:
            raise ValueError("Invalid ChatGPT host registration")
    with FileLock(str(path.with_suffix(".lock")), timeout=10):
        yield path, host


@contextmanager
def _locked(account: str) -> Generator[tuple[Path, str, dict[str, Any]], None, None]:
    """Serialize rotating grants across local threads and processes."""
    with _held(account) as (path, host):
        try:
            record = storage.load(path, host)
        except ValueError as err:
            # Stay closed: an unreadable record is never replaced automatically,
            # because that would skip the account and storage checks in login.
            raise ValueError(
                f"{err} If the session in {path} cannot be recovered, "
                f"run: wrencode auth reset chatgpt --account {account}"
            ) from None
        if record and record.get("registration", "") != epoch(account):
            raise ValueError(
                f"The ChatGPT session in {path} does not match its registration "
                f"marker. Run: wrencode auth reset chatgpt --account {account}"
            )
        yield path, host, record


def _credentials(tokens: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Validate the granted plan scope and replace rotated credentials together."""
    scope = tokens.get("scope", previous.get("scope", ""))
    if not isinstance(scope, str) or SCOPE not in scope.split():
        raise ValueError("ChatGPT plan usage was not granted")
    ttl = tokens.get("expires_in")
    access = tokens.get("access_token")
    refresh = tokens.get("refresh_token", previous.get("refresh_token"))
    if (
        not isinstance(ttl, int)
        or ttl <= 0
        or not isinstance(access, str)
        or not access
        or not access.isprintable()
        or not isinstance(refresh, str)
        or not refresh
        or tokens.get("token_type", "").lower() != "bearer"
    ):
        raise ValueError("Incomplete ChatGPT credential response")
    return {
        "access_token": access,
        "refresh_token": refresh,
        "scope": scope,
        "expires": time.time() + ttl,
    }


def login(account: str = "default", *, file_store: bool = False) -> None:
    """Register a new account or replace an existing session after verifying identity."""
    with _locked(account) as (path, host, old):
        if file_store and os.name == "nt":
            raise ValueError("File storage is available only on Unix")
        if old and file_store and not old["file_store"]:
            raise ValueError("Cannot downgrade credential protection")
        file_store = old.get("file_store", file_store)
        if not file_store:
            from filelock import FileLock

            with FileLock(str(path.parent / ".key.lock"), timeout=10):
                storage.cipher(host, create=True)
        tokens, client, nonce = _browser(old.get("client_id", ""), host)
        subject = _identity(tokens.get("id_token", ""), client, nonce)
        if old and (subject != old["subject"] or client != old["client_id"]):
            raise ValueError("Wrong ChatGPT account or workspace")
        if old:
            registration = old.get("registration", "")
        else:
            # A registration with no record to check against is a new identity
            # as far as history goes, whether or not a reset came before it.
            registration = uuid.uuid4().hex
            storage.write(path.with_suffix(".epoch"), {"id": registration})
        record = dict(
            host=host,
            account=account,
            client_id=client,
            subject=subject,
            file_store=file_store,
            registration=registration,
            **_credentials(tokens, {}),
        )
        storage.save(path, record)
        _PINNED.pop(account, None)
    print(f"Using ChatGPT plan ({account}). Manage usage at {USAGE}")


def _clear(path: Path, record: dict[str, Any]) -> None:
    """Keep the original registration binding after a local sign-out."""
    storage.save(
        path,
        {
            k: record[k]
            for k in (
                "account",
                "host",
                "client_id",
                "subject",
                "file_store",
                "registration",
            )
            if k in record
        },
    )


def _revoke(record: dict[str, Any]) -> str:
    """Ask the provider to end the renewable grant: confirmed, unconfirmed or none."""
    if not record.get("refresh_token"):
        return "none"
    for attempt in range(3):
        try:
            _request(
                _endpoint("revocation_endpoint"),
                {
                    "token": record["refresh_token"],
                    "token_type_hint": "refresh_token",
                    "client_id": record["client_id"],
                },
            )
            return "confirmed"
        except (OSError, ValueError):
            if attempt < 2:
                time.sleep(2**attempt)
    return "unconfirmed"


def logout(account: str = "default") -> None:
    """End the renewable grant and clear local tokens even when revocation fails."""
    with _locked(account) as (path, _, record):
        if record.get("refresh_token"):
            try:
                if _revoke(record) == "unconfirmed":
                    print(
                        "Remote revocation unconfirmed. Disconnect Wrencode in ChatGPT settings.",
                        file=sys.stderr,
                    )
            finally:
                _clear(path, record)
    print(f"Signed out locally ({account}).")


def epoch(account: str) -> str:
    """Name the registration an account's saved conversations belong to.

    Empty only for an account registered before markers existed. Each new
    registration and each reset replaces it, so a later sign-in under the same
    name starts with no earlier conversation. A damaged marker raises instead
    of reading as empty, which would bring an earlier conversation back.
    """
    from .. import backends

    path = backends.CONFIG_DIR / "auth" / (storage.name(account) + ".epoch")
    if not path.exists():
        return ""
    try:
        mark = storage.read(path).get("id")
    except (OSError, ValueError):
        mark = None
    if not isinstance(mark, str) or not re.fullmatch(r"[0-9a-f]{32}", mark):
        raise ValueError(
            f"The ChatGPT registration marker {path} is damaged. "
            f"Run: wrencode auth reset chatgpt --account {account}"
        )
    return mark


# The registration each account had when this process first used it. A running
# conversation keeps saving under it and stops sending once it has changed.
_PINNED: dict[str, str] = {}


def pinned(account: str) -> str:
    """Return the registration this process's conversation belongs to."""
    if account not in _PINNED:
        _PINNED[account] = epoch(account)
    return _PINNED[account]


def reopen(account: str) -> None:
    """Forget the pinned registration; the caller loads that account's history anew."""
    _PINNED.pop(account, None)


def reset(account: str = "default") -> str:
    """Remove one account's registration so the next sign-in starts over.

    This is the deliberate way past a record that can no longer be read. It
    drops the account and storage binding that login otherwise enforces, so
    the caller confirms with the person first. The account lock is held from
    the first look at the record until it is gone, so a sign-in cannot land in
    between. Returns what happened to the grant: "confirmed" when the provider
    accepted the revocation, "unconfirmed" when it could not be reached,
    "none" when the account was already signed out, and "unreadable" when the
    record could not be opened and so nothing could be revoked from here.
    Setup problems raise and leave the record alone.
    """
    with _held(account) as (path, host):
        if not path.exists():
            raise ValueError(f"No ChatGPT registration is stored for {account}")
        try:
            record = storage.load(path, host)
        except ValueError:
            outcome = "unreadable"
        else:
            outcome = _revoke(record)
        # New conversations first: if removal fails, the old identity only
        # loses its history view, and a new one never inherits it.
        storage.write(path.with_suffix(".epoch"), {"id": uuid.uuid4().hex})
        path.unlink()
    _PINNED.pop(account, None)
    return outcome


def access(account: str, rejected: str = "") -> str:
    """Refresh a near-expiry session once, including after a rejected access token."""
    with _locked(account) as (path, _, record):
        if record and pinned(account) != record.get("registration", ""):
            # Checked under the account lock on every token, retries included:
            # this conversation was loaded for an earlier registration.
            raise ValueError(
                f"The ChatGPT registration for {account} changed while this "
                "conversation was open, so nothing was sent. Restart wrencode or "
                "reopen the connection with /connection to continue."
            )
        if not record.get("refresh_token"):
            raise ValueError(f"Run wrencode login chatgpt --account {account}")
        if record["expires"] <= time.time() + 90 or rejected == record["access_token"]:
            try:
                tokens = _request(
                    TOKEN,
                    {
                        "grant_type": "refresh_token",
                        "client_id": record["client_id"],
                        "refresh_token": record["refresh_token"],
                        "resource": RESOURCE,
                    },
                )
            except Expired:
                _clear(path, record)
                raise
            record.update(_credentials(tokens, record))
            storage.save(path, record)
        return record["access_token"]
