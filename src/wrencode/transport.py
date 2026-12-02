"""Verified transport for credential-bearing provider and embedding requests.

Only literal loopback addresses and localhost use HTTP by default. Operators
can explicitly permit plaintext HTTP for a trusted private network; this is not
an egress restriction or a sandbox for model-generated code.
"""

from __future__ import annotations

import ipaddress
import os
import ssl
import urllib.parse
import urllib.request
from typing import Any


def _is_loopback(host: str) -> bool:
    """Recognize explicit loopback destinations without resolving arbitrary names."""
    if host.lower() in {"localhost", "localhost."}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_endpoint(url: str) -> None:
    """Require HTTPS or an explicitly permitted local/private HTTP endpoint."""
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError(
            "API endpoint must not contain whitespace or control characters"
        )
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    if (
        parsed.scheme not in {"http", "https"}
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError(
            "API endpoint must be an HTTP(S) URL without userinfo or a fragment"
        )
    # Accessing port also rejects malformed or out-of-range values before I/O.
    if parsed.port == 0:
        raise ValueError("API endpoint port must be positive")
    if parsed.scheme == "https":
        return
    if _is_loopback(host) or os.environ.get("WRENCODE_ALLOW_INSECURE_HTTP") == "1":
        return
    raise ValueError(
        "API endpoint requires HTTPS; plaintext HTTP is allowed only on loopback. "
        "For a trusted private network, explicitly set WRENCODE_ALLOW_INSECURE_HTTP=1."
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Keep API bodies and credentials at the exact configured endpoint."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        """Reject every redirect, including same-origin and TLS downgrades."""
        return


def open_url(request: urllib.request.Request | str, timeout: float) -> Any:
    """Open an API request with verified TLS and no redirect credential forwarding."""
    url = request.full_url if isinstance(request, urllib.request.Request) else request
    validate_endpoint(url)
    handlers: list[Any] = [
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        _NoRedirect(),
    ]
    if _is_loopback(urllib.parse.urlsplit(url).hostname or ""):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(request, timeout=timeout)


def validate_postgres_dsn(dsn: str) -> str:
    """Require verified TLS for remote Postgres, preserving explicit local sockets."""
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    options = conninfo_to_dict(dsn)
    if os.environ.get("WRENCODE_ALLOW_INSECURE_POSTGRES") == "1":
        return dsn
    service = str(options.get("service", os.environ.get("PGSERVICE", "")) or "")
    host = str(options.get("host", os.environ.get("PGHOST", "")) or "")
    hostaddr = str(options.get("hostaddr", os.environ.get("PGHOSTADDR", "")) or "")
    database = str(options.get("dbname", os.environ.get("PGDATABASE", "")) or "")

    def local(value: str, allow_socket: bool) -> bool:
        """Recognize explicit Unix sockets and loopbacks without DNS resolution."""
        if not value:
            return True
        if allow_socket and value.startswith(("/", "@")):
            return True
        if allow_socket and value.lower() in {"localhost", "localhost."}:
            return True
        try:
            return ipaddress.ip_address(value).is_loopback
        except ValueError:
            return False

    # libpq can expand a connection string supplied as the database name.
    nested = "=" in database or database.startswith(("postgres://", "postgresql://"))
    if (
        not service
        and not nested
        and all(local(v, True) for v in host.split(","))
        and all(local(v, False) for v in hostaddr.split(","))
    ):
        return dsn
    mode = str(options.get("sslmode", os.environ.get("PGSSLMODE", "")) or "")
    if mode and mode != "verify-full":
        raise ValueError(
            "Remote Postgres requires sslmode=verify-full; for a trusted private "
            "deployment explicitly set WRENCODE_ALLOW_INSECURE_POSTGRES=1."
        )
    return make_conninfo(dsn, sslmode="verify-full", gssencmode="disable")
