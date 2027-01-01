"""Plan authorization, signed identity, renewal and stateless Responses execution."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from wrencode import app, backends, configure, history
from wrencode.auth import chatgpt as auth
from wrencode.auth import manager, storage
from wrencode.providers import responses

EXTRA = all(importlib.util.find_spec(m) for m in ("cryptography", "jwt", "filelock"))


class Isolated(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        for context in (
            patch.dict(os.environ, {"WRENCODE_WORKSPACE": tmp.name}, clear=True),
            patch.multiple(manager, ACTIVE="", PENDING=""),
            patch.object(auth, "ACCOUNT", "default"),
            patch.dict(auth._PINNED, clear=True),
            patch.multiple(app, _STORE=None, _SESSION_ID=None, _WORKSPACE=None),
            patch.multiple(
                backends, **{k: v for k, v in vars(backends).items() if k.isupper()}
            ),
        ):
            context.start()
            self.addCleanup(context.stop)
        backends.CONFIG_DIR = self.root
        backends.CONFIG_FILE = self.root / "config.json"


class TestConnections(Isolated):
    def test_explicit_keyring_account_overrides_environment_without_copying_keys(self):
        os.environ["ANTHROPIC_API_KEY"] = "ambient"
        with (
            patch.object(storage, "native_vault") as create_vault,
            patch.object(manager.sys.stdin, "isatty", return_value=True),
            patch.object(manager.getpass, "getpass", return_value="vault-key"),
            redirect_stdout(io.StringIO()) as out,
        ):
            vault = create_vault.return_value
            manager.command(["login", "anthropic", "--account", "work"])
            vault.set_password.assert_called_once_with(
                "wrencode.api.anthropic", "work", "vault-key"
            )
            vault.get_password.return_value = "vault-key"
            manager.command(
                ["connect", "work", "--backend", "anthropic", "--account", "work"]
            )
            manager.select("work")
            self.assertEqual(backends.API_KEY, "vault-key")
            self.assertEqual(configure._api_key_for_backend("anthropic"), "vault-key")
            with patch.object(manager.claude, "status", return_value=(1, "signed out")):
                manager.command(["auth", "status"])
            manager.command(["logout", "anthropic", "--account", "work"])
            vault.delete_password.assert_called_once_with(
                "wrencode.api.anthropic", "work"
            )
            self.assertNotIn("vault-key", out.getvalue())
            self.assertNotIn("ambient", out.getvalue())
            self.assertNotIn(
                "vault-key", (self.root / "connections" / "work.json").read_text()
            )
            vault.get_password.return_value = None
            with self.assertRaises(ValueError):
                manager.select("work")

    def test_scoped_host_and_account(self):
        os.environ.update(
            MODEL="ambient",
            OLLAMA_HOST="http://localhost:1111",
            OPENAI_API_KEY="sk-test",
        )
        with redirect_stdout(io.StringIO()):
            manager.command(
                [
                    "connect",
                    "mini",
                    "--backend",
                    "ollama",
                    "--host",
                    "https://mini.example",
                    "--model",
                    "small",
                ]
            )
            manager.command(
                ["connect", "home", "--backend", "chatgpt", "--account", "personal"]
            )
        self.assertEqual(
            manager.process(["-p", "hello", "-c", "mini"]), ["-p", "hello"]
        )
        configure.resolve_configuration()
        self.assertEqual(backends.MODEL, "small")
        self.assertEqual(backends.API_BASE, "https://mini.example/v1/chat/completions")
        path = app.history_file_path()
        manager.select("home")
        self.assertEqual(auth.ACCOUNT, "personal")
        self.assertEqual(backends.API_KEY, "")
        self.assertNotEqual(path, app.history_file_path())
        self.assertEqual(backends.ollama_host(), "http://localhost:1111")
        self.assertNotIn(
            "sk-test", (self.root / "connections" / "home.json").read_text()
        )
        self.assertFalse(backends.CONFIG_FILE.exists())

    def test_slash_switch_drops_messages_and_rolls_back_failure(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
        messages = [{"role": "user", "content": "private"}]
        with patch.object(backends, "load_model", return_value=None):
            app.handle_slash_command("/connection mini", messages, None)
        self.assertFalse(messages)
        messages.append({"role": "user", "content": "new"})
        with (
            patch.object(backends, "load_model", side_effect=ValueError("no account")),
            self.assertRaises(ValueError),
        ):
            app.handle_slash_command("/connection chatgpt", messages, None)
        self.assertEqual((manager.ACTIVE, backends.BACKEND), ("mini", "ollama"))
        self.assertTrue(messages)

    def test_slash_switch_keeps_everything_when_it_cannot_finish(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
            manager.command(["connect", "other", "--backend", "ollama"])
        kept = {"role": "user", "content": "for mini"}
        messages = []
        with (
            patch.object(backends, "load_model", return_value=None),
            redirect_stdout(io.StringIO()),
        ):
            app.handle_slash_command("/connection mini", messages, None)
        messages.append(kept)
        backends.USAGE.session_calls = 3
        for failure in (
            patch.object(app, "_read_view", side_effect=ValueError("unreadable")),
            patch.object(backends, "load_model", side_effect=SystemExit(1)),
        ):
            with (
                patch.object(backends, "load_model", return_value=None),
                failure,
                self.assertRaises(ValueError),
            ):
                app.handle_slash_command("/connection other", messages, None)
            self.assertEqual((manager.ACTIVE, backends.BACKEND), ("mini", "ollama"))
            self.assertEqual(messages, [kept])
            self.assertEqual(backends.USAGE.session_calls, 3)
            self.assertEqual(
                app.history_file_path(),
                self.root / "history" / (manager.history_key() + ".json"),
            )

    def test_slash_switch_resumes_each_connection_history(self):
        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
            manager.command(["connect", "other", "--backend", "ollama"])
        first = {"role": "user", "content": "for mini"}
        second = {"role": "user", "content": "for other"}
        messages = []
        with (
            patch.object(backends, "load_model", return_value=None),
            redirect_stdout(io.StringIO()),
        ):
            app.handle_slash_command("/connection mini", messages, None)
            messages.append(first)
            app.handle_slash_command("/connection other", messages, None)
            self.assertEqual(messages, [])
            messages.append(second)
            app.handle_slash_command("/connection mini", messages, None)
            self.assertEqual(messages, [first])
            app.handle_slash_command("/connection other", messages, None)
            self.assertEqual(messages, [second])

    def test_slash_switch_resumes_latest_store_session(self):
        class Store:
            def __init__(self):
                self.sessions, self.rows = {}, {}

            def latest_session(self, workspace):
                return self.sessions.get(workspace)

            def new_session(self, workspace, backend, model):
                self.sessions[workspace] = len(self.sessions) + 1
                return self.sessions[workspace]

            def save(self, session, messages):
                self.rows[session] = list(messages)

            def load(self, session):
                return list(self.rows.get(session, []))

        with redirect_stdout(io.StringIO()):
            manager.command(["connect", "mini", "--backend", "ollama"])
            manager.command(["connect", "other", "--backend", "ollama"])
        first = {"role": "user", "content": "for mini"}
        messages = []
        store = Store()
        with (
            patch.object(backends, "load_model", return_value=None),
            patch.object(app, "_STORE", store),
            patch.object(app, "_SESSION_ID", store.new_session("start", "", "")),
            redirect_stdout(io.StringIO()),
        ):
            app.handle_slash_command("/connection mini", messages, None)
            mini = app._SESSION_ID
            messages.append(first)
            app.handle_slash_command("/connection other", messages, None)
            self.assertEqual(messages, [])
            self.assertNotEqual(app._SESSION_ID, mini)
            app.handle_slash_command("/connection mini", messages, None)
            self.assertEqual((app._SESSION_ID, messages), (mini, [first]))

    def test_auth_reset_needs_a_terminal_and_the_account_name(self):
        def run(answer, tty=True, outcome="unreadable"):
            with (
                patch.object(manager.sys.stdin, "isatty", return_value=tty),
                patch("builtins.input", return_value=answer),
                patch.object(auth, "reset", return_value=outcome) as reset,
                redirect_stdout(io.StringIO()) as out,
            ):
                try:
                    manager.command(["auth", "reset", "chatgpt", "--account", "team"])
                except ValueError as err:
                    return reset.call_count, str(err)
                return reset.call_args.args, out.getvalue()

        self.assertEqual(run("team", tty=False)[0], 0)
        self.assertEqual(run("yes"), (0, "Reset cancelled"))
        called, said = run("team")
        self.assertEqual(called, ("team",))
        self.assertIn("was not revoked", said)
        self.assertIn("wrencode login chatgpt --account team", said)
        self.assertIn("Saved conversations stay on disk", said)
        self.assertIn("could not be confirmed", run("team", outcome="unconfirmed")[1])
        self.assertIn("already signed out", run("team", outcome="none")[1])
        self.assertIn("was revoked", run("team", outcome="confirmed")[1])
        with (
            patch.object(manager.sys.stdin, "isatty", return_value=True),
            patch.object(auth, "reset") as reset,
            self.assertRaises(ValueError),
        ):
            manager.command(["auth", "reset", "chatgpt", "--account", ""])
        reset.assert_not_called()
        for bad in (["auth", "reset"], ["auth", "status", "chatgpt"]):
            with self.assertRaises(ValueError):
                manager.command(bad)

    def test_reject_destinations(self):
        for host in (
            "https://u:pw@example.org",
            "http://remote",
            "https://mini/?token=secret",
        ):
            with self.assertRaises(ValueError):
                manager.command(
                    ["connect", "bad", "--backend", "ollama", "--host", host]
                )
        with self.assertRaises(ValueError):
            manager.command(
                [
                    "connect",
                    "bad",
                    "--backend",
                    "chatgpt",
                    "--host",
                    "https://example.org",
                ]
            )
        with self.assertRaises(ValueError):
            manager.select("../x")


class TestOAuthProtocol(Isolated):
    def test_callback_validation(self):
        prefix = "/auth/callback?state=ok&code=c"
        self.assertIsNone(auth._callback(prefix, "bad", ""))
        self.assertEqual(auth._callback(prefix, "ok", "issued"), ("c", "issued"))
        for path, client in (
            (prefix, ""),
            (prefix + "&client_id=dynamic_agent_client", ""),
            (prefix + "&client_id=b", "a"),
            (prefix + "&error=access_denied", "a"),
            (prefix + "&code=other", "a"),
        ):
            with self.assertRaises(ValueError):
                auth._callback(path, "ok", client)

    def test_bearer_is_not_plan_permission(self):
        with self.assertRaises(ValueError):
            auth._credentials({"scope": "openid email", "access_token": "x"}, {})

    def test_browser_loopback(self):
        requests = []

        def browser(url):
            params = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            requests.append(params)

            def visit():
                callback = params["redirect_uri"][0]
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(
                    callback
                    + "?state="
                    + params["state"][0]
                    + "&code=ok&client_id=issued",
                    timeout=5,
                ) as response:
                    response.read()

            threading.Thread(target=visit, daemon=True).start()
            return True

        with (
            patch.object(auth.webbrowser, "open", browser),
            patch.object(auth, "_request", return_value={}) as exchange,
        ):
            _, client, nonce = auth._browser("", "host")
        query = requests[0]
        self.assertEqual((client, nonce), ("issued", query["nonce"][0]))
        self.assertEqual(query["client_id"], [auth.DYNAMIC])
        form = exchange.call_args.args[1]
        self.assertEqual(form["client_id"], client)
        self.assertEqual(form["redirect_uri"], query["redirect_uri"][0])
        challenge = (
            base64.urlsafe_b64encode(
                hashlib.sha256(form["code_verifier"].encode()).digest()
            )
            .decode()
            .rstrip("=")
        )
        self.assertEqual(query["code_challenge"], [challenge])


@unittest.skipUnless(EXTRA, "requires chatgpt extra")
class TestSession(Isolated):
    def setUp(self):
        super().setUp()
        from cryptography.fernet import Fernet

        box = patch.object(
            storage, "cipher", return_value=Fernet(Fernet.generate_key())
        )
        box.start()
        self.addCleanup(box.stop)
        self.grant = {
            "access_token": "secret-access",
            "refresh_token": "secret-refresh",
            "id_token": "id",
            "scope": auth.SCOPE,
            "expires_in": 3600,
            "token_type": "Bearer",
        }

    def login(self):
        with (
            patch.object(
                auth, "_browser", return_value=(self.grant, "issued", "nonce")
            ),
            patch.object(auth, "_identity", return_value="original"),
        ):
            auth.login()

    def test_signed_identity(self):
        import jwt
        from cryptography.hazmat.primitives.asymmetric import rsa

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
        jwk["kid"] = "test"
        claims = {
            "iss": auth.ISSUER,
            "aud": "client",
            "sub": "user",
            "iat": int(time.time()),
            "exp": int(time.time()) + 600,
            "nonce": "nonce",
        }
        token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test"})
        with (
            patch.object(auth, "_endpoint", return_value="jwks"),
            patch.object(auth, "_request", return_value={"keys": [jwk]}),
        ):
            self.assertEqual(auth._identity(token, "client", "nonce"), "user")
            for client, nonce in (("bad", "nonce"), ("client", "bad")):
                with self.assertRaises(ValueError):
                    auth._identity(token, client, nonce)

    def test_unreadable_record_stays_and_names_its_file(self):
        self.login()
        path = self.root / "auth" / "default.json"
        path.write_text(json.dumps({"sealed": "not-a-token"}))
        for action in (self.login, auth.logout, lambda: auth.access("default")):
            with self.assertRaises(ValueError) as raised:
                action()
            self.assertIn(str(path), str(raised.exception))
            self.assertIn("auth reset chatgpt --account default", str(raised.exception))
        self.assertEqual(json.loads(path.read_text()), {"sealed": "not-a-token"})
        with patch.object(auth, "_request") as request:
            self.assertEqual(auth.reset(), "unreadable")  # nothing to revoke
            request.assert_not_called()
        self.assertFalse(path.exists())
        self.login()
        self.assertEqual(auth.access("default"), "secret-access")

    def test_reset_revokes_a_readable_session_and_drops_the_binding(self):
        self.login()
        path = self.root / "auth" / "default.json"
        with (
            patch.object(auth, "_endpoint", return_value="revoke"),
            patch.object(auth, "_request") as request,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(auth.reset(), "confirmed")
        self.assertEqual(request.call_args.args[1]["token"], "secret-refresh")
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            auth.reset()  # nothing stored any more
        with (
            patch.object(
                auth, "_browser", return_value=(self.grant, "issued", "nonce")
            ),
            patch.object(auth, "_identity", return_value="another"),
        ):
            auth.login()  # a different identity may register after a reset

    def test_reset_reports_what_happened_to_the_grant(self):
        path = self.root / "auth" / "default.json"
        self.login()
        with (
            patch.object(auth, "_endpoint", return_value="revoke"),
            patch.object(auth, "_request", side_effect=OSError("offline")),
            patch.object(auth.time, "sleep"),
        ):
            self.assertEqual(auth.reset(), "unconfirmed")
        self.assertFalse(path.exists())
        self.login()
        with (
            patch.object(auth, "_endpoint", return_value="revoke"),
            patch.object(auth, "_request"),
            redirect_stdout(io.StringIO()),
        ):
            auth.logout()
        with patch.object(auth, "_request") as request:
            self.assertEqual(auth.reset(), "none")
            request.assert_not_called()

    def test_reset_keeps_the_record_when_setup_fails(self):
        self.login()
        path = self.root / "auth" / "default.json"
        before, marker = path.read_text(), auth.epoch("default")
        (self.root / "auth" / ".host").write_text(json.dumps({"id": ""}))
        with self.assertRaises(ValueError) as raised:
            auth.reset()
        self.assertIn("host registration", str(raised.exception))
        self.assertEqual(path.read_text(), before)
        self.assertEqual(auth.epoch("default"), marker)

    def test_reset_holds_the_account_lock_until_the_record_is_gone(self):
        from filelock import FileLock, Timeout

        self.login()
        path = self.root / "auth" / "default.json"
        seen = []

        def revoke(record):
            try:
                with FileLock(str(path.with_suffix(".lock")), timeout=0):
                    seen.append("free")
            except Timeout:
                seen.append("held")
            return "confirmed"

        with patch.object(auth, "_revoke", side_effect=revoke):
            auth.reset()
        self.assertEqual(seen, ["held"])
        self.assertFalse(path.exists())

    def test_reset_starts_a_new_conversation_history(self):
        backends.BACKEND = "chatgpt"
        self.login()
        before = app.history_file_path()
        with (
            patch.object(auth, "_endpoint", return_value="revoke"),
            patch.object(auth, "_request"),
            redirect_stdout(io.StringIO()),
        ):
            auth.logout()
        self.login()
        self.assertEqual(app.history_file_path(), before)  # sign-out keeps it
        before.parent.mkdir(parents=True, exist_ok=True)
        before.write_text(json.dumps([{"role": "user", "content": "earlier"}]))
        with (
            patch.object(auth, "_endpoint", return_value="revoke"),
            patch.object(auth, "_request"),
        ):
            auth.reset()
        with (
            patch.object(
                auth, "_browser", return_value=(self.grant, "issued", "nonce")
            ),
            patch.object(auth, "_identity", return_value="another"),
            redirect_stdout(io.StringIO()),
        ):
            auth.login()
        after = app.history_file_path()
        self.assertNotEqual(after, before)
        self.assertEqual(app.load_history(), [])
        self.assertTrue(before.exists())  # the earlier conversation is kept

    def other(self, subject="another"):
        """Reset and register someone else, as a second wrencode process would."""
        pins = dict(auth._PINNED)
        with (
            patch.object(auth, "_endpoint", return_value="revoke"),
            patch.object(auth, "_request"),
            patch.object(
                auth, "_browser", return_value=(self.grant, "issued", "nonce")
            ),
            patch.object(auth, "_identity", return_value=subject),
            redirect_stdout(io.StringIO()),
        ):
            auth.reset()
            auth.login()
        auth._PINNED.clear()
        auth._PINNED.update(pins)

    def test_open_conversation_does_not_cross_a_reset(self):
        backends.BACKEND = "chatgpt"
        self.login()
        mine = app.history_file_path()
        open_messages = [{"role": "user", "content": "for the first account"}]
        self.other()
        # The open conversation keeps its own file and is never sent as the new account.
        app.save_history(open_messages)
        self.assertEqual(app.history_file_path(), mine)
        self.assertEqual(json.loads(mine.read_text()), open_messages)
        with patch.object(auth, "_request") as request:
            for rejected in ("", "secret-access"):  # first token and the 401 retry
                with self.assertRaises(ValueError) as raised:
                    auth.access("default", rejected)
                self.assertIn("changed while this conversation", str(raised.exception))
            request.assert_not_called()
        # Reopening the connection is the way on, with the new account's empty history.
        auth.reopen("default")
        self.assertNotEqual(app.history_file_path(), mine)
        self.assertEqual(app.load_history(), [])
        self.assertEqual(auth.access("default"), "secret-access")

    def test_slash_connection_reopens_an_account_reset_elsewhere(self):
        with redirect_stdout(io.StringIO()):
            manager.command(
                ["connect", "work", "--backend", "chatgpt", "--model", "gpt-test"]
            )
        self.login()
        for alias in ("chatgpt", "work"):
            with (
                self.subTest(alias=alias),
                redirect_stderr(io.StringIO()),
                patch.object(  # the catalog lookup signs in first, as it really does
                    responses,
                    "models",
                    side_effect=lambda: [auth.access(auth.ACCOUNT) and "gpt-test"],
                ),
            ):
                first = {"role": "user", "content": "for the first account"}
                messages = []
                with redirect_stdout(io.StringIO()):
                    app.handle_slash_command("/connection " + alias, messages, None)
                messages.append(first)
                mine, number = app._history_workspace(), app._SESSION_ID
                self.other()
                with self.assertRaises(ValueError):
                    auth.access("default")  # the open conversation is refused
                # A reopen that cannot finish leaves the open conversation as it was.
                with (
                    patch.object(app, "_read_view", side_effect=ValueError("no")),
                    self.assertRaises(ValueError),
                ):
                    app.handle_slash_command("/connection " + alias, messages, None)
                self.assertEqual((messages, app._history_workspace()), ([first], mine))
                with self.assertRaises(ValueError):
                    auth.access("default")
                # Reopening works, saves the old conversation where it belongs
                # and continues as the new registration with its own history.
                with redirect_stdout(io.StringIO()):
                    app.handle_slash_command("/connection " + alias, messages, None)
                self.assertEqual(messages, [])
                self.assertNotEqual(app._history_workspace(), mine)
                self.assertEqual(app._STORE.load(number, mine), [first])
                self.assertEqual(auth.access("default"), "secret-access")

    def test_session_files_follow_the_registration(self):
        first = {"role": "user", "content": "for the first account"}
        with (
            patch.object(history, "open_store", return_value=None),
            patch.multiple(app, _STORE=None, _SESSION_ID=None, _WORKSPACE=None),
            patch.object(responses, "models", return_value=["gpt-test"]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.login()
            backends.BACKEND = "chatgpt"
            messages = app._start_history()
            mine = app._history_workspace()
            messages.append(first)
            app.save_history(messages)
            self.other()
            # Still open: saves stay with the first registration's sessions.
            messages.append(first)
            app.save_history(messages)
            self.assertEqual(app._history_workspace(), mine)
            app.handle_slash_command("/connection chatgpt", messages, None)
            self.assertEqual(messages, [])
            self.assertNotEqual(app._history_workspace(), mine)
            self.assertEqual(app._STORE.sessions(app._history_workspace()), [])
            self.assertEqual(app._STORE.load(1, mine), [first, first])
            # A restart as the new registration lists nothing of the first one.
            auth._PINNED.clear()
            manager.ACTIVE = ""
            self.assertEqual(app._start_history(), [])
            out = io.StringIO()
            with redirect_stdout(out):
                app.handle_slash_command("/sessions", [], None)
                app.handle_slash_command("/search first", [], None)
            self.assertNotIn("for the first account", out.getvalue())

    def test_damaged_marker_never_restores_earlier_history(self):
        backends.BACKEND = "chatgpt"
        self.login()
        earlier = app.history_file_path()
        app.save_history([{"role": "user", "content": "earlier"}])
        self.other()
        marker = self.root / "auth" / "default.epoch"
        for damaged in ('{"id": ""}', '{"wrong": "field"}', "{broken", '{"id": "x"}'):
            marker.write_text(damaged)
            auth._PINNED.clear()
            for action in (app.history_file_path, lambda: auth.access("default")):
                with self.assertRaises(ValueError) as raised:
                    action()
                self.assertIn("auth reset chatgpt", str(raised.exception))
        marker.unlink()  # a record that names a registration needs its marker
        auth._PINNED.clear()
        with self.assertRaises(ValueError):
            auth.access("default")
        self.assertEqual(json.loads(earlier.read_text())[0]["content"], "earlier")

    def test_new_registration_without_a_reset_starts_a_new_history(self):
        backends.BACKEND = "chatgpt"
        self.login()
        first = app.history_file_path()
        (self.root / "auth" / "default.json").unlink()  # removed by hand, no reset
        auth._PINNED.clear()
        with (
            patch.object(
                auth, "_browser", return_value=(self.grant, "issued", "nonce")
            ),
            patch.object(auth, "_identity", return_value="another"),
            redirect_stdout(io.StringIO()),
        ):
            auth.login()
        self.assertNotEqual(app.history_file_path(), first)

    def test_registration_from_before_markers_still_works(self):
        backends.BACKEND = "chatgpt"
        self.login()
        path = self.root / "auth" / "default.json"
        with auth._locked("default") as (_, _, record):
            record.pop("registration")
            storage.save(path, record)
        path.with_suffix(".epoch").unlink()
        auth._PINNED.clear()
        self.assertEqual(auth.access("default"), "secret-access")
        self.assertEqual(auth.epoch("default"), "")

    def test_refresh_rotates_once_and_logout_retains_binding(self):
        self.grant["expires_in"] = 1
        self.login()
        self.assertNotIn("secret", (self.root / "auth" / "default.json").read_text())
        rotated = {
            **self.grant,
            "refresh_token": "rotated",
            "access_token": "next",
            "expires_in": 3600,
        }
        with (
            patch.object(auth, "_request", return_value=rotated) as request,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            self.assertEqual(
                list(pool.map(auth.access, ["default", "default"])), ["next", "next"]
            )
            request.assert_called_once()
            self.assertNotIn("scope", request.call_args.args[1])
        with (
            patch.object(auth, "_request", return_value={}) as revoke,
            patch.object(auth, "_endpoint", return_value="url"),
        ):
            auth.logout()
            self.assertEqual(revoke.call_args.args[1]["token"], "rotated")
        with auth._locked("default") as (_, _, record):
            self.assertEqual(record["client_id"], "issued")
            self.assertNotIn("refresh_token", record)
        with self.assertRaises(ValueError):
            auth.access("default")

    def test_invalid_identity_does_not_replace_account(self):
        self.login()
        with (
            patch.object(
                auth, "_browser", return_value=(self.grant, "issued", "nonce")
            ),
            patch.object(auth, "_identity", return_value="different"),
            self.assertRaises(ValueError),
        ):
            auth.login()
        self.assertEqual(auth.access("default"), "secret-access")

    def test_transient_and_permanent_failures(self):
        self.login()
        with (
            patch.object(auth, "_request", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            auth.access("default", "secret-access")
        self.assertEqual(auth.access("default"), "secret-access")
        with (
            patch.object(auth, "_request", side_effect=auth.Expired),
            self.assertRaises(auth.Expired),
        ):
            auth.access("default", "secret-access")
        with self.assertRaises(ValueError):
            auth.access("default")


def stream(event):
    return io.BytesIO(("data: " + json.dumps(event) + "\n\n").encode())


class TestResponses(Isolated):
    def test_real_loop_with_tool_and_usage(self):
        (self.root / "example").write_text("answer")
        os.environ.update(BACKEND="chatgpt", MODEL="model", WRENCODE_PRICE="1,2")
        tool = {
            "type": "function_call",
            "namespace": "wrencode",
            "call_id": "c",
            "name": "read",
            "arguments": '{"path":"example"}',
        }
        msg = {"type": "message", "content": [{"type": "output_text", "text": "done"}]}
        replies = [
            stream(
                {
                    "type": "response.completed",
                    "response": {
                        "output": [item],
                        "usage": {"input_tokens": 11, "output_tokens": 5},
                    },
                }
            )
            for item in (tool, msg)
        ]
        with (
            patch.object(auth, "access", return_value="secret"),
            patch.object(responses, "open_url", side_effect=replies) as post,
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            code = app.run_headless(
                "read example",
                "json",
                required_tools=("read",),
                extensions=False,
                max_turns=3,
            )
        self.assertEqual(code, 0, (out.getvalue(), err.getvalue()))
        result = json.loads(out.getvalue())
        self.assertTrue(result["completion"]["passed"])
        self.assertEqual(result["usage"]["input_tokens"], 22)
        self.assertNotIn("cost_usd", result)
        self.assertNotIn("secret", out.getvalue() + err.getvalue())
        request = post.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        body = json.loads(request.data)
        self.assertTrue(body["stream"])
        self.assertFalse(body["store"])
        self.assertFalse(
            {"temperature", "max_output_tokens", "previous_response_id"} & body.keys()
        )
        self.assertEqual(body["tools"][0]["type"], "namespace")
        self.assertEqual(body["input"][-1]["call_id"], "c")
        self.assertIn("answer", body["input"][-1]["output"])

    def test_no_partial_success_or_api_key_fallback(self):
        for event in (
            {"type": "response.failed"},
            {"type": "response.incomplete"},
            {"type": "response.output_text.delta", "delta": "done"},
        ):
            with (
                patch.object(auth, "access", return_value="secret"),
                patch.object(responses, "open_url", return_value=stream(event)),
                self.assertRaises(ValueError),
            ):
                responses.generate("id", "system", [], [])

    def test_retry_401_once_and_filter_models(self):
        data = {
            "models": [
                {"slug": "good", "visibility": "list"},
                {"slug": "hidden", "visibility": "hide"},
            ]
        }
        error = urllib.error.HTTPError("url", 401, "denied", {}, io.BytesIO())
        with (
            patch.object(auth, "access", side_effect=["old", "new"]) as access,
            patch.object(
                responses,
                "open_url",
                side_effect=[error, io.BytesIO(json.dumps(data).encode())],
            ) as get,
        ):
            self.assertEqual(responses.models(), ["good"])
            access.assert_called_with("default", rejected="old")
            self.assertEqual(
                get.call_args.args[0].get_header("Authorization"), "Bearer new"
            )
