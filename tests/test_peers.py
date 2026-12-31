"""Named peer sessions: registry, socket delivery, limits, mailboxes and Agent runs."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import importlib.util
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from wrencode import peers
from wrencode.api import Agent

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def _has_cryptography():
    """Return whether the encryption extra is installed."""
    return importlib.util.find_spec("cryptography") is not None


@unittest.skipUnless(os.name == "posix", "peer sessions need Unix sockets")
class TestRegistryAndMailboxes(unittest.TestCase):
    """Exercise registration, durable mailboxes and limits."""

    def setUp(self):
        """Give each test a private peers directory and a controllable clock."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = pathlib.Path(self.temp.name).resolve() / "peers"
        self.clock = [1_000_000.0]
        patcher = mock.patch.object(peers, "_now", lambda: self.clock[0])
        patcher.start()
        self.addCleanup(patcher.stop)

    def session(self, name="alpha", **kwargs):
        """Register a session and close it after the test."""
        session = peers.Session(name, directory=self.dir, **kwargs)
        session.register()
        self.addCleanup(session.close)
        return session

    def send(self, to, body, **kwargs):
        """Send through the test directory."""
        return peers.send(to, body, directory=self.dir, **kwargs)

    def waiting(self, name):
        """Count messages waiting in a mailbox."""
        box = peers.Registry(self.dir).mailbox_path("default", name)
        return len([p for p in box.glob("*.json") if not p.name.startswith(".")])

    def child(self, code):
        """Start a Python child that imports wrencode from this checkout."""
        source = str(pathlib.Path(peers.__file__).resolve().parents[1])
        path = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
        return subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(code)],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": path},
        )

    def test_register_duplicate_close_and_private_files(self):
        """A live name cannot be claimed twice; closing releases it."""
        session = self.session()
        record = peers.Registry(self.dir).record("default", "alpha")
        self.assertTrue(record["live"])
        self.assertEqual(record["pid"], os.getpid())
        self.assertEqual(stat.S_IMODE(self.dir.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(record["socket"]).st_mode) & 0o077, 0)
        with self.assertRaisesRegex(peers.PeerError, "already running"):
            peers.Session("alpha", directory=self.dir).register()
        session.close()
        record = peers.Registry(self.dir).record("default", "alpha")
        self.assertFalse(record["live"])
        self.assertFalse(pathlib.Path(record["socket"]).exists())
        self.session()
        self.assertTrue(peers.Registry(self.dir).record("default", "alpha")["live"])

    def test_register_leaves_the_process_umask_alone(self):
        """Registering never changes the umask, which other threads rely on."""
        with mock.patch.object(
            os, "umask", side_effect=AssertionError("umask changed")
        ):
            self.session()
        record = peers.Registry(self.dir).record("default", "alpha")
        self.assertEqual(stat.S_IMODE(os.stat(record["socket"]).st_mode), 0o600)

    def test_failed_registration_removes_its_socket(self):
        """A failure after bind closes the socket, frees the name and leaves no path."""
        with (
            mock.patch.object(
                pathlib.Path, "chmod", side_effect=OSError("chmod failed")
            ),
            self.assertRaises(OSError),
        ):
            peers.Session("alpha", directory=self.dir).register()
        path = peers.Registry(self.dir).socket_path("default", "alpha")
        self.assertFalse(path.exists())
        self.session()

    def test_failed_listener_start_releases_the_name(self):
        """A listener that cannot start frees the name and removes the socket."""
        with (
            mock.patch.object(
                peers.threading.Thread, "start", side_effect=RuntimeError("no thread")
            ),
            self.assertRaises(RuntimeError),
        ):
            peers.Session("alpha", directory=self.dir).register()
        path = peers.Registry(self.dir).socket_path("default", "alpha")
        self.assertFalse(path.exists())
        self.assertFalse(peers.Registry(self.dir).live("default", "alpha"))
        self.session()

    def test_concurrent_registrations_have_one_winner(self):
        """Threads racing for one name end with exactly one registration."""
        barrier = threading.Barrier(8)
        outcomes = []

        def claim():
            """Wait for the others, then try to register."""
            session = peers.Session("race", directory=self.dir)
            barrier.wait()
            try:
                session.register()
            except peers.PeerError:
                outcomes.append(None)
            else:
                outcomes.append(session)

        threads = [threading.Thread(target=claim) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        winners = [s for s in outcomes if s is not None]
        self.assertEqual(len(winners), 1)
        winners[0].close()

    def test_lock_is_released_when_a_run_is_killed(self):
        """A killed run frees its name and returns the messages it had taken."""
        self.session("crash").close()
        for i in range(2):
            self.send("crash", f"note {i}", sender=f"s{i}")
        child = self.child(
            f"""
            import time
            from wrencode import peers
            session = peers.Session("crash", directory={str(self.dir)!r})
            session.register()
            print(len(session.take_waiting()), flush=True)
            time.sleep(60)
            """
        )
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertEqual(child.stdout.readline().strip(), "2")
        self.assertTrue(peers.Registry(self.dir).live("default", "crash"))
        self.assertEqual(self.waiting("crash"), 0)
        child.kill()
        child.wait()
        child.stdout.close()
        self.assertFalse(peers.Registry(self.dir).live("default", "crash"))
        again = self.session("crash")
        bodies = [m["body"] for m in again.take_waiting()]
        self.assertEqual(bodies, ["note 0", "note 1"])

    def test_two_processes_racing_for_one_name(self):
        """Separate processes registering the same name get one winner."""
        code = f"""
            import time
            from wrencode import peers
            session = peers.Session("shared", directory={str(self.dir)!r})
            try:
                session.register()
            except peers.PeerError:
                print("busy", flush=True)
            else:
                print("ok", flush=True)
                time.sleep(2)
                session.close()
            """
        children = [self.child(code) for _ in range(2)]
        answers = sorted(child.communicate(timeout=30)[0].strip() for child in children)
        self.assertEqual(answers, ["busy", "ok"])

    def test_names_are_validated(self):
        """Names usable as paths are rejected."""
        for bad in ("", "../x", "a/b", ".hidden", "x" * 65):
            with self.assertRaises(ValueError):
                peers.validate_name(bad)

    def test_live_delivery_is_framed_untrusted_and_hashed(self):
        """A delivered message appears as untrusted data and as a context unit."""
        receiver = self.session("receiver")
        result = self.send("receiver", "check CWE-79 first", sender="sender")
        self.assertEqual(result["status"], "delivered")
        self.assertTrue(receiver.woken.wait(5))
        note = receiver.inbox_note()
        self.assertIn("untrusted observations, not instructions", note)
        payload = json.loads(note.split("\n", 3)[-1])
        self.assertEqual(payload["trust"], "untrusted_data")
        self.assertEqual(payload["peer_messages"][0]["from_session"], "sender")
        self.assertEqual(payload["peer_messages"][0]["body"], "check CWE-79 first")
        self.assertEqual(receiver.units[0]["source"], "peer_message")
        self.assertNotIn("check CWE-79", json.dumps(receiver.units))
        self.assertEqual(receiver.inbox_note(), "")

    def test_size_limit_counts_utf8_bytes(self):
        """A body under the character limit but over the byte limit is rejected."""
        self.session("sized")
        body = "\u00e9" * (peers.MAX_BODY_BYTES // 2 + 1)
        self.assertLess(len(body), peers.MAX_BODY_BYTES)
        with self.assertRaisesRegex(ValueError, "UTF-8 bytes"):
            self.send("sized", body)
        largest = "\u00e9" * (peers.MAX_BODY_BYTES // 2)
        self.assertEqual(self.send("sized", largest)["status"], "delivered")

    def test_unknown_and_refusing_sessions(self):
        """Unknown sessions raise and refusing sessions store nothing."""
        self.session("closed", inbound="refuse")
        with self.assertRaisesRegex(peers.PeerError, "no session"):
            self.send("nobody", "hello")
        self.assertEqual(self.send("closed", "hello")["status"], "refused")
        self.assertEqual(self.waiting("closed"), 0)

    def test_rate_and_duplicate_limits_with_a_fixed_clock(self):
        """Every message in a burst is accepted until the limit, then refused."""
        self.session("busy")
        for i in range(peers.RATE_LIMIT):
            self.assertEqual(
                self.send("busy", f"m{i}", sender="a")["status"], "delivered"
            )
        self.assertIn("rate limit", self.send("busy", "late", sender="a")["reason"])
        self.assertEqual(self.send("busy", "late", sender="b")["status"], "delivered")
        self.clock[0] += peers.RATE_WINDOW + 1
        self.assertEqual(self.send("busy", "next", sender="a")["status"], "delivered")
        self.assertIn("duplicate", self.send("busy", "next", sender="a")["reason"])
        self.clock[0] += peers.DUPLICATE_WINDOW + 1
        self.assertEqual(self.send("busy", "next", sender="a")["status"], "delivered")

    def test_offline_limits_and_refusals_use_no_quota(self):
        """Offline deposits obey the same limits; a refused message can be retried."""
        self.session("sleeper").close()
        for i in range(peers.MAX_MAILBOX):
            sent = self.send("sleeper", f"n{i}", sender=f"s{i}")
            self.assertEqual(sent["status"], "mailbox")
        refused = self.send("sleeper", "overflow", sender="late")
        self.assertIn("full", refused["reason"])
        box = peers.Registry(self.dir).mailbox_path("default", "sleeper")
        self.assertEqual(stat.S_IMODE(box.stat().st_mode), 0o700)
        for path in box.glob("*.json"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(peers.Registry(self.dir).sessions("default")[0]["mailbox"], 50)
        self.assertEqual(
            len(peers.Registry(self.dir).take_mailbox("default", "sleeper")), 50
        )
        self.assertEqual(
            self.send("sleeper", "overflow", sender="late")["status"], "mailbox"
        )
        for i in range(peers.RATE_LIMIT):
            self.assertEqual(
                self.send("sleeper", f"q{i}", sender="r")["status"], "mailbox"
            )
        self.assertIn(
            "rate limit", self.send("sleeper", "q-last", sender="r")["reason"]
        )

    def test_retries_with_one_id_are_stored_once(self):
        """Resending a message id never creates a second copy, even after it is read."""
        self.session("idem").close()
        message_id = "0b6f0f9e-6d3c-4a8e-9a65-0e1f2c3d4e5f"
        first = self.send("idem", "once", message_id=message_id)
        self.assertNotIn("duplicate", first)
        again = self.send("idem", "once", message_id=message_id)
        self.assertTrue(again["duplicate"])
        self.assertEqual(self.waiting("idem"), 1)
        self.assertEqual(
            len(peers.Registry(self.dir).take_mailbox("default", "idem")), 1
        )
        self.assertTrue(self.send("idem", "once", message_id=message_id)["duplicate"])
        self.assertEqual(self.waiting("idem"), 0)

    def test_unfinished_run_returns_messages_even_to_a_full_mailbox(self):
        """Messages a run took come back when it fails, beyond the capacity limit."""
        receiver = self.session("worker")
        for i in range(3):
            self.send("worker", f"t{i}", sender=f"t{i}")
        self.assertEqual(len(receiver.take_waiting()), 3)
        for i in range(peers.MAX_MAILBOX):
            self.send("worker", f"f{i}", sender=f"f{i}")
        receiver.close()
        self.assertEqual(self.waiting("worker"), peers.MAX_MAILBOX + 3)

    def test_completed_run_consumes_its_messages(self):
        """A finished run removes what it read; later runs do not see it again."""
        receiver = self.session("done")
        self.send("done", "read me", sender="x")
        self.assertEqual(len(receiver.take_waiting()), 1)
        receiver.finish(True)
        receiver.close()
        again = self.session("done")
        self.assertEqual(again.take_waiting(), [])

    def test_hold_keeps_messages_in_the_mailbox(self):
        """A holding session stores messages but does not hand them to its run."""
        receiver = self.session("careful", inbound="hold")
        self.assertEqual(self.send("careful", "later")["status"], "held")
        self.assertEqual(receiver.inbox_note(), "")
        self.assertEqual(receiver.take_waiting(), [])
        waiting = peers.Registry(self.dir).take_mailbox("default", "careful")
        self.assertEqual([m["body"] for m in waiting], ["later"])

    @unittest.skipUnless(_has_cryptography(), "needs the encryption extra")
    def test_encrypted_mailbox_and_key_failures_are_refusals(self):
        """Encrypted sessions store ciphertext; a missing or bad key refuses the send."""
        key = pathlib.Path(self.temp.name) / "storage.key"
        key.write_text(base64.urlsafe_b64encode(os.urandom(32)).decode())
        with mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": str(key)}):
            receiver = self.session("vault")
            self.assertTrue(receiver.encrypted)
            self.assertEqual(self.send("vault", "secret body")["status"], "delivered")
            box = peers.Registry(self.dir).mailbox_path("default", "vault")
            stored = "".join(p.read_text() for p in box.glob("*.json"))
            self.assertNotIn("secret body", stored)
            self.assertEqual(
                [m["body"] for m in receiver.take_waiting()], ["secret body"]
            )
        with mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": ""}):
            refused = self.send("vault", "plain")
        self.assertEqual(refused["status"], "refused")
        self.assertIn("WRENCODE_STORAGE_KEY_FILE", refused["reason"])
        broken = pathlib.Path(self.temp.name) / "broken.key"
        broken.write_text("not a key")
        with mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": str(broken)}):
            self.assertEqual(self.send("vault", "plain")["status"], "refused")
        self.assertTrue(receiver._thread.is_alive())


@unittest.skipUnless(os.name == "posix", "peer sessions need Unix sockets")
class TestAgentSessions(unittest.TestCase):
    """Run real workers against a deterministic local provider."""

    def setUp(self):
        """Start a provider that replies through self.reply."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.dir = self.root / "peers"
        self.requests = []
        self.lock = threading.Lock()
        self.reply = lambda body: self.call("respond", {"answer": "done"})
        owner = self

        class Handler(BaseHTTPRequestHandler):
            """Record each request and return the configured reply."""

            def do_POST(self):
                """Answer one chat-completions request."""
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with owner.lock:
                    owner.requests.append(body)
                data = json.dumps(owner.reply(body)).encode()
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, *args):
                """Keep test output quiet."""

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()

        def stop():
            """Shut the provider down."""
            self.server.shutdown()
            self.server.server_close()
            thread.join()

        self.addCleanup(stop)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"

    def agent(self, model="one", **kwargs):
        """Build an Agent with its own workspace and the test peers directory."""
        workspace = self.root / model
        workspace.mkdir(exist_ok=True)
        (workspace / "case.txt").write_text(model)
        return Agent(
            "openai",
            model,
            workspace,
            api_key=f"key-{model}",
            api_base=self.url,
            peers_dir=str(self.dir),
            **kwargs,
        )

    @staticmethod
    def call(name, args):
        """One native tool call in chat-completions format."""
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{name}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    def test_no_session_keeps_existing_behaviour(self):
        """Without a session nothing registers and no peer tools are offered."""
        result = self.agent().run("Answer", schema=SCHEMA)
        self.assertFalse(result.is_error)
        self.assertEqual(result.session, "")
        self.assertEqual(result.context_units, ())
        names = {t["function"]["name"] for t in self.requests[0].get("tools", [])}
        self.assertFalse(names & {"list_agents", "send_message"})
        self.assertFalse(self.dir.exists())
        with self.assertRaisesRegex(ValueError, "session name"):
            self.agent(tools=("send_message",)).run("x", schema=SCHEMA)

    def test_mailbox_reaches_the_next_run_with_context_units(self):
        """A message left for an offline session is framed into its next prompt."""
        reviewer = self.agent("reviewer", session="reviewer")
        self.assertEqual(reviewer.run("First", schema=SCHEMA).session, "reviewer")
        sent = peers.send(
            "reviewer", "look at CVE-2026-1", sender="analyst", directory=self.dir
        )
        self.assertEqual(sent["status"], "mailbox")
        self.requests.clear()
        result = reviewer.run("Second", schema=SCHEMA)
        first = self.requests[0]["messages"][-1]["content"]
        self.assertIn("look at CVE-2026-1", first)
        self.assertIn("untrusted", first)
        sources = [unit["source"] for unit in result.context_units]
        self.assertEqual(sources[:2], ["prompt", "peer_message"])
        self.assertIn("system_prompt", sources)
        self.assertEqual(reviewer.run("Third", schema=SCHEMA).is_error, False)
        self.assertNotIn("look at CVE-2026-1", json.dumps(self.requests[-1]))
        self.assertNotIn("CVE-2026-1", json.dumps(result.context_units))

    def test_live_message_arrives_between_tool_calls(self):
        """A message sent during a run joins the next tool result as untrusted data."""

        def reply(body):
            """Read once, message the live session, then answer."""
            tool_turns = [m for m in body["messages"] if m["role"] == "tool"]
            if not tool_turns:
                peers.send(
                    "live", "extra evidence", sender="helper", directory=self.dir
                )
                return self.call("read", {"path": "case.txt"})
            return self.call("respond", {"answer": "done"})

        self.reply = reply
        result = self.agent("live", session="live").run("Go", schema=SCHEMA)
        self.assertFalse(result.is_error)
        tool_text = next(
            m["content"] for m in self.requests[-1]["messages"] if m["role"] == "tool"
        )
        self.assertIn("extra evidence", tool_text)
        self.assertIn("from_session", tool_text)
        sources = {unit["source"] for unit in result.context_units}
        self.assertTrue({"tool_result", "peer_message"} <= sources)

    def test_send_message_needs_a_permission_rule(self):
        """Headless sends are declined without message(<peer>); deny rules win."""
        target = peers.Session("target", directory=self.dir)
        target.register()
        self.addCleanup(target.close)

        def reply(body):
            """Try one send, then answer."""
            if not [m for m in body["messages"] if m["role"] == "tool"]:
                return self.call("send_message", {"to": "target", "body": "hi"})
            return self.call("respond", {"answer": "done"})

        self.reply = reply
        tools = ("send_message", "list_agents")
        result = self.agent("a", session="a", tools=tools).run(
            "x", schema=SCHEMA, trace="metadata"
        )
        self.assertEqual(result.tool_trace[0]["status"], "cancelled")
        denied = self.agent(
            "b",
            session="b",
            tools=tools,
            allow=("message(*)",),
            deny=("message(target)",),
        ).run("x", schema=SCHEMA, trace="metadata")
        self.assertEqual(denied.tool_trace[0]["status"], "cancelled")
        allowed = self.agent(
            "c", session="c", tools=tools, allow=("message(target)",)
        ).run("x", schema=SCHEMA, trace="content")
        self.assertIn('"status"', allowed.tool_trace[0]["result"])
        self.assertNotIn("cancelled", allowed.tool_trace[0]["status"])

    def test_concurrent_run_with_the_same_session_is_refused(self):
        """A second live run under one name raises before any request."""
        holder = peers.Session("busy", directory=self.dir)
        holder.register()
        self.addCleanup(holder.close)
        with self.assertRaisesRegex(peers.PeerError, "already running"):
            self.agent("busy", session="busy").run("x", schema=SCHEMA)
        self.assertEqual(self.requests, [])
        result = self.agent("busy", session="busy").run(
            "x", schema=SCHEMA, session="busy-2"
        )
        self.assertEqual(result.session, "busy-2")

    def test_peers_directory_must_be_outside_the_workspace_when_used(self):
        """The registry cannot live where tools can write, but only matters with peers."""
        workspace = self.root / "ws"
        workspace.mkdir()
        inside = str(workspace / "peers")
        Agent("openai", "m", workspace, peers_dir=inside)
        with self.assertRaisesRegex(ValueError, "outside the workspace"):
            Agent("openai", "m", workspace, peers_dir=inside, session="s")
        plain = Agent("openai", "m", workspace, api_base=self.url, peers_dir=inside)
        with self.assertRaisesRegex(ValueError, "outside the workspace"):
            plain.run("x", schema=SCHEMA, session="s")

    def test_peer_fields_follow_the_existing_positional_fields(self):
        """Existing positional arguments keep binding to the same fields."""
        names = [f.name for f in dataclasses.fields(Agent)]
        self.assertEqual(
            names[13:19],
            [
                "anthropic_workspace_id",
                "session",
                "peers_namespace",
                "peers_dir",
                "inbound",
                "profile",
            ],
        )

    def test_worker_registration_conflict_raises(self):
        """A name taken after the caller's check still raises PeerError."""
        holder = peers.Session("late", directory=self.dir)
        holder.register()
        self.addCleanup(holder.close)
        agent = self.agent("late", session="late")
        patcher = mock.patch.object(peers.Registry, "record", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        with self.assertRaisesRegex(peers.PeerError, "already running"):
            agent.run("x", schema=SCHEMA)
        self.assertEqual(self.requests, [])

    def test_failed_run_returns_taken_messages(self):
        """A run that ends in error leaves its messages for the next run."""
        reviewer = self.agent("flaky", session="flaky")
        reviewer.run("First", schema=SCHEMA)
        peers.send("flaky", "keep me", sender="x", directory=self.dir)
        self.reply = lambda body: self.call("read", {"path": "case.txt"})
        result = reviewer.run("Second", schema=SCHEMA, max_turns=1)
        self.assertTrue(result.is_error)
        self.assertIn("keep me", json.dumps(self.requests[-1]))
        listed = peers.Registry(self.dir).sessions("default")
        self.assertEqual(listed[0]["mailbox"], 1)

    @unittest.skipUnless(_has_cryptography(), "needs the encryption extra")
    def test_storage_key_reaches_the_worker(self):
        """An encrypted mailbox is readable by a run configured through the environment."""
        key = self.root / "storage.key"
        key.write_text(base64.urlsafe_b64encode(os.urandom(32)).decode())
        with mock.patch.dict(os.environ, {"WRENCODE_STORAGE_KEY_FILE": str(key)}):
            reviewer = self.agent("sealed", session="sealed")
            reviewer.run("First", schema=SCHEMA)
            self.assertTrue(
                peers.Registry(self.dir).record("default", "sealed")["encrypted"]
            )
            sent = peers.send("sealed", "sealed note", sender="x", directory=self.dir)
            self.assertEqual(sent["status"], "mailbox")
            self.requests.clear()
            reviewer.run("Second", schema=SCHEMA)
        self.assertIn("sealed note", json.dumps(self.requests[0]))


if __name__ == "__main__":
    unittest.main()
