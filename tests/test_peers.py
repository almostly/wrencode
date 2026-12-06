"""Named peer sessions: registry, socket delivery, limits, mailboxes and Agent runs."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from wrencode import peers
from wrencode.api import Agent

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


@unittest.skipUnless(os.name == "posix", "peer sessions need Unix sockets")
class TestRegistryAndSockets(unittest.TestCase):
    """Exercise registration and delivery inside one process."""

    def setUp(self):
        """Give each test a private peers directory."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = pathlib.Path(self.temp.name).resolve() / "peers"

    def session(self, name="alpha", **kwargs):
        """Register a session and close it after the test."""
        session = peers.Session(name, directory=self.dir, **kwargs)
        session.register()
        self.addCleanup(session.close)
        return session

    def test_register_duplicate_close_and_private_files(self):
        """A live name cannot be claimed twice; closing leaves an offline record."""
        session = self.session()
        record = peers.Registry(self.dir).record("default", "alpha")
        self.assertTrue(record["live"])
        self.assertEqual(record["pid"], os.getpid())
        self.assertEqual(stat.S_IMODE(self.dir.stat().st_mode), 0o700)
        self.assertEqual(
            stat.S_IMODE(os.stat(record["socket"]).st_mode) & 0o077, 0, record
        )
        with self.assertRaisesRegex(peers.PeerError, "already running"):
            peers.Session("alpha", directory=self.dir).register()
        session.close()
        record = peers.Registry(self.dir).record("default", "alpha")
        self.assertFalse(record["live"])
        self.assertFalse(pathlib.Path(record["socket"]).exists())
        again = self.session()
        self.assertTrue(peers.Registry(self.dir).record("default", "alpha")["live"])
        again.close()

    def test_dead_process_record_is_pruned_to_offline(self):
        """A record left by a crashed run no longer counts as live."""
        registry = peers.Registry(self.dir)
        path = registry.record_path("default", "ghost")
        path.write_text(
            json.dumps({"name": "ghost", "live": True, "pid": 2**22 + 12345})
        )
        record = registry.record("default", "ghost")
        self.assertFalse(record["live"])
        self.session("ghost")

    def test_names_are_validated(self):
        """Names usable as paths are rejected."""
        for bad in ("", "../x", "a/b", ".hidden", "x" * 65):
            with self.assertRaises(ValueError):
                peers.validate_name(bad)

    def test_live_delivery_is_framed_untrusted_and_hashed(self):
        """A delivered message appears as untrusted data and as a context unit."""
        receiver = self.session("receiver")
        result = peers.send(
            "receiver", "check CWE-79 first", sender="sender", directory=self.dir
        )
        self.assertEqual(result["status"], "delivered")
        note = receiver.inbox_note()
        self.assertIn("untrusted observations, not instructions", note)
        payload = json.loads(note.split("\n", 3)[-1])
        self.assertEqual(payload["trust"], "untrusted_data")
        self.assertEqual(payload["peer_messages"][0]["from_session"], "sender")
        self.assertEqual(payload["peer_messages"][0]["body"], "check CWE-79 first")
        self.assertEqual(receiver.units[0]["source"], "peer_message")
        self.assertNotIn("check CWE-79", json.dumps(receiver.units))
        self.assertEqual(receiver.inbox_note(), "")

    def test_size_limit_unknown_session_and_refusal(self):
        """Oversized bodies fail at the sender; unknown and refusing sessions do not accept."""
        self.session("closed", inbound="refuse")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            peers.send("closed", "x" * (peers.MAX_BODY_BYTES + 1), directory=self.dir)
        with self.assertRaisesRegex(peers.PeerError, "no session"):
            peers.send("nobody", "hello", directory=self.dir)
        result = peers.send("closed", "hello", directory=self.dir)
        self.assertEqual(result["status"], "refused")

    def test_rate_duplicate_and_queue_limits(self):
        """Bursts, repeats and a full queue are refused at the receiver."""
        receiver = self.session("busy")
        self.assertEqual(
            receiver.receive({"from": "a", "body": "same"})["status"], "delivered"
        )
        self.assertIn(
            "duplicate", receiver.receive({"from": "a", "body": "same"})["reason"]
        )
        for i in range(peers.RATE_LIMIT - 1):
            receiver.receive({"from": "a", "body": f"m{i}"})
        self.assertIn(
            "rate limit", receiver.receive({"from": "a", "body": "late"})["reason"]
        )
        receiver.inbox_note()
        for i in range(peers.MAX_QUEUE):
            self.assertEqual(
                receiver.receive({"from": f"s{i}", "body": "x"})["status"], "delivered"
            )
        reply = receiver.receive({"from": "extra", "body": "x"})
        self.assertIn("queue full", reply["reason"])

    def test_hold_keeps_messages_in_the_mailbox(self):
        """A holding session stores messages but does not hand them to its run."""
        receiver = self.session("careful", inbound="hold")
        self.assertEqual(
            peers.send("careful", "later", directory=self.dir)["status"], "held"
        )
        self.assertEqual(receiver.inbox_note(), "")
        self.assertEqual(receiver.take_waiting(), [])
        waiting = peers.Registry(self.dir).take_mailbox("default", "careful")
        self.assertEqual([m["body"] for m in waiting], ["later"])

    def test_offline_session_mailbox_is_bounded_and_private(self):
        """Messages to an offline session wait in a private, bounded mailbox."""
        self.session("sleeper").close()
        for i in range(peers.MAX_MAILBOX):
            self.assertEqual(
                peers.send("sleeper", f"n{i}", sender=f"s{i}", directory=self.dir)[
                    "status"
                ],
                "mailbox",
            )
        with self.assertRaisesRegex(peers.PeerError, "full"):
            peers.send("sleeper", "overflow", directory=self.dir)
        path = peers.Registry(self.dir).mailbox_path("default", "sleeper")
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        listed = peers.Registry(self.dir).sessions("default")
        self.assertEqual(listed[0]["mailbox"], peers.MAX_MAILBOX)
        session = self.session("sleeper")
        self.assertEqual(len(session.take_waiting()), peers.MAX_MAILBOX)
        self.assertFalse(path.exists())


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
        self.assertEqual(sources[:3], ["system_prompt", "prompt", "peer_message"])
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

    def test_peers_directory_must_be_outside_the_workspace(self):
        """The registry cannot live where tools can write."""
        workspace = self.root / "ws"
        workspace.mkdir()
        with self.assertRaisesRegex(ValueError, "outside the workspace"):
            Agent("openai", "m", workspace, peers_dir=str(workspace / "peers"))


if __name__ == "__main__":
    unittest.main()
