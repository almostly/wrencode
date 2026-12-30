"""Live progress with a real isolated worker and a deterministic in-process provider."""

from __future__ import annotations

import contextlib
import pathlib
import tempfile
import threading
import time
import unittest
from unittest import mock

from wrencode.api import Agent, AgentCancelled, AgentResult, RunEvent
from wrencode.completion import CompletionGate
from wrencode.tracing import Timeline
from wrencode.verification import PythonVerification

# Gate the first reply on the consumer observing model.started. A replay of
# the timeline at the end of the run would time out before producing any data.
_PROVIDER = """
import time
from pathlib import Path
from wrencode import backends

def reply(*args, **kwargs):
    while not Path("ready").exists():
        time.sleep(0.01)
    if Path("verify").exists():
        return {"choices": [{"message": {"role":"assistant", "content": None, "tool_calls": [
            {"id":"1","type":"function","function":{"name":"respond","arguments":'{"answer":"ok"}'}}
        ]}}]}
    return next(replies)

replies = iter([
    {"choices": [{"message": {"role":"assistant", "content": None, "tool_calls": [
        {"id":"1","type":"function","function":{"name":"read","arguments":'{"path":"file"}'}}
    ]}}], "usage":{"prompt_tokens":12, "completion_tokens":4}},
    {"choices": [{"message": {"role":"assistant", "content":"done"}}]},
])
backends._openai_request = reply
main()
"""


class TestEvents(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name).resolve()
        (self.root / "file").write_text("private contents")
        self.agent = Agent("openai", "one", self.root, api_key="key-one")
        spawn = Agent._spawn

        def offline(agent, payload, bootstrap, timeout, cancel):
            return spawn(
                agent,
                payload,
                bootstrap.removesuffix("main()") + _PROVIDER,
                timeout,
                cancel,
            )

        patch = mock.patch.object(Agent, "_spawn", offline)
        patch.start()
        self.addCleanup(patch.stop)

    def test_progress_precedes_response_with_telemetry_and_trace_off(self):
        with contextlib.closing(
            self.agent.stream("read file", telemetry=False, timeout=10)
        ) as events:
            self.assertEqual(next(events), RunEvent("run.started", "one"))
            self.assertEqual(next(events), RunEvent("model.started", "one"))
            (self.root / "ready").touch()
            rest = list(events)
        self.assertEqual(
            [event.type for event in rest],
            [
                "model.completed",
                "tool.started",
                "tool.completed",
                "model.started",
                "model.completed",
                "run.completed",
            ],
        )
        self.assertEqual(rest[0].input_tokens, 12)
        self.assertEqual(rest[1].name, "read")
        self.assertGreaterEqual(rest[2].duration, 0)
        self.assertEqual(rest[2].status, "returned")
        self.assertIsInstance(rest[-1].result, AgentResult)
        self.assertEqual(rest[-1].result.result, "done")
        self.assertEqual(rest[-1].result.tool_trace, ())
        self.assertEqual(rest[-1].result.summary["tool_calls"], 1)
        self.assertNotIn("private contents", repr(rest))
        self.assertNotIn("key-one", repr(rest))

    def test_close_cancels_waiting_worker(self):
        events = self.agent.stream("read file", telemetry=False, timeout=10)
        with contextlib.closing(events):
            self.assertEqual(next(events).type, "run.started")
            self.assertEqual(next(events).type, "model.started")
            started = time.monotonic()
        self.assertLess(time.monotonic() - started, 8)

    def test_spending_threshold_prevents_second_request(self):
        agent = Agent("openai", "gpt-4o", self.root, api_key="key-one")
        (self.root / "ready").touch()
        events = list(agent.stream("read", max_cost=0.000001, telemetry=False))
        self.assertEqual(events[-1].result.stop_reason, "max_cost")
        self.assertTrue(events[-1].result.is_error)
        self.assertEqual(sum(event.type == "model.started" for event in events), 1)
        for limit in (False, 0, float("inf"), -1):
            with self.assertRaises(ValueError):
                agent.run("read", max_cost=limit)

    def test_errors_propagate(self):
        with self.assertRaises(ValueError):
            list(self.agent.stream(" "))
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(AgentCancelled):
            list(self.agent.stream("read", cancel=cancel, telemetry=False))
        with self.assertRaises(TimeoutError):
            list(self.agent.stream("read", timeout=0.1, telemetry=False))

    def test_verification_failure_reaches_consumer(self):
        workspace = self.root / "work"
        workspace.mkdir()
        (workspace / "ready").touch()
        (workspace / "verify").touch()
        checks = self.root / "checks.py"
        checks.write_text("pass")
        # A missing candidate fails the snapshot before a Docker request.
        gate = CompletionGate(
            verification=PythonVerification(
                image="sha256:" + "a" * 64, checks=str(checks)
            )
        )
        agent = Agent(
            "openai", "one", workspace, api_key="key-one", completion_gate=gate
        )
        events = list(
            agent.stream(
                "answer",
                max_turns=1,
                telemetry=False,
                schema={
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                },
            )
        )
        checks = [e for e in events if e.type == "verification.completed"]
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].name, "final")
        self.assertFalse(checks[0].passed)
        self.assertTrue(events[-1].result.is_error)

    def test_verification_is_live_even_when_timeline_full(self):
        events = []
        timeline = Timeline(limit=0)
        timeline.enabled = True
        timeline.publish = events.append
        timeline.verification(time.monotonic(), False, "preview")
        self.assertEqual(events[0].type, "verification.completed")
        self.assertFalse(events[0].passed)
        self.assertEqual(timeline.dropped, 1)
