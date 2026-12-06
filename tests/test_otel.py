"""OpenTelemetry spans for Agent runs, emitted in the caller from the worker's timeline."""

from __future__ import annotations

import contextlib
import json
import pathlib
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
except ImportError:  # the extra is optional; CI's bare interpreters skip these tests
    trace = None

from wrencode import backends, otel
from wrencode.api import Agent, AgentCancelled
from wrencode.tracing import Timeline

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}
EXPORTER = None
PROVIDER_NOTE = ""


def setUpModule():
    """Attach an in-memory exporter to the process's SDK provider, installing one if none is set."""
    global EXPORTER, PROVIDER_NOTE
    if trace is None:
        return
    EXPORTER = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        # OpenTelemetry accepts one global provider per process; set it only if none is.
        trace.set_tracer_provider(TracerProvider())
        provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
    else:
        PROVIDER_NOTE = (
            f"a non-SDK tracer provider is already installed: {type(provider).__name__}"
        )


def call(name, args):
    """An OpenAI-format reply with one tool call and usage."""
    return {
        "model": "served-model",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


@unittest.skipIf(trace is None, "opentelemetry-sdk is not installed")
class TestTelemetry(unittest.TestCase):
    def setUp(self):
        """Serve a read-then-respond conversation and clear recorded spans."""
        if PROVIDER_NOTE:
            self.skipTest(PROVIDER_NOTE)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        (self.root / "case.txt").write_text("secret contents")
        EXPORTER.clear()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                """Reply with read first, then respond once a tool result is present."""
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen = any(m["role"] == "tool" for m in body["messages"])
                reply = (
                    call("respond", {"answer": "ok"})
                    if seen
                    else call("read", {"path": "case.txt"})
                )
                data = json.dumps(reply).encode()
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
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
        self.agent = Agent("openai", "one", self.root, api_key="key-one", api_base=url)

    def spans(self):
        """Finished spans by name."""
        return {s.name: s for s in EXPORTER.get_finished_spans()}

    def test_run_nests_model_and_tool_spans_under_the_callers_span(self):
        """One invoke_agent span under the caller's span, with chat and execute_tool children."""
        tracer = trace.get_tracer("test")
        with tracer.start_as_current_span("case") as case:
            result = self.agent.run("Read case.txt", schema=SCHEMA)
        self.assertFalse(result.is_error)
        spans = self.spans()
        root = spans["invoke_agent wrencode"]
        self.assertEqual(root.parent.span_id, case.get_span_context().span_id)
        chats = [s for s in EXPORTER.get_finished_spans() if s.name == "chat one"]
        self.assertEqual(len(chats), 2)
        for chat in chats:
            self.assertEqual(chat.parent.span_id, root.context.span_id)
            self.assertEqual(chat.attributes["gen_ai.usage.input_tokens"], 10)
            self.assertEqual(chat.attributes["gen_ai.response.model"], "served-model")
            self.assertEqual(
                tuple(chat.attributes["gen_ai.response.finish_reasons"]),
                ("tool_calls",),
            )
            self.assertLessEqual(root.start_time, chat.start_time)
            self.assertLessEqual(chat.end_time, root.end_time)
        tool = spans["execute_tool read"]
        self.assertEqual(tool.attributes["gen_ai.tool.name"], "read")
        self.assertEqual(root.attributes["gen_ai.usage.output_tokens"], 10)
        self.assertNotIn("gen_ai.tool.call.result", tool.attributes)

    def test_content_appears_only_with_content_trace(self):
        """Tool arguments and results are exported only when trace is content."""
        self.agent.run("Read case.txt", schema=SCHEMA, trace="content")
        tool = self.spans()["execute_tool read"]
        self.assertIn("secret contents", tool.attributes["gen_ai.tool.call.result"])

    def test_disabled_telemetry_emits_nothing(self):
        """telemetry=False leaves the provider untouched."""
        self.agent.run("Read case.txt", schema=SCHEMA, telemetry=False)
        self.assertEqual(EXPORTER.get_finished_spans(), ())

    def test_timeout_still_ends_the_agent_span_with_an_error(self):
        """A run that raises still exports its invoke_agent span, marked as an error."""
        with (
            mock.patch.object(Agent, "_spawn", side_effect=TimeoutError("slow")),
            self.assertRaises(TimeoutError),
        ):
            self.agent.run("Read case.txt", schema=SCHEMA)
        root = self.spans()["invoke_agent wrencode"]
        self.assertEqual(root.status.status_code, trace.StatusCode.ERROR)
        self.assertEqual(root.attributes["error.type"], "TimeoutError")

    def test_cancelled_before_start_emits_an_error_span(self):
        """A run whose cancellation is already set still exports its span as an error."""
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(AgentCancelled):
            self.agent.run("Read case.txt", schema=SCHEMA, cancel=cancel)
        root = self.spans()["invoke_agent wrencode"]
        self.assertEqual(root.status.status_code, trace.StatusCode.ERROR)
        self.assertEqual(root.attributes["error.type"], "AgentCancelled")

    def test_unknown_usage_is_not_reported_as_zero(self):
        """Without usage from any response, the run span has no token totals."""
        otel.emit(
            backend="openai",
            model="one",
            start_ns=1,
            end_ns=2,
            data={"stop_reason": "done", "timeline": [], "timeline_usage": {}},
        )
        root = self.spans()["invoke_agent wrencode"]
        self.assertNotIn("gen_ai.usage.input_tokens", root.attributes)
        self.assertNotIn("gen_ai.usage.output_tokens", root.attributes)

    def test_requested_telemetry_needs_the_api(self):
        """Asking for telemetry without opentelemetry-api fails clearly."""
        with (
            mock.patch.object(otel, "available", return_value=False),
            self.assertRaises(ValueError),
        ):
            self.agent.run("Read case.txt", schema=SCHEMA, telemetry=True)


class TestTimelineRecording(unittest.TestCase):
    """Timeline bookkeeping that needs no tracer provider."""

    def setUp(self):
        """Give each test an enabled timeline in place of the global one."""
        self.timeline = Timeline(limit=1)
        self.timeline.enabled = True
        patcher = mock.patch.object(backends, "TIMELINE", self.timeline)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_token_totals_include_events_beyond_the_bound(self):
        """Dropped chat events still count towards the run's token totals."""
        for _ in range(3):
            self.timeline.model(0.0, input_tokens=10, output_tokens=5)
        snap = self.timeline.snapshot()
        self.assertEqual(len(snap["timeline"]), 1)
        self.assertEqual(snap["timeline_dropped"], 2)
        self.assertEqual(
            snap["timeline_usage"], {"input_tokens": 30, "output_tokens": 15}
        )

    def test_overlapping_requests_keep_their_own_start_times(self):
        """A second thread's request does not overwrite the first one's start time."""
        self.timeline.limit = 10
        first_started, second_done = threading.Event(), threading.Event()

        def first():
            """Start, wait for the other request to finish, then record."""
            backends.USAGE.begin_call()
            first_started.set()
            second_done.wait(5)
            backends._record_usage({"usage": {"input_tokens": 1, "output_tokens": 1}})

        def second():
            """Start after the first and record at once."""
            first_started.wait(5)
            time.sleep(0.05)
            backends.USAGE.begin_call()
            backends._record_usage({"usage": {"input_tokens": 1, "output_tokens": 1}})
            second_done.set()

        threads = [threading.Thread(target=first), threading.Thread(target=second)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        late, early = self.timeline.events  # the second request finishes first
        self.assertLess(early["start_ns"], late["start_ns"])
        self.assertGreater(early["end_ns"] - early["start_ns"], 40_000_000)

    def test_one_shot_completions_are_timed(self):
        """complete(), used for compaction, starts its own request clock."""
        saved = (backends.BACKEND, backends.MODEL, backends.API_KEY, backends.API_BASE)
        self.addCleanup(lambda: setattr(backends, "BACKEND", saved[0]))
        self.addCleanup(lambda: setattr(backends, "MODEL", saved[1]))
        self.addCleanup(lambda: setattr(backends, "API_KEY", saved[2]))
        self.addCleanup(lambda: setattr(backends, "API_BASE", saved[3]))
        backends.apply_backend("anthropic", model="claude-x", api_key="sk-t")

        def slow_post(url, payload, headers):
            """Answer after a measurable delay."""
            time.sleep(0.05)
            return {
                "content": [{"type": "text", "text": "summary"}],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            }

        with mock.patch.object(backends, "_http_post", slow_post):
            backends.complete("sys", "user", max_tokens=16)
        (event,) = self.timeline.events
        self.assertGreater(event["end_ns"] - event["start_ns"], 40_000_000)


if __name__ == "__main__":
    unittest.main()
