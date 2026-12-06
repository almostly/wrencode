"""OpenTelemetry spans for Agent runs, emitted in the caller from the worker's timeline."""

from __future__ import annotations

import contextlib
import json
import pathlib
import tempfile
import threading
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

from wrencode import otel
from wrencode.api import Agent

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}
EXPORTER = None


def setUpModule():
    """Install one in-memory tracer provider for the module (OpenTelemetry allows one per process)."""
    global EXPORTER
    if trace is None:
        return
    EXPORTER = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
    trace.set_tracer_provider(provider)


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

    def test_requested_telemetry_needs_the_api(self):
        """Asking for telemetry without opentelemetry-api fails clearly."""
        with (
            mock.patch.object(otel, "available", return_value=False),
            self.assertRaises(ValueError),
        ):
            self.agent.run("Read case.txt", schema=SCHEMA, telemetry=True)


if __name__ == "__main__":
    unittest.main()
