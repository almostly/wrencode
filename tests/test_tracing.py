"""Trace privacy, bounded recording and cleanup after headless errors."""

from __future__ import annotations

import io
import json
import time
import unittest
from unittest import mock

from wrencode import app, backends, configure
from wrencode.sampling import Sampling
from wrencode.tracing import ToolTrace


class TestTracing(unittest.TestCase):
    def test_metadata_omits_content_and_records_cancellation(self):
        trace = ToolTrace("metadata")
        trace.record(
            "write", {"content": "secret"}, "cancelled: secret", time.monotonic(), "1"
        )
        self.assertNotIn("secret", repr(trace.events))
        self.assertEqual(trace.events[0]["status"], "cancelled")

    def test_content_and_event_counts_are_bounded(self):
        trace = ToolTrace("content", limit=1)
        trace.record("read", {"path": "a" * 17000}, "x" * 17000, time.monotonic(), "")
        trace.record("read", {}, "ok", time.monotonic(), "")
        self.assertTrue(trace.events[0]["truncated"])
        self.assertEqual(len(trace.events[0]["result"]), 16000)
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.dropped, 1)

    def test_headless_failure_restores_run_options(self):
        before = (app._SAMPLING, app._ALLOWED_TOOLS, app._TRACE, app._INSTRUCTIONS)
        output = io.StringIO()
        with (
            mock.patch.object(
                configure,
                "resolve_configuration",
                side_effect=ValueError("configuration failed"),
            ),
            mock.patch.object(app, "_setup_permissions"),
            mock.patch.object(app.ui, "HEADLESS", False),
            mock.patch("sys.stdout", output),
            mock.patch("sys.stderr", io.StringIO()),
        ):
            code = app.run_headless(
                "test",
                "json",
                sampling=Sampling(0.4),
                allowed_tools=(),
                trace="content",
                extensions=False,
            )
        self.assertEqual(code, 1)
        self.assertEqual(
            (app._SAMPLING, app._ALLOWED_TOOLS, app._TRACE, app._INSTRUCTIONS), before
        )
        self.assertEqual(json.loads(output.getvalue())["tool_trace"], [])

    def test_respond_in_same_batch_is_traced_as_rejected(self):
        calls = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "1",
                                "type": "function",
                                "function": {
                                    "name": "respond",
                                    "arguments": '{"answer":"early"}',
                                },
                            },
                            {
                                "id": "2",
                                "type": "function",
                                "function": {
                                    "name": "write",
                                    "arguments": '{"path":"bad","content":"bad"}',
                                },
                            },
                        ],
                    }
                }
            ]
        }
        output = io.StringIO()
        with (
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(app, "_setup_permissions"),
            mock.patch.object(app.ui, "HEADLESS", False),
            mock.patch.object(backends, "BACKEND", "openai"),
            mock.patch.object(backends, "load_model"),
            mock.patch.object(backends, "get_response", return_value=json.dumps(calls)),
            mock.patch("sys.stdout", output),
            mock.patch("sys.stderr", io.StringIO()),
        ):
            app.run_headless(
                "test",
                "json",
                1,
                {"type": "object"},
                allowed_tools=(),
                trace="metadata",
                extensions=False,
                instructions="test",
            )
        trace = json.loads(output.getvalue())["tool_trace"]
        self.assertEqual(
            [(t["tool"], t["status"]) for t in trace],
            [("respond", "error"), ("write", "error")],
        )

    def test_sdk_rejects_controls_it_cannot_enforce(self):
        for options in (
            {"allowed_tools": ()},
            {"trace": "metadata"},
            {"sampling": Sampling(0.5)},
        ):
            output = io.StringIO()
            with (
                mock.patch.object(configure, "resolve_configuration"),
                mock.patch.object(app, "_setup_permissions"),
                mock.patch.object(app, "_setup_mcp"),
                mock.patch.object(app, "_setup_memory"),
                mock.patch.object(app, "build_system_prompt", return_value="system"),
                mock.patch.object(app.ui, "HEADLESS", False),
                mock.patch.object(backends, "BACKEND", backends.AGENT_SDK_BACKEND),
                mock.patch.object(backends, "load_model"),
                mock.patch.object(app.agent_sdk, "AgentSDKSession") as sdk,
                mock.patch("sys.stdout", output),
                mock.patch("sys.stderr", io.StringIO()),
            ):
                code = app.run_headless("test", "json", **options)
            self.assertEqual(code, 1)
            self.assertIn("aren't supported", json.loads(output.getvalue())["error"])
            sdk.assert_not_called()
