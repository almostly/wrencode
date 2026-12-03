"""Direct Tinker requests preserve limits, tools and conversation state."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from wrencode import __version__, backends, configure, processes


class TestTinker(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(
            os.environ,
            {"TINKER_API_KEY": "tinker-fixture", "OPENAI_API_KEY": "unrelated-fixture"},
            clear=True,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in (
            "BACKEND",
            "MODEL",
            "API_KEY",
            "API_BASE",
            "ANTHROPIC_WORKSPACE_ID",
        ):
            value = getattr(backends, name)
            self.addCleanup(setattr, backends, name, value)
        config = mock.patch.object(backends, "load_config", return_value={})
        config.start()
        self.addCleanup(config.stop)
        backends.apply_backend("tinker")
        self.response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ]
        }

    def test_direct_endpoint_key_and_picker(self):
        self.assertEqual(
            backends.API_BASE,
            "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions",
        )
        self.assertEqual(backends.API_KEY, "tinker-fixture")
        self.assertEqual(backends.MODEL, "thinkingmachines/Inkling-2-Mini")
        self.assertIn("tinker", configure.available_backends())
        self.assertIn(backends.MODEL, configure.list_models_for_backend("tinker"))
        self.assertIn("tinker", backends.STREAMING_BACKENDS)
        self.assertNotIn("TINKER_API_KEY", processes.child_environment())
        del os.environ["TINKER_API_KEY"]
        backends.apply_backend("tinker")
        self.assertEqual(backends.API_KEY, "")

    def test_honest_user_agent_and_credentials_follow_current_provider(self):
        expected = {
            "Content-Type": "application/json",
            "Authorization": "Bearer tinker-fixture",
            "User-Agent": f"wrencode/{__version__}",
        }
        self.assertEqual(backends._openai_headers(), expected)
        backends.apply_backend("openai")
        self.assertEqual(
            backends._openai_headers(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer unrelated-fixture",
            },
        )
        backends.apply_backend("tinker")
        self.assertEqual(backends._openai_headers(), expected)

    def test_token_limit_applies_to_agent_and_one_shot(self):
        with (
            mock.patch.object(
                backends, "_http_post", return_value=self.response
            ) as post,
            mock.patch.dict(os.environ, {"TINKER_REASONING_EFFORT": "low"}),
        ):
            backends.get_response(
                [{"role": "user", "content": "hello"}],
                "system",
                None,
                [("read", "Read", {"type": "object"})],
            )
            url, payload, headers = post.call_args.args
            self.assertEqual(url, backends.API_BASE)
            self.assertEqual(headers["Authorization"], "Bearer tinker-fixture")
            self.assertEqual(headers["User-Agent"], f"wrencode/{__version__}")
            self.assertEqual(payload["max_completion_tokens"], backends.MAX_TOKENS)
            self.assertNotIn("max_tokens", payload)
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertEqual(payload["tools"][0]["function"]["name"], "read")
            self.assertEqual(
                backends.complete("system", "hello", max_tokens=47), "done"
            )
            self.assertEqual(post.call_args.args[1]["max_completion_tokens"], 47)
            self.assertNotIn("max_tokens", post.call_args.args[1])

    def test_production_url_and_checkpoint_model_preserved(self):
        model = (
            "thinkingmachines/Inkling-2-Mini;tinker://fixture/sampler_weights/000001"
        )
        with mock.patch.dict(
            os.environ,
            {
                "TINKER_BASE_URL": "https://inference.thinkingmachines.dev/prod/oai/api/v1/"
            },
        ):
            backends.apply_backend("tinker", model=model)
        self.assertEqual(backends.MODEL, model)
        self.assertEqual(
            backends.API_BASE,
            "https://inference.thinkingmachines.dev/prod/oai/api/v1/chat/completions",
        )

    def test_stream_preserves_reasoning_and_native_tool_results(self):
        events = iter(
            [
                {"choices": [{"delta": {"reasoning_content": "fixture reasoning "}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "reasoning_content": "continued",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call1",
                                        "function": {
                                            "name": "read",
                                            "arguments": '{"path":"file.txt"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 8}},
            ]
        )
        shown = []
        with (
            mock.patch.object(backends, "STREAM", True),
            mock.patch.object(backends, "_http_stream", return_value=events) as stream,
        ):
            raw = json.loads(
                backends.get_response(
                    [{"role": "user", "content": "read"}],
                    "system",
                    None,
                    [],
                    on_text=shown.append,
                )
            )
        self.assertEqual(shown, [])
        self.assertEqual(
            stream.call_args.args[2]["User-Agent"], f"wrencode/{__version__}"
        )
        self.assertEqual(
            stream.call_args.args[2]["Authorization"], "Bearer tinker-fixture"
        )
        self.assertEqual(
            stream.call_args.args[1]["max_completion_tokens"], backends.MAX_TOKENS
        )
        self.assertTrue(stream.call_args.args[1]["stream_options"]["include_usage"])
        text, calls = backends._parse_native_response(raw)
        messages = []
        backends._append_assistant(messages, text, calls, raw)
        backends._append_tool_results(messages, [(calls[0], "observed")])
        sent = backends._to_openai_messages(messages)
        self.assertEqual(sent[0]["reasoning_content"], "fixture reasoning continued")
        self.assertEqual(sent[1]["tool_call_id"], "call1")

    def test_stream_error_cannot_be_reported_as_completion(self):
        events = iter([{"error": {"message": "fixture stream failure"}}])
        with self.assertRaisesRegex(RuntimeError, "stream failure"):
            backends._stream_openai(events, lambda text: None)
