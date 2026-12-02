"""Native tool schemas and result round-trips across compatible model providers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from wrencode import backends


class TestCompatibleTools(unittest.TestCase):
    """Keep provider tool requests structured rather than embedded in prose."""

    def test_malformed_native_arguments_fail_without_silent_completion(self):
        for arguments in ("{broken", "null", "[]", '"text"'):
            response = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "done",
                            "tool_calls": [
                                {
                                    "id": "bad",
                                    "function": {
                                        "name": "read",
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
            with (
                self.subTest(arguments=arguments),
                mock.patch.object(backends, "BACKEND", "openrouter"),
                self.assertRaisesRegex(ValueError, "malformed native"),
            ):
                backends._parse_native_response(response)

    def test_native_tool_request_and_result_roundtrip(self):
        tools = [
            (
                "read",
                "Read a workspace file",
                {"type": "object", "properties": {"path": {"type": "string"}}},
            )
        ]
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call1",
                                "type": "function",
                                "function": {
                                    "name": "read",
                                    "arguments": '{"path":"task.txt"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        for provider in ("openrouter", "ollama", "openai-compatible", "tinker"):
            with (
                self.subTest(provider=provider),
                mock.patch.object(backends, "BACKEND", provider),
                mock.patch.object(
                    backends, "_http_post", return_value=response
                ) as post,
            ):
                self.assertIn(provider, backends.NATIVE_TOOL_BACKENDS)
                raw = backends.get_response(
                    [{"role": "user", "content": "read task.txt"}],
                    "system",
                    None,
                    tools,
                )
                payload = post.call_args.args[1]
                self.assertEqual(payload["tools"][0]["function"]["name"], "read")
                text, calls = backends._parse_native_response(json.loads(raw))
                self.assertEqual(
                    (text, calls[0].name, calls[0].input),
                    ("", "read", {"path": "task.txt"}),
                )
                messages = [{"role": "user", "content": "read task.txt"}]
                backends._append_assistant(messages, text, calls, response)
                backends._append_tool_results(messages, [(calls[0], "observed-token")])
                backends.get_response(messages, "system", None, tools)
                sent = post.call_args.args[1]["messages"]
                self.assertEqual(
                    sent[-1],
                    {
                        "role": "tool",
                        "tool_call_id": "call1",
                        "content": "observed-token",
                    },
                )

    def test_legacy_mode_is_explicit_and_does_not_disable_other_native_backends(self):
        env = dict(os.environ, WRENCODE_NATIVE_TOOLS="0")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import tests; from wrencode import backends; print(','.join(sorted(backends.OPENAI_FORMAT_BACKENDS)))",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            result.stdout.strip(), "nanogpt,openai,openai-compatible,tinker"
        )
