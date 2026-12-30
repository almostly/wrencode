"""Profile configuration, request boundaries and bounded recovery without network I/O."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from wrencode import app, backends, profiles
from wrencode.api import Agent
from wrencode.budgets import CallBudget


class TestModelProfile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = pathlib.Path(tmp.name) / "profile.json"
        env = mock.patch.dict(os.environ, {"WRENCODE_PROFILE": str(self.path)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MODEL", None)
        os.environ.pop("WRENCODE_PRICE", None)
        state = mock.patch.multiple(
            backends,
            BACKEND="",
            MODEL="",
            API_KEY="",
            API_BASE="",
            ANTHROPIC_WORKSPACE_ID="",
            PROFILE=profiles.ModelProfile(),
            OPENAI_FORMAT_BACKENDS=backends.OPENAI_FORMAT_BACKENDS,
            NATIVE_TOOL_BACKENDS=backends.NATIVE_TOOL_BACKENDS,
            CONTEXT_TOKENS=backends.CONTEXT_TOKENS,
            USAGE=backends.Usage(),
            CALL_BUDGET=None,
        )
        state.start()
        self.addCleanup(state.stop)

    def apply(self, recovery=None, **options):
        self.path.write_text(json.dumps({"model": options, "recovery": recovery or {}}))
        backends.apply_backend("openai-compatible", model="small")

    @staticmethod
    def reply(content, **fields):
        return {
            "choices": [
                {"message": {"role": "assistant", "content": content, **fields}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1},
        }

    @staticmethod
    def turn(max_iters=5):
        return app.run_agent_turn(
            [{"role": "user", "content": "read x"}], "system", None, max_iters=max_iters
        )

    def test_qwen3_mode_stays_in_its_own_system_message(self):
        self.path.write_text(json.dumps({"model": {"reasoning": False}}))
        backends.apply_backend("ollama", model="qwen3:4b")
        original = {
            "messages": [
                {"role": "system", "content": "policy"},
                {"role": "user", "content": "task"},
            ]
        }
        result = backends._openai_payload(original)
        self.assertEqual(result["messages"][0]["content"], "policy\n/no_think")
        self.assertEqual(original["messages"][0]["content"], "policy")
        with self.assertRaises(ValueError):
            backends.apply_backend("ollama", model="other")

    def test_bad_profile_leaves_backend_unchanged(self):
        for options in (
            {"tools": "read"},
            {"reasoning": 1},
            {"context_window": False},
            {"tool_protocol": "unrecognized"},
            {"parallel_tool": True},
            {"name": "unexpected"},
            {"fallback_model": "small"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.apply(**options)
            self.assertEqual(backends.BACKEND, "")
        for recovery in (
            {"malformed_calls": -1},
            {"empty_responses": True},
            {"repeated_calls": 1},
        ):
            with self.subTest(recovery=recovery), self.assertRaises(ValueError):
                self.apply(recovery)

    @unittest.skipUnless(sys.version_info >= (3, 11), "tomllib requires 3.11")
    def test_toml(self):
        path = self.path.with_suffix(".toml")
        path.write_text('[model]\nname="small"\n[recovery]\nempty_responses=2')
        profile = profiles.load_profile(str(path))
        self.assertEqual((profile.name, profile.empty_responses), ("small", 2))

    def test_restrict_tools_for_prompts_dispatch_and_parallel_calls(self):
        self.apply(tools=["read", "write"], tool_protocol="xml")
        with (
            mock.patch.object(app, "_ALLOWED_TOOLS", frozenset({"read", "bash"})),
            mock.patch.object(app, "_INSTRUCTIONS", None),
            mock.patch.object(app, "_OUTPUT_SCHEMA", None),
            mock.patch.object(app, "agents_md_context", return_value="project rules"),
            mock.patch.object(app, "git_context", return_value=""),
            mock.patch.object(app, "_execute_tool") as execute,
        ):
            self.assertEqual([name for name, *_ in app.tool_specs()], ["read"])
            prompt = app.build_system_prompt()
            self.assertIn("project rules", prompt)
            self.assertIn("read:", prompt)
            self.assertNotIn("bash", prompt)
            self.assertIn("<tool_call>", prompt)
            self.assertIn("disabled", app.run_tool("bash", {}))
            self.assertIn("disabled", app.run_tool("write", {}))
            self.assertFalse(app._parallel_subagents_enabled())
            execute.assert_not_called()
        self.assertNotIn("openai-compatible", backends.NATIVE_TOOL_BACKENDS)
        os.environ.pop("WRENCODE_PROFILE")
        backends.apply_backend("openai-compatible")
        self.assertIn("openai-compatible", backends.NATIVE_TOOL_BACKENDS)
        self.assertIsNone(backends.PROFILE.tools)

    def test_profile_controls_payload(self):
        self.apply(
            name="small",
            tools=["read"],
            parallel_tools=False,
            reasoning=False,
            context_window=4096,
        )
        with mock.patch.object(
            backends, "_http_post", return_value=self.reply("done")
        ) as post:
            self.assertEqual(self.turn(), "done")
        payload = post.call_args.args[1]
        self.assertEqual([t["function"]["name"] for t in payload["tools"]], ["read"])
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertLessEqual(payload["max_tokens"], 1024)
        self.assertEqual(backends.CONTEXT_TOKENS, 4096)

    def test_fallback_is_local_to_turn_and_uses_same_budget(self):
        self.apply({"empty_responses": 2}, fallback_model="large")
        backends.CALL_BUDGET = CallBudget(4, 400)
        replies = [
            self.reply(""),
            self.reply(""),
            self.reply("done"),
            self.reply("done"),
        ]
        with (
            mock.patch.object(backends, "_http_post", side_effect=replies) as post,
            mock.patch.object(backends, "price_for", return_value=None) as price,
        ):
            self.assertEqual(self.turn(), "done")
            self.assertEqual(self.turn(), "done")
        self.assertEqual(backends.CALL_BUDGET.started, 4)
        self.assertEqual(
            [c.args[1]["model"] for c in post.call_args_list],
            ["small", "small", "large", "small"],
        )
        self.assertIn(mock.call("large"), price.call_args_list)

    def test_empty_reply_nudge_keeps_roles_alternating(self):
        self.apply({"empty_responses": 2})
        messages = [{"role": "user", "content": "read x"}]
        replies = [self.reply(""), self.reply("done")]
        with mock.patch.object(backends, "_http_post", side_effect=replies):
            self.assertEqual(app.run_agent_turn(messages, "system", None), "done")
        roles = [m["role"] for m in messages]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant"])

    def test_invalid_arguments_nudge_keeps_roles_alternating(self):
        self.apply({"malformed_calls": 2})
        messages = [{"role": "user", "content": "read x"}]
        call = {"id": "c1", "function": {"name": "read", "arguments": "{not json"}}
        replies = [self.reply("", tool_calls=[call]), self.reply("done")]
        with mock.patch.object(backends, "_http_post", side_effect=replies):
            self.assertEqual(app.run_agent_turn(messages, "system", None), "done")
        roles = [m["role"] for m in messages]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant"])

    def test_empty_and_malformed_retries_remain_bounded(self):
        self.apply({"empty_responses": 2, "malformed_calls": 0}, fallback_model="large")
        for reply, count, reason in [
            (self.reply(""), 3, "empty_response"),
            (self.reply("", refusal="declined"), 1, "empty_response"),
            (self.reply('{"name":"read","arguments":{}}'), 1, "malformed_tool_call"),
        ]:
            with (
                self.subTest(reason=reason),
                mock.patch.object(backends, "_http_post", return_value=reply) as post,
            ):
                self.assertEqual(self.turn(), reason)
                self.assertEqual(post.call_count, count)

    def test_repeated_results_stop(self):
        self.apply({"repeated_calls": 2})
        call = {"id": "r", "function": {"name": "read", "arguments": '{"path":"x"}'}}
        with (
            mock.patch.object(
                backends, "_http_post", return_value=self.reply("", tool_calls=[call])
            ) as post,
            mock.patch.object(app, "run_tool", return_value="observed"),
        ):
            self.assertEqual(self.turn(), "tool_errors")
            self.assertEqual(post.call_count, 2)

    def test_no_tools_omits_openai_tool_fields(self):
        self.apply(tools=[], parallel_tools=False)
        with mock.patch.object(
            backends, "_http_post", return_value=self.reply("done")
        ) as post:
            self.assertEqual(self.turn(), "done")
        payload = post.call_args.args[1]
        for field in ("tools", "tool_choice", "parallel_tool_calls"):
            self.assertNotIn(field, payload)

    def test_streamed_refusals_do_not_trigger_fallback(self):
        events = iter([{"choices": [{"delta": {"refusal": "declined"}}]}])
        reply = backends._stream_openai(events, lambda _: None)
        self.assertTrue(backends.is_refusal(reply))

    def test_malformed_fallback_respects_call_budget(self):
        self.apply(fallback_model="large")
        bad = self.reply(
            "", tool_calls=[{"id": "r", "function": {"name": "read", "arguments": "{"}}]
        )
        backends.CALL_BUDGET = CallBudget(2, 400)
        with (
            mock.patch.object(backends, "_http_post", return_value=bad) as post,
            mock.patch.object(app, "run_tool") as execute,
            self.assertRaisesRegex(RuntimeError, "budget exhausted"),
        ):
            self.turn()
        self.assertEqual(post.call_count, 2)
        execute.assert_not_called()

    def test_reject_ambiguous_fallback_price(self):
        os.environ["WRENCODE_PRICE"] = "0,0"
        with self.assertRaisesRegex(ValueError, "WRENCODE_PRICE"):
            self.apply(fallback_model="large")

    def test_worker_loads_only_explicit_profile(self):
        self.path.write_text('{"model":{"name":"wrong"}}')
        agent = Agent(
            "openai",
            "small",
            self.path.parent,
            api_key="test-key",
            profile=str(self.path),
        )
        result = agent.run("Read x", max_turns=1)
        self.assertTrue(result.is_error)
        self.assertIn("profile name differs", result.error)
        self.assertEqual(result.model_calls_started, 0)
