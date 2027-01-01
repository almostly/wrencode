"""Exercise the CLI through the real loop with scripted provider responses."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from wrencode import app, backends, configure
from wrencode.cli import commands
from wrencode.profiles import ModelProfile


class TestCliRuntime(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = pathlib.Path(root.name)
        (self.root / "file").write_text("ok")
        for patch in (
            mock.patch.dict(os.environ, {"WRENCODE_WORKSPACE": root.name}),
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(backends, "load_model", return_value=None),
            mock.patch.multiple(
                backends,
                BACKEND="local",
                MODEL="fixture",
                PROFILE=ModelProfile(),
                API_KEY="secret",
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("WRENCODE_AUTO_APPROVE", None)
        os.environ.pop("WRENCODE_PRICE", None)
        self.read = '<tool_call>{"tool":"read","args":{"path":"file"}}</tool_call>'

    def execute(self, replies, fmt="json", **options):
        out = io.StringIO()
        with (
            mock.patch.object(
                backends, "get_response", side_effect=replies
            ) as provider,
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            code = app.run_headless("do it", fmt, extensions=False, **options)
        self.calls = provider.call_count
        return code, [json.loads(line) for line in out.getvalue().splitlines()]

    def test_plain_gate_requires_proof(self):
        code, (result,) = self.execute(
            ["done", self.read, "really done"], required_tools=("read",)
        )
        self.assertEqual(
            (code, result["num_turns"], result["summary"]["tool_calls"]), (0, 3, 1)
        )
        self.assertTrue(result["completion"]["passed"])
        self.assertEqual(result["completion"]["successful_tools"], ["read"])
        self.assertNotIn("tool_trace", result)

    def test_gate_blocks_unavailable_tools_and_unsubstantiated_claims(self):
        code, (result,) = self.execute([], required_tools=("missing",))
        self.assertEqual((code, self.calls), (1, 0))
        self.assertIn("missing", result["error"])
        code, (result,) = self.execute(["done"] * 3, required_tools=("read",))
        self.assertEqual((code, result["stop_reason"]), (1, "requirements_unmet"))
        self.assertFalse(result["completion"]["passed"])

    def test_structured_gate_requires_proof(self):
        reply = '<tool_call>{"tool":"respond","args":{"ok":true}}</tool_call>'
        code, (result,) = self.execute(
            [reply, self.read, reply],
            schema={"type": "object"},
            required_tools=("read",),
        )
        self.assertEqual(
            (code, result["structured_output"], self.calls), (0, {"ok": True}, 3)
        )

    def test_jsonl_and_shared_turn_budget(self):
        with mock.patch.object(app, "run_verify", return_value=(False, "failed")):
            code, events = self.execute(
                [self.read, "done"], "jsonl", verify="check", max_turns=2
            )
        self.assertEqual(
            [e["type"] for e in events],
            [
                "run.started",
                "tool.started",
                "tool.completed",
                "verification.completed",
                "run.completed",
            ],
        )
        result = events[-1]["result"]
        self.assertEqual((code, self.calls, result["stop_reason"]), (1, 2, "max_turns"))
        self.assertEqual(result["summary"]["verification_attempts"], 1)

    def catalog(self, answer):
        """Run with a spending limit on OpenRouter, set up from the environment alone."""
        asked = []

        def open_url(request, timeout=0):
            """Stand in for the provider's model list; no network."""
            asked.append((request.full_url, request.get_header("Authorization")))
            if isinstance(answer, Exception):
                raise answer
            return contextlib.nullcontext(io.BytesIO(json.dumps(answer).encode()))

        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        with (
            mock.patch.multiple(
                backends,
                BACKEND="openrouter",
                MODEL="acme/new-model",
                API_KEY="sk-fake",
                PRICES_FILE=pathlib.Path(home.name) / "prices.json",
                _PRICES_FILE_CACHE=(-1.0, {}),
            ),
            mock.patch.object(configure, "open_url", open_url),
        ):
            code, events = self.execute(["done"], max_cost=1)
            price = backends.price_for()
        return code, events[-1], asked, price

    def test_a_capped_run_finds_its_price_without_the_setup_menu(self):
        listed = {
            "data": [
                {
                    "id": "acme/new-model",
                    "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                }
            ]
        }
        _, result, asked, price = self.catalog(listed)
        self.assertEqual(self.calls, 1)  # the model was asked, with the limit in force
        self.assertNotIn("pricing", result.get("error") or "")
        self.assertEqual(
            asked, [("https://openrouter.ai/api/v1/models", "Bearer sk-fake")]
        )
        self.assertEqual((price.input, price.output), (1.0, 2.0))

    def test_a_capped_run_without_a_price_says_why_and_does_not_run(self):
        for answer, why in (
            (
                {"data": [{"id": "other/model", "pricing": {"prompt": "1"}}]},
                "has no price for",
            ),
            ({"data": []}, "has no price for"),
            (OSError("no route to host"), "could not be read (no route to host)"),
        ):
            with self.subTest(why=why):
                code, result, asked, price = self.catalog(answer)
                self.assertEqual((code, self.calls, len(asked)), (1, 0, 1))
                self.assertIsNone(price)
                self.assertIn("--max-cost requires known pricing", result["error"])
                self.assertIn(why, result["error"])
                self.assertIn("openrouter/acme/new-model", result["error"])
                self.assertIn('WRENCODE_PRICE="input,output"', result["error"])
                self.assertNotIn("sk-fake", result["error"])

    def test_unpriced_run_fails_before_request(self):
        code, (result,) = self.execute([], max_cost=1)
        self.assertEqual((code, self.calls), (1, 0))
        self.assertIn("pricing", result["error"])

    def test_missing_usage_prevents_second_request(self):
        def reply(*args, **kwargs):
            backends.USAGE.begin_call()
            return self.read

        with mock.patch.dict(os.environ, {"WRENCODE_PRICE": "1,2"}):
            code, (result,) = self.execute(reply, max_cost=1, max_turns=3)
        self.assertEqual((code, result["stop_reason"]), (1, "max_cost"))
        self.assertIn("usage", result["error"])

    def proxy(self, usages, **options):
        """Run against the local proxy's wire format, one usage block per reply."""
        texts = [self.read, "done"]
        sent = []

        def post(url, payload, headers):
            sent.append(payload)
            reply = {"content": [{"type": "text", "text": texts[len(sent) - 1]}]}
            if (usage := usages[len(sent) - 1]) is not None:
                reply["usage"] = usage
            return reply

        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"WRENCODE_PRICE": "1,2"}),
            mock.patch.object(backends, "_http_post", post),
            mock.patch.object(backends, "USAGE", backends.Usage()),
            mock.patch.object(app, "run_tool", return_value="contents"),
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            code = app.run_headless("do it", "json", extensions=False, **options)
        (result,) = [json.loads(line) for line in out.getvalue().splitlines()]
        return code, result["stop_reason"], len(sent)

    def test_cost_limit_counts_local_proxy_usage(self):
        whole = {"input_tokens": 10, "output_tokens": 5}
        self.assertEqual(self.proxy([whole, whole], max_cost=1), (0, "done", 2))

    def test_cost_limit_stops_on_incomplete_usage(self):
        whole = {"input_tokens": 10, "output_tokens": 5}
        for partial in ({"total_tokens": 5000}, {"output_tokens": 5}, None):
            self.assertEqual(
                self.proxy([partial, whole], max_cost=1), (1, "max_cost", 1)
            )

    def test_cost_limit_allows_retry_after_size_rejection(self):
        attempts = []

        def reply(*args, **kwargs):
            backends.USAGE.begin_call()
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("HTTP 400: prompt is too long")
            backends.USAGE.add(10, 0, 0, 5, cost=0.01)
            return "done"

        with (
            mock.patch.dict(os.environ, {"WRENCODE_PRICE": "1,2"}),
            mock.patch.object(app, "auto_compact"),
        ):
            code, (result,) = self.execute(reply, max_cost=1, max_turns=1)
        self.assertEqual((code, result["stop_reason"], self.calls), (0, "done", 2))
        self.assertEqual(result["num_turns"], 1)  # the refused round is not a turn

    def test_cost_limit_blocks_retry_after_unconfirmed_size_failure(self):
        def reply(*args, **kwargs):
            backends.USAGE.begin_call()
            raise RuntimeError("stream closed: prompt is too long")

        with (
            mock.patch.dict(os.environ, {"WRENCODE_PRICE": "1,2"}),
            mock.patch.object(app, "auto_compact"),
        ):
            code, (result,) = self.execute(reply, max_cost=1, max_turns=3)
        self.assertEqual((code, result["stop_reason"], self.calls), (1, "max_cost", 2))

    def test_cost_limit_still_blocks_after_other_failures(self):
        from wrencode.runtime.context import CostLimitError, RunContext

        run, usage = RunContext(max_cost=1), backends.Usage()
        run.before_request(usage)
        with self.assertRaises(CostLimitError):
            run.before_request(usage)  # the first request never reported usage
        run.rejected(usage)
        run.before_request(usage)
        usage.add(1, 0, 0, 1, cost=0.01)
        run.rejected(usage)  # nothing outstanding: a recorded request stays counted
        self.assertEqual(run.requests, 1)

    def test_inspection_no_secrets(self):
        for command in (["doctor"], ["tools"], ["config", "show"], ["models"]):
            with (
                redirect_stdout(io.StringIO()) as out,
                mock.patch.object(
                    configure, "list_models_for_backend", return_value=["fixture"]
                ),
            ):
                self.assertEqual(commands.inspect_command(command), 0)
            self.assertNotIn("secret", out.getvalue())
            if command[0] == "config":
                self.assertEqual(json.loads(out.getvalue())["model"], "fixture")

    def test_options(self):
        options = commands.run_options(
            ["--require-tool=read", "--require-tool", "edit", "--max-cost", "0.1"]
        )
        self.assertEqual(options, {"required_tools": ("read", "edit"), "max_cost": 0.1})
        for arg in (
            "--max-cost=NaN",
            "--max-cost=0",
            "--require-tool",
            "--verify",
            "--require-tool=respond",
        ):
            with self.assertRaises(ValueError):
                commands.run_options([arg])
