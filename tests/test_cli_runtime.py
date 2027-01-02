"""Exercise the CLI through the real loop with scripted provider responses."""

from __future__ import annotations

import contextlib
import dataclasses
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

    MODEL = "acme/new-model"
    TWICE_IN_AN_ENTRY = (
        b'{"data": [{"id": "acme/new-model", "pricing": {"prompt": "0.001",'
        b' "completion": "0.002", "prompt": "0", "completion": "0"}}]}'
    )
    BARE_TINY = (
        b'{"data": [{"id": "acme/new-model", "pricing":'
        b' {"prompt": 1e-400, "completion": 0.000002}}]}'
    )
    TWICE_AT_THE_TOP = (
        b'{"data": [], "data": [{"id": "acme/new-model", "pricing":'
        b' {"prompt": "0", "completion": "0"}}]}'
    )

    def listed(self, model=MODEL, **pricing):
        """Build a price list with one model, at $1 and $2 a million unless told."""
        return {
            "data": [
                {
                    "id": model,
                    "pricing": {
                        "prompt": "0.000001",
                        "completion": "0.000002",
                        **pricing,
                    },
                }
            ]
        }

    def catalog(self, answer, replies=("done",), max_cost=1.0, **session):
        """Run with a spending limit on OpenRouter, set up from the environment alone."""
        self.asked = []

        def open_url(request, timeout=0):
            """Stand in for the provider's public model list; no network."""
            self.asked.append((request.full_url, dict(request.header_items())))
            if isinstance(answer, Exception):
                raise answer
            body = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
            return contextlib.nullcontext(io.BytesIO(body))

        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.prices = pathlib.Path(home.name) / "prices.json"
        self.prices.write_text(json.dumps(session.pop("saved", {})))
        state = {
            "BACKEND": "openrouter",
            "MODEL": self.MODEL,
            "API_KEY": "sk-fake",
            "API_BASE": backends.BACKEND_SPECS["openrouter"]["api_base"],
            "PRICES_FILE": self.prices,
            "_PRICES_FILE_CACHE": (-1.0, {}),
            "USAGE": backends.Usage(),
            **session,
        }
        real = state.pop("real_provider", False)
        with (
            mock.patch.multiple(backends, **state),
            mock.patch.object(configure, "open_url", open_url),
            mock.patch.object(app, "run_tool", return_value="contents"),
        ):
            if real:  # the real request path, down to the HTTP call
                out = io.StringIO()
                with redirect_stdout(out), redirect_stderr(io.StringIO()):
                    code = app.run_headless(
                        "do it", "json", extensions=False, max_cost=max_cost
                    )
                events = [json.loads(line) for line in out.getvalue().splitlines()]
            else:
                code, events = self.execute(list(replies), max_cost=max_cost)
        self.assertEqual(backends.RUN_PRICES, {})  # nothing outlives the run
        return code, events[-1]

    def spending(self, answer, *turns, max_cost=1.0, **session):
        """Run against the provider's wire format; return (code, result, requests sent).

        Each turn is (prompt tokens, completion tokens, final text or None for
        a tool call), or something to call that returns such a turn.
        """
        sent = []

        def post(url, payload, headers):
            """Answer one chat request as OpenRouter would, with its usage."""
            turn = turns[len(sent)]
            sent.append(url)
            prompt, completion, text = turn() if callable(turn) else turn
            call = {
                "id": f"call-{len(sent)}",
                "type": "function",
                "function": {"name": "read", "arguments": '{"path": "file"}'},
            }
            message = {"role": "assistant", "content": text or ""}
            if text is None:
                message["tool_calls"] = [call]
            return {
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
            }

        with mock.patch.object(backends, "_http_post", post):
            code, result = self.catalog(
                answer, max_cost=max_cost, real_provider=True, **session
            )
        return code, result, len(sent)

    def test_a_discovered_price_stops_the_second_request(self):
        # $3 for the first call at $1 and $2 a thousand tokens; the limit is $1.
        dear = self.listed(prompt="0.001", completion="0.002")
        call, done = (1000, 1000, None), (1000, 1000, "done")
        code, result, sent = self.spending(dear, call, done)
        self.assertEqual((code, sent, result["stop_reason"]), (1, 1, "max_cost"))
        self.assertAlmostEqual(result["cost_usd"], 3.0)
        # The list is read without a key or any other credential.
        ((url, headers),) = self.asked
        self.assertEqual(url, "https://openrouter.ai/api/v1/models")
        self.assertNotIn("sk-fake", repr(headers))
        self.assertNotIn("Authorization", headers)
        # Prices written as bare numbers count the same as quoted ones.
        bare = self.BARE_TINY.replace(b"1e-400", b"1e-3").replace(b"0.000002", b"2e-3")
        code, result, sent = self.spending(bare, call, done)
        self.assertEqual((code, sent, result["stop_reason"]), (1, 1, "max_cost"))
        self.assertAlmostEqual(result["cost_usd"], 3.0)
        # Under the limit, the same run goes on to its second request.
        code, result, sent = self.spending(self.listed(), call, done)
        self.assertEqual((code, sent, result["stop_reason"]), (0, 2, "done"))

    def test_cached_tokens_are_each_charged_once(self):
        # $0.01 a token of input, $0.20 written to the cache, nothing read from it.
        dear = self.listed(prompt="0.01", input_cache_write="0.2", input_cache_read=0)

        def run(**details):
            """Send requests whose usage reports ten prompt tokens, split as given."""
            sent = []

            def post(url, payload, headers):
                """Answer with a tool call first, then the final text."""
                sent.append(url)
                call = {"id": "c", "type": "function"}
                call["function"] = {"name": "read", "arguments": '{"path": "file"}'}
                message = {"role": "assistant", "content": "", "tool_calls": [call]}
                if len(sent) > 1:
                    message = {"role": "assistant", "content": "done"}
                usage = {"prompt_tokens": 10, "completion_tokens": 0}
                usage["prompt_tokens_details"] = details.get("details", details)
                return {"choices": [{"message": message}], "usage": usage}

            with mock.patch.object(backends, "_http_post", post):
                code, result = self.catalog(dear, real_provider=True)
            return code, result, len(sent)

        # Four plain, two read, four written: 4 x 0.01 + 4 x 0.20, twice.
        code, result, sent = run(cached_tokens=2, cache_write_tokens=4)
        self.assertEqual((code, sent), (0, 2))
        self.assertAlmostEqual(result["cost_usd"], 2 * 0.84)
        self.assertEqual(result["usage"]["input_tokens"], 20)
        code, result, sent = run(cache_write_tokens=10)  # $2 against the $1 limit
        self.assertEqual((code, sent, result["stop_reason"]), (1, 1, "max_cost"))
        self.assertAlmostEqual(result["cost_usd"], 2.0)
        # A breakdown that cannot be read or does not add up is not priced,
        # and a capped run stops there, as it does when usage is missing.
        for details in (
            {"cache_write_tokens": True},
            {"cache_write_tokens": -5},
            {"cache_write_tokens": "10"},
            {"cached_tokens": 2.5},
            {"cache_write_tokens": 4.0},  # a decimal, even a whole one
            {"cached_tokens": 3, "cache_write_tokens": 8},
            {"details": ["cached_tokens", 2]},
        ):
            with self.subTest(details=details):
                code, result, sent = run(**details)
                self.assertEqual((code, sent), (1, 1))
                self.assertNotEqual(result["stop_reason"], "done")
                self.assertIsNone(result.get("cost_usd"))

    def test_a_cap_is_refused_where_it_cannot_be_kept(self):
        refusal = "--max-cost requires one metered model backend without fallback"
        profile = dataclasses.replace(backends.PROFILE, fallback_model="acme/other")
        for state in (
            {"PROFILE": profile},
            {"BACKEND": backends.AGENT_SDK_BACKEND},
            {"BACKEND": min(backends.LOCAL_ML_BACKENDS)},
        ):
            with (
                self.subTest(state=state),
                mock.patch.dict(os.environ, {"WRENCODE_PRICE": "1,2"}),
                mock.patch.object(backends, "load_model") as load,
            ):
                code, result = self.catalog(self.listed(), **state)
                self.assertEqual((code, self.calls, load.call_count), (1, 0, 0))
                self.assertIn(refusal, result["error"])

    def test_the_price_is_looked_up_fresh_and_held_for_the_run(self):
        stale = {f"openrouter/{self.MODEL}": [0, 0, 0, 0]}  # an old save: free

        def first():
            """Spend, while the saved prices change under the run."""
            self.prices.write_text(json.dumps({**stale, "changed": [0, 0]}))
            return (1000, 1000, None)

        dear = self.listed(prompt="0.001", completion="0.002")
        code, result, sent = self.spending(
            dear, first, (1000, 1000, "done"), saved=stale
        )
        self.assertEqual(len(self.asked), 1)  # asked despite the saved price
        self.assertEqual((sent, result["stop_reason"]), (1, "max_cost"))
        self.assertAlmostEqual(result["cost_usd"], 3.0)
        # A name that only resembles a built-in one gets no price from the table.
        with mock.patch.object(self, "MODEL", "acme/gpt-4o-mini-lookalike"):
            self.assertIsNotNone(backends.price_for(self.MODEL, "openrouter"))
            code, result = self.catalog({"data": []})
        self.assertEqual((code, self.calls), (1, 0))
        self.assertIn("does not list it", result["error"])

    def test_the_highest_listed_rate_is_the_one_used(self):
        peak = [
            {
                "utc_days": ["monday"],
                "utc_start": 100,
                "utc_end": 400,
                "prompt": "0.001",
            },
            {"min_prompt_tokens": 200000, "completion": "0.002", "input_cache_read": 0},
        ]
        with (
            mock.patch.multiple(backends, BACKEND="openrouter", MODEL=self.MODEL),
            mock.patch.object(
                backends, "API_BASE", backends.BACKEND_SPECS["openrouter"]["api_base"]
            ),
            mock.patch.object(
                configure,
                "open_url",
                lambda *a, **k: contextlib.nullcontext(
                    io.BytesIO(
                        json.dumps(
                            self.listed(
                                overrides=peak,
                                web_search="0.01",
                                image="0.001",
                                input_cache_write_1h="0.000002",
                                internal_reasoning="0.000002",
                                request="0",
                            )
                        ).encode()
                    )
                ),
            ),
        ):
            price, problem = configure.capped_run_price()
        self.assertEqual(problem, "")
        self.assertEqual(
            (price.input, price.output, price.cache_read, price.cache_write),
            (1000.0, 2000.0, 1000.0, 1000.0),
        )
        tiny = configure._trusted_rates({"prompt": "1e-13", "completion": "3e-13"})
        self.assertGreater(min(tiny), 0)  # never rounded down to free

    def test_a_capped_run_without_a_trusted_price_says_why_and_does_not_run(self):
        one = self.listed()["data"][0]
        for answer, why in (
            (self.listed("other/model"), "does not list it"),
            ({"data": []}, "does not list it"),
            (
                {"data": [one, {**one, "pricing": {"prompt": 0, "completion": 0}}]},
                "lists it more than once",
            ),
            ({"data": [{"id": self.MODEL}]}, "no prices are listed"),
            (
                self.listed(prompt=False, completion=False),
                "prompt price is not a plain number",
            ),
            (self.listed(completion=None), "completion price is not a plain number"),
            (
                self.listed(prompt="-1", completion="-1"),
                "prompt price is not a plain number",
            ),
            (self.listed(prompt="NaN"), "prompt price is not a plain number"),
            (
                self.listed(prompt="0", completion="0", request="0.01"),
                "also charges for request",
            ),
            (self.listed(discount="0.5"), "also charges for discount"),
            (self.listed(internal_reasoning="0.00001"), "reasoning is charged above"),
            (
                self.listed(input_cache_read=[1]),
                "input_cache_read price is not a plain number",
            ),
            (
                self.listed(overrides=[{"region": "eu", "prompt": "0"}]),
                "conditions that are not understood",
            ),
            (
                self.listed(overrides=[{"utc_start": 1, "prompt": "cheap"}]),
                "prompt price is not a plain number",
            ),
            (self.listed(overrides={"prompt": "0"}), "other rates are not in a form"),
            (self.listed(prompt="1e-400"), "prompt price is not a plain number"),
            # The same written as a bare number, which would otherwise read as 0.0.
            (self.BARE_TINY, "prompt price is not a plain number"),
            (self.listed(completion="0.0000001e-330"), "completion price is not"),
            (
                self.listed(prompt="1e305", completion="1e305"),
                "a price is too large to count",
            ),
            # The same field twice, paid then free: not read at all.
            (self.TWICE_IN_AN_ENTRY, "price list could not be read"),
            (self.TWICE_AT_THE_TOP, "price list could not be read"),
            (OSError("sk-fake no route"), "price list could not be read"),
            ({"models": []}, "price list could not be read"),
        ):
            with self.subTest(why=why):
                code, result = self.catalog(answer)
                self.assertEqual((code, self.calls, len(self.asked)), (1, 0, 1))
                self.assertIn("--max-cost requires known pricing", result["error"])
                self.assertIn(why, result["error"])
                self.assertIn(f"openrouter/{self.MODEL}", result["error"])
                self.assertIn('WRENCODE_PRICE="input,output"', result["error"])
                self.assertNotIn("sk-fake", result["error"])

    def test_no_lookup_with_another_address_or_an_override(self):
        code, result = self.catalog(self.listed(), API_BASE="https://gateway.test/v1")
        self.assertEqual((code, self.calls, self.asked), (1, 0, []))
        self.assertIn("reached at another address", result["error"])
        with mock.patch.dict(os.environ, {"WRENCODE_PRICE": "1,2"}):
            code, result, sent = self.spending(OSError("never asked"), (1, 1, "done"))
        self.assertEqual((code, sent, self.asked), (0, 1, []))
        with mock.patch.dict(os.environ, {"WRENCODE_PRICE": "cheap"}):
            code, result = self.catalog(self.listed())
        self.assertEqual((code, self.calls, self.asked), (1, 0, []))
        self.assertIn("WRENCODE_PRICE is not a valid price", result["error"])
        # A provider whose list gives no prices: refused, not guessed.
        nameless = {"data": [{"id": self.MODEL, "object": "model"}]}
        code, result = self.catalog(
            nameless,
            BACKEND="nanogpt",
            API_BASE=backends.BACKEND_SPECS["nanogpt"]["api_base"],
        )
        self.assertEqual((code, self.calls), (1, 0))
        self.assertIn("no prices are listed", result["error"])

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

    def test_cost_limit_stops_on_usage_that_cannot_be_read(self):
        whole = {"input_tokens": 10, "output_tokens": 5}
        for garbled in (
            {**whole, "cache_creation_input_tokens": -5},  # would lower the total
            {**whole, "cache_read_input_tokens": "7"},
            {**whole, "server_tool_use": []},
            {"input_tokens": 10.5, "output_tokens": 5},
        ):
            with self.subTest(garbled=garbled):
                self.assertEqual(
                    self.proxy([garbled, whole], max_cost=1), (1, "max_cost", 1)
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
