"""Regression tests for the offline runtime evaluation and its scoring."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.runner import CASES, run_case, score, summarize

from wrencode.api import Agent, AgentResult


class TestEvals(unittest.TestCase):
    def test_remote_ollama_endpoint_is_explicit_and_scoped(self):
        with (
            patch.dict(
                os.environ,
                {"OLLAMA_HOST": "https://mini.example/", "OPENAI_API_KEY": "fixture"},
            ),
            patch.object(Agent, "run", autospec=True, side_effect=TimeoutError) as run,
        ):
            for backend, host, expected in (
                ("ollama", "", "https://mini.example/v1/chat/completions"),
                (
                    "ollama",
                    "http://127.0.0.1:11435",
                    "http://127.0.0.1:11435/v1/chat/completions",
                ),
                ("openai", "", ""),
            ):
                with self.assertRaises(TimeoutError):
                    run_case(CASES[0], "test", backend, ollama_host=host)
                self.assertEqual(run.call_args.args[0].api_base, expected)

    def test_isolated_worker_replay_matches_baseline(self):
        path = Path(__file__).resolve().parents[1] / "evals" / "baseline.json"
        expected = json.loads(path.read_text())
        rows = [run_case(case) for case in CASES]
        self.assertEqual(rows, expected["tasks"])
        self.assertEqual(summarize(rows), expected["metrics"])

    def test_claim_does_not_replace_artifact_change(self):
        case = CASES[0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / case.path).write_text(case.content)
            result = AgentResult(
                "", False, "done", "ollama", "fake", 1, {"answer": case.answer}
            )
            row = score(case, result, root)
            self.assertTrue(row["false_success"])
            self.assertFalse(row["passed"])
            self.assertEqual(summarize([row])["false_success_rate"], 1)
            self.assertIsNone(summarize([row])["tools_per_success"])

    def test_incomplete_cost_and_failed_work(self):
        good = {
            "case": "coding",
            "passed": True,
            "false_success": False,
            "tools": 3,
            "tokens": 90,
            "cost_usd": 0.1,
        }
        bad = {**good, "case": "recovery", "passed": False, "cost_usd": None}
        stats = summarize([good, bad])
        self.assertEqual(stats["success_rate"], 0.5)
        self.assertEqual(stats["recovery_rate"], 0)
        self.assertEqual(stats["tokens_per_success"], 180)
        self.assertEqual(stats["tools_per_success"], 6)
        self.assertIsNone(stats["cost_usd_per_success"])

    def test_live_configuration_and_usage_without_network(self):
        result = AgentResult(
            "",
            False,
            "done",
            "ollama",
            "tiny",
            2,
            {"answer": "K72"},
            usage={
                "input_tokens": 120,
                "output_tokens": 30,
                "cost_usd": 0.007,
                "model_calls": 2,
            },
            tool_trace=(
                {
                    "tool": "read",
                    "status": "returned",
                    "arguments_json": '{"path":"ticket.txt"}',
                },
            ),
            model_calls_started=2,
        )
        with patch.object(Agent, "run", autospec=True, return_value=result) as run:
            row = run_case(CASES[1], "tiny", profile="local.json")
        agent = run.call_args.args[0]
        self.assertEqual(Path(agent.profile).resolve(), Path("local.json").resolve())
        self.assertEqual(agent.tools, ("read",))
        self.assertFalse(agent.workspace.exists())
        self.assertEqual(row["tokens"], 150)
        self.assertEqual(row["cost_usd"], 0.007)
        self.assertTrue(row["passed"])
