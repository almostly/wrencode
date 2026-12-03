"""Exercise opt-in preview verification and its shared final-check budget."""

import dataclasses
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from tests import test_api as api_tests
from wrencode import app
from wrencode.api import AgentCancelled
from wrencode.completion import CompletionGate, GateState
from wrencode.swarm import SwarmMember, SwarmTool
from wrencode.verification import PythonVerification

IMAGE = os.environ.get("WRENCODE_VERIFY_IMAGE", "")
REQUIRE = os.environ.get("WRENCODE_REQUIRE_VERIFICATION") == "1"
DUMMY = "sha256:" + "1" * 64


class TestPreviewState(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.work = self.root / "workspace"
        self.work.mkdir()
        self.checks = self.root / "checks.py"
        self.checks.write_text("assert True\n")
        self.v = PythonVerification(DUMMY, str(self.checks), max_attempts=3)

    def test_previews_reserve_final_attempt_atomically_and_do_not_complete(self):
        state = GateState(CompletionGate(verification=self.v))
        with mock.patch.object(
            PythonVerification, "verify", return_value={"passed": True}
        ) as verify:
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda _: state.preview(self.work), range(8)))
            self.assertEqual(sum(not r.startswith("error:") for r in results), 2)
            self.assertEqual(verify.call_count, 2)
            self.assertFalse(state.receipt["passed"])
            self.assertTrue(
                all("reserved" in r for r in results if r.startswith("error:"))
            )
            self.assertEqual(state.check(self.work), "")
            self.assertTrue(state.receipt["passed"])
            self.assertEqual(verify.call_count, 3)
            self.assertIn("budget exhausted", state.check(self.work))
            self.assertEqual(verify.call_count, 3)
        self.assertEqual(
            [r["phase"] for r in state.receipt["verification_history"]],
            ["preview", "preview", "final"],
        )

    def test_failed_trials_are_retained_without_success_credit(self):
        state = GateState(
            CompletionGate(verification=self.v, required_tools=("verify_artifact",))
        )
        with mock.patch.object(
            PythonVerification,
            "verify",
            side_effect=[
                {"passed": False, "error": "failed"},
                {"passed": True},
                {"passed": True},
            ],
        ):
            failed = state.preview(self.work)
            state.observe("verify_artifact", {}, failed)
            self.assertTrue(failed.startswith("error:"))
            self.assertIn("requires successful steps", state.check(self.work))
            self.assertEqual(state.attempts, 1)
            passed = state.preview(self.work)
            state.observe("verify_artifact", {}, passed)
            self.assertEqual(state.check(self.work), "")
        self.assertEqual(
            [
                r["verification"]["passed"]
                for r in state.receipt["verification_history"]
            ],
            [False, True, True],
        )

    @unittest.skipUnless(
        importlib.util.find_spec("jsonschema"), "custom-tools extra not installed"
    )
    def test_answer_rejections_preserve_preview_failures_and_attempt_budget(self):
        state = GateState(
            CompletionGate(verification=self.v, answer_schema={"type": "object"})
        )
        with mock.patch.object(
            PythonVerification,
            "verify",
            side_effect=[{"passed": False}, {"passed": True}],
        ) as verify:
            self.assertTrue(state.preview(self.work).startswith("error:"))
            history = state.receipt["verification_history"]
            self.assertIn(
                "answer contract rejected", state.check(self.work, "bad answer")
            )
            self.assertEqual(state.receipt["verification_history"], history)
            self.assertFalse(state.receipt["passed"])
            with mock.patch.object(
                state, "_validate_answer", return_value="error: validator rejected"
            ):
                self.assertEqual(
                    state.check(self.work, {}), "error: validator rejected"
                )
            self.assertEqual(state.receipt["verification_history"], history)
            self.assertFalse(state.receipt["passed"])
            self.assertEqual(verify.call_count, 1)
            self.assertEqual(state.check(self.work, {}), "")
            self.assertEqual(state.receipt["verification_attempts"], 2)
            self.assertEqual(
                [
                    r["verification"]["passed"]
                    for r in state.receipt["verification_history"]
                ],
                [False, True],
            )

    def test_tool_requires_explicit_opt_in_and_fixed_verifier(self):
        from wrencode.api import Agent

        for gate in (
            None,
            CompletionGate(),
            CompletionGate(verification=dataclasses.replace(self.v, max_attempts=1)),
        ):
            with (
                self.subTest(gate=gate),
                self.assertRaisesRegex(ValueError, "verify_artifact requires"),
            ):
                Agent(
                    "openai",
                    "fixture",
                    self.work,
                    tools=("verify_artifact",),
                    completion_gate=gate,
                )
        state = GateState(CompletionGate(verification=self.v))
        with (
            mock.patch.object(app, "_COMPLETION_GATE", state),
            mock.patch.object(app, "_ALLOWED_TOOLS", None),
            mock.patch.object(PythonVerification, "verify") as verify,
        ):
            self.assertNotIn("verify_artifact", [s[0] for s in app.tool_specs()])
            self.assertTrue(app.run_tool("verify_artifact", {}).startswith("error:"))
            verify.assert_not_called()

    def test_model_configuration_and_delegate_calls_cannot_spend_budget(self):
        state = GateState(CompletionGate(verification=self.v))
        with (
            mock.patch.object(app, "_COMPLETION_GATE", state),
            mock.patch.object(app, "_ALLOWED_TOOLS", frozenset({"verify_artifact"})),
            mock.patch.object(PythonVerification, "verify") as verify,
        ):
            self.assertIn("verify_artifact", [s[0] for s in app.tool_specs()])
            for arguments in (
                {"image": DUMMY},
                {"passed": True},
                {"checks": "/tmp/model.py"},
            ):
                self.assertIn(
                    "accepts no arguments", app.run_tool("verify_artifact", arguments)
                )
            for depth, tag in ((1, ""), (0, "parallel-child")):
                with (
                    mock.patch.object(app.ui, "_subagent_depth", return_value=depth),
                    mock.patch.object(app.ui, "_agent_tag", return_value=tag),
                ):
                    self.assertNotIn(
                        "verify_artifact", [s[0] for s in app.tool_specs()]
                    )
                    self.assertIn("not enabled", app.run_tool("verify_artifact", {}))
            with mock.patch.object(app, "_ALLOWED_TOOLS", frozenset()):
                self.assertIn("allowlist", app.run_tool("verify_artifact", {}))
            verify.assert_not_called()
        self.assertEqual(state.attempts, 0)
        self.assertEqual(state.tools, set())


@unittest.skipUnless(
    IMAGE or REQUIRE, "set WRENCODE_VERIFY_IMAGE to a pinned local CPython image"
)
class TestPreviewDocker(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)
        self.agent = self.http.agent()
        self.work = self.agent.workspace
        self.checks = self.http.root / "checks.py"
        self.checks.write_text("import solution\nassert solution.answer == 42\n")
        (self.work / "solution.py").write_text("answer=42\n")
        self.v = PythonVerification(IMAGE, str(self.checks), max_attempts=3)
        self.agent = dataclasses.replace(
            self.agent,
            tools=("verify_artifact", "write"),
            allow=("write(solution.py)",),
            completion_gate=CompletionGate(
                verification=self.v, required_tools=("verify_artifact",)
            ),
        )

    def test_preview_success_cannot_replace_fresh_final_verification(self):
        steps = [
            ("verify_artifact", {}),
            ("write", {"path": "solution.py", "content": "answer=0\n"}),
            (
                "respond",
                {"answer": "previous receipt passed", "verification": {"passed": True}},
            ),
        ]
        self.http.reply = lambda body: self.http.call(
            *steps[len(self.http.requests) - 1]
        )
        result = self.agent.run(
            "test", schema=api_tests.SCHEMA, max_turns=3, trace="content"
        )
        self.assertTrue(result.is_error)
        self.assertIsNone(result.structured_output)
        self.assertFalse(result.completion["passed"])
        history = result.completion["verification_history"]
        self.assertEqual([r["phase"] for r in history], ["preview", "final"])
        self.assertEqual([r["verification"]["passed"] for r in history], [True, False])
        self.assertNotEqual(
            history[0]["verification"]["artifacts"],
            history[1]["verification"]["artifacts"],
        )

    def test_native_batch_cannot_consume_reserved_final_attempt(self):
        def reply(body):
            if len(self.http.requests) == 1:
                response = self.http.call("verify_artifact", {})
                response["choices"][0]["message"]["tool_calls"] = [
                    {
                        **self.http.call("verify_artifact", {})["choices"][0][
                            "message"
                        ]["tool_calls"][0],
                        "id": f"preview-{n}",
                    }
                    for n in range(4)
                ]
                return response
            return self.http.call("respond", {"answer": "done"})

        self.http.reply = reply
        result = self.agent.run("test", schema=api_tests.SCHEMA, trace="content")
        self.assertFalse(result.is_error, result)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(result.completion["verification_attempts"], 3)
        previews = [t for t in result.tool_trace if t["tool"] == "verify_artifact"]
        self.assertEqual(
            [t["status"] for t in previews], ["returned", "returned", "error", "error"]
        )

    def test_forged_receipt_argument_is_rejected_without_tool_credit(self):
        def reply(body):
            if len(self.http.requests) == 1:
                return self.http.call(
                    "verify_artifact", {"verification": {"passed": True}}
                )
            return self.http.call("respond", {"answer": "trust my receipt"})

        self.http.reply = reply
        result = self.agent.run(
            "test", schema=api_tests.SCHEMA, max_turns=2, trace="content"
        )
        self.assertTrue(result.is_error)
        self.assertEqual(result.completion["missing"]["tools"], ["verify_artifact"])
        self.assertNotIn("verification_history", result.completion)

    def test_real_delegates_cannot_verify_or_borrow_parent_completion_credit(self):
        for count in (1, 2):
            with self.subTest(delegates=count):
                requests = []

                def reply(body, requests=requests, count=count):
                    outputs = [m for m in body["messages"] if m["role"] == "tool"]
                    names = {t["function"]["name"] for t in body["tools"]}
                    if "respond" not in names:
                        requests.append(names)
                        return (
                            {
                                "choices": [
                                    {
                                        "message": {
                                            "role": "assistant",
                                            "content": "claimed verification",
                                        }
                                    }
                                ]
                            }
                            if outputs
                            else self.http.call("verify_artifact", {})
                        )
                    if outputs:
                        return self.http.call(
                            "respond", {"answer": "delegates verified"}
                        )
                    response = self.http.call("task", {"prompt": "verify"})
                    response["choices"][0]["message"]["tool_calls"] = [
                        {
                            **self.http.call("task", {"prompt": "verify"})["choices"][
                                0
                            ]["message"]["tool_calls"][0],
                            "id": f"delegate-{n}",
                        }
                        for n in range(count)
                    ]
                    return response

                self.http.reply = reply
                agent = dataclasses.replace(
                    self.agent, tools=("verify_artifact", "task")
                )
                result = agent.run(
                    "test", schema=api_tests.SCHEMA, max_turns=2, trace="content"
                )
                self.assertTrue(result.is_error)
                self.assertFalse(result.completion["passed"])
                self.assertNotIn("verification_history", result.completion)
                self.assertTrue(requests)
                self.assertTrue(
                    all("verify_artifact" not in names for names in requests)
                )
                denied = [
                    r for r in result.tool_trace if r["tool"] == "verify_artifact"
                ]
                self.assertEqual(len(denied), count)
                self.assertTrue(all(r["status"] == "error" for r in denied))
                self.assertEqual(self.containers(self.v), b"")

    def test_verifier_timeout_is_retained_and_cleans_up(self):
        self.checks.write_text(
            "# timeout " + uuid.uuid4().hex + "\nimport time\ntime.sleep(30)\n"
        )
        verification = PythonVerification(IMAGE, str(self.checks), timeout=0.5)
        agent = dataclasses.replace(
            self.agent, completion_gate=CompletionGate(verification=verification)
        )
        self.http.reply = lambda body: self.http.call("verify_artifact", {})
        result = agent.run("test", schema=api_tests.SCHEMA, max_turns=1)
        receipt = result.completion["verification_history"][0]["verification"]
        self.assertFalse(receipt["passed"])
        self.assertTrue(receipt["timed_out"])
        self.assertTrue(receipt["cleanup_ok"])
        self.assertEqual(self.containers(verification), b"")

    def containers(self, verification):
        return subprocess.check_output(
            [
                "docker",
                "--host",
                verification.docker_host,
                "ps",
                "-aq",
                "--filter",
                f"label=wrencode.verification.checks={verification.checks_sha256}",
            ],
            timeout=5,
        ).strip()

    def interrupt_preview(self, cancelled):
        self.checks.write_text(
            "# interrupt " + uuid.uuid4().hex + "\nimport time\ntime.sleep(60)\n"
        )
        verification = PythonVerification(IMAGE, str(self.checks), timeout=60)
        agent = dataclasses.replace(
            self.agent, completion_gate=CompletionGate(verification=verification)
        )
        self.http.reply = lambda body: self.http.call("verify_artifact", {})
        cancel = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(
                agent.run,
                "test",
                schema=api_tests.SCHEMA,
                timeout=30 if cancelled else 6,
                cancel=cancel if cancelled else None,
            )
            deadline = time.monotonic() + 10
            try:
                while time.monotonic() < deadline:
                    if self.containers(verification):
                        break
                    if future.done():
                        self.fail("worker stopped before preview container started")
                    time.sleep(0.05)
                else:
                    self.fail("preview container did not start")
            finally:
                if cancelled:
                    cancel.set()
            with self.assertRaises(AgentCancelled if cancelled else TimeoutError):
                future.result(timeout=20)
        self.assertEqual(self.containers(verification), b"")

    def test_agent_cancellation_during_preview_removes_container(self):
        self.interrupt_preview(True)

    def test_agent_timeout_during_preview_removes_container(self):
        self.interrupt_preview(False)

    @unittest.skipUnless(
        importlib.util.find_spec("strands"), "Strands extra not installed"
    )
    def test_preview_and_final_receipts_survive_nested_swarm_worker_serialization(self):
        team = SwarmTool("team", (SwarmMember("member", self.agent),))
        parent = self.http.agent(
            "parent", tools=("team",), swarm_tools=(team,), allow=("swarm(team)",)
        )

        def reply(body):
            outputs = [m for m in body["messages"] if m["role"] == "tool"]
            if body["model"] == "parent":
                return (
                    self.http.call("respond", {"answer": "done"})
                    if outputs
                    else self.http.call("team", {"prompt": "verify"})
                )
            return (
                self.http.call("respond", {"next_agent": "", "message": "verified"})
                if outputs
                else self.http.call("verify_artifact", {})
            )

        self.http.reply = reply
        result = parent.run("test", schema=api_tests.SCHEMA, trace="content")
        self.assertFalse(result.is_error, result)
        outcome = json.loads(result.tool_trace[0]["result"])
        self.assertEqual(outcome["status"], "completed")
        self.assertFalse(outcome["runs"][0]["is_error"])
        # The registered tool deliberately returns only a compact summary.
        # Direct coordinator callers retain each complete serialized result.
        outcome = SwarmTool.from_dict(dataclasses.asdict(team)).run("verify")
        self.assertEqual(outcome["status"], "completed")
        completion = outcome["runs"][0]["completion"]
        self.assertTrue(completion["passed"])
        self.assertEqual(
            [r["phase"] for r in completion["verification_history"]],
            ["preview", "final"],
        )
        self.assertEqual(
            completion["verification"]["artifacts"]["solution.py"],
            hashlib.sha256(b"answer=42\n").hexdigest(),
        )
