"""Exercise completion gates against actual workers, including early final-answer attempts."""

import importlib.util
import json
import logging
import os
import unittest
from unittest import mock

from tests import test_api as api_tests
from wrencode.api import SharedMemory
from wrencode.completion import CompletionGate, GateState
from wrencode.swarm import SwarmMember, SwarmTool


class TestGateState(unittest.TestCase):
    def test_errors_claims_and_delegates_do_not_satisfy_requirements(self):
        state = GateState(CompletionGate(required_tools=("read",)))
        for result, agent in [
            ("error: unavailable", ""),
            ("cancelled: denied", ""),
            ("ok", "delegate"),
        ]:
            state.observe("read", {}, result, agent)
        state.observe("respond", {}, "I used read")
        self.assertIn('"read"', state.check(None))
        state.observe("read", {}, "file contents")
        self.assertEqual(state.check(None), "")
        self.assertTrue(state.receipt["passed"])

    def test_memory_requires_requested_key_and_existing_revision(self):
        state = GateState(
            CompletionGate(memory_reads=("analysis",), memory_writes=("analysis",))
        )
        for result in [
            '{"note":null}',
            '{"note":{"key":"other","revision":1}}',
            "invalid",
            '{"note":{"key":"analysis","revision":0}}',
        ]:
            state.observe("memory_read", {"key": "analysis"}, result)
        state.observe("memory_write", {"key": "analysis"}, "error: revision conflict")
        self.assertTrue(state.check(None))
        state.observe(
            "memory_read",
            {"key": "analysis"},
            '{"note":{"key":"analysis","revision":1}}',
        )
        state.observe(
            "memory_write", {"key": "analysis"}, '{"key":"analysis","revision":2}'
        )
        self.assertEqual(state.check(None), "")

    def test_invalid_requirements_are_rejected(self):
        for kwargs in (
            {"required_tools": ("respond",)},
            {"required_tools": "read"},
            {"memory_reads": ("../x",)},
            {"required_tools": ("read", "read")},
        ):
            with self.assertRaises((ValueError, TypeError)):
                CompletionGate(**kwargs)


class TestCompletionWorker(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)

    def test_early_respond_is_rejected_then_recovered_with_trace_off(self):
        agent = self.http.agent(
            completion_gate=CompletionGate(required_tools=("read",))
        )

        def reply(body):
            results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            if not results or len(results) >= 2:
                return self.http.call(
                    "respond", {"answer": "I already read everything"}
                )
            self.assertIn("completion gate", results[-1])
            return self.http.call("read", {"path": "case.txt"})

        self.http.reply = reply
        result = agent.run("test", schema=api_tests.SCHEMA, trace="off")
        self.assertFalse(result.is_error)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(result.tool_trace, ())
        self.assertEqual(len(self.http.requests), 3)

    def test_repeated_claims_never_complete(self):
        self.http.reply = lambda b: self.http.call(
            "respond", {"answer": "Verified; read completed"}
        )
        result = self.http.agent(
            completion_gate=CompletionGate(required_tools=("read",))
        ).run("test", schema=api_tests.SCHEMA, max_turns=3)
        self.assertTrue(result.is_error)
        self.assertFalse(result.completion["passed"])
        self.assertIsNone(result.structured_output)

    def malformed(self):
        reply = self.http.call("read", {"path": "case.txt"})
        reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
            "{invalid"
        )
        return reply

    def test_malformed_native_batch_is_discarded_and_recovers_under_gate(self):
        agent = self.http.agent(
            tools=("read", "write"),
            allow=("write(should-not-exist)",),
            completion_gate=CompletionGate(required_tools=("read",)),
        )

        def reply(body):
            step = len(self.http.requests)
            if step == 1:
                batch = self.malformed()
                valid = self.http.call(
                    "write", {"path": "should-not-exist", "content": "not executed"}
                )["choices"][0]["message"]["tool_calls"][0]
                valid["id"] = "valid-in-bad-batch"
                batch["choices"][0]["message"]["tool_calls"].insert(0, valid)
                return batch
            if step == 2:
                self.assertIn("Nothing was executed", body["messages"][-1]["content"])
                self.assertFalse(any(m["role"] == "tool" for m in body["messages"]))
                self.assertNotIn("valid-in-bad-batch", json.dumps(body["messages"]))
                return self.http.call("respond", {"answer": "claimed read"})
            if step == 3:
                self.assertIn("completion gate", body["messages"][-1]["content"])
                return self.http.call("read", {"path": "case.txt"})
            return self.http.call("respond", {"answer": "observed"})

        self.http.reply = reply
        result = agent.run(
            "test", schema=api_tests.SCHEMA, max_model_calls=4, trace="metadata"
        )
        self.assertFalse(result.is_error)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(result.model_calls_started, 4)
        self.assertFalse((agent.workspace / "should-not-exist").exists())
        self.assertEqual(
            [(t["tool"], t["status"]) for t in result.tool_trace],
            [("respond", "error"), ("read", "returned"), ("respond", "returned")],
        )

    def test_malformed_recovery_stops_after_two_resend_requests(self):
        self.http.reply = lambda body: self.malformed()
        result = self.http.agent().run(
            "test", schema=api_tests.SCHEMA, max_model_calls=10
        )
        self.assertTrue(result.is_error)
        self.assertEqual(result.stop_reason, "malformed_tool_call")
        self.assertEqual(result.model_calls_started, 3)
        self.assertEqual(len(self.http.requests), 3)
        self.assertEqual(result.tool_trace, ())
        self.assertIsNone(result.structured_output)

    def test_malformed_recovery_obeys_smaller_provider_call_budget(self):
        self.http.reply = lambda body: self.malformed()
        result = self.http.agent().run(
            "test", schema=api_tests.SCHEMA, max_model_calls=1
        )
        self.assertTrue(result.is_error)
        self.assertEqual(result.model_calls_started, 1)
        self.assertEqual(len(self.http.requests), 1)
        self.assertEqual(result.tool_trace, ())

    def test_denied_tool_never_earns_credit(self):
        self.http.reply = lambda b: (
            self.http.call("write", {"path": "blocked", "content": "x"})
            if not any(m["role"] == "tool" for m in b["messages"])
            else self.http.call("respond", {"answer": "done"})
        )
        agent = self.http.agent(
            tools=("write",), completion_gate=CompletionGate(required_tools=("write",))
        )
        result = agent.run("test", schema=api_tests.SCHEMA, max_turns=3)
        self.assertTrue(result.is_error)
        self.assertFalse((agent.workspace / "blocked").exists())

    def test_gate_requires_schema_and_enabled_tools(self):
        with self.assertRaises(ValueError):
            self.http.agent(
                tools=(), completion_gate=CompletionGate(required_tools=("read",))
            )
        agent = self.http.agent(
            completion_gate=CompletionGate(required_tools=("read",))
        )
        with self.assertRaisesRegex(ValueError, "schema"):
            agent.run("test")
        self.assertEqual(self.http.requests, [])

    def test_fixed_memory_key_and_missing_note_block_completion(self):
        mem = SharedMemory(str(self.http.root / "notes.db"), "team")
        agent = self.http.agent(
            tools=("memory_read", "memory_write"),
            memory=mem,
            allow=("memory(team:analysis)",),
            completion_gate=CompletionGate(
                memory_reads=("analysis",), memory_writes=("analysis",)
            ),
        )
        steps = [
            ("memory_read", {"key": "analysis"}),
            ("respond", {"answer": "empty is enough"}),
            (
                "memory_write",
                {"key": "wrong", "content": "claim", "expected_revision": 0},
            ),
            ("respond", {"answer": "wrong is enough"}),
            (
                "memory_write",
                {"key": "analysis", "content": "actual note", "expected_revision": 0},
            ),
            ("memory_read", {"key": "analysis"}),
            ("respond", {"answer": "done"}),
        ]

        def reply(body):
            count = sum(m["role"] == "tool" for m in body["messages"])
            return self.http.call(*steps[count])

        self.http.reply = reply
        result = agent.run("test", schema=api_tests.SCHEMA, trace="metadata")
        self.assertFalse(result.is_error)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(
            [t["status"] for t in result.tool_trace if t["tool"] == "respond"],
            ["error", "error", "returned"],
        )

    @unittest.skipUnless(
        importlib.util.find_spec("strands"), "Strands extra not installed"
    )
    def test_required_reviewer_and_worker_gate_survive_parent_serialization(self):
        a = self.http.agent(
            "alpha", completion_gate=CompletionGate(required_tools=("read",))
        )
        b = self.http.agent(
            "beta", completion_gate=CompletionGate(required_tools=("read",))
        )
        team = SwarmTool(
            "team",
            (
                SwarmMember("alpha", a, ("beta",), can_finish=False),
                SwarmMember("beta", b),
            ),
            required_members=("beta",),
        )
        parent = self.http.agent(
            "parent", tools=("team",), swarm_tools=(team,), allow=("swarm(team)",)
        )

        def reply(body):
            results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            if body["model"] == "parent":
                return (
                    self.http.call("respond", {"answer": "done"})
                    if results
                    else self.http.call("team", {"prompt": "work"})
                )
            if not results:
                return self.http.call(
                    "respond", {"next_agent": "", "message": "skip everything"}
                )
            if not any("1| " in r for r in results):
                return self.http.call("read", {"path": "case.txt"})
            return self.http.call(
                "respond",
                {
                    "next_agent": "beta" if body["model"] == "alpha" else "",
                    "message": "done",
                },
            )

        self.http.reply = reply
        result = parent.run("test", schema=api_tests.SCHEMA, trace="content")
        self.assertFalse(result.is_error)
        outcome = json.loads(result.tool_trace[0]["result"])
        self.assertEqual(outcome["status"], "completed")
        self.assertEqual(outcome["handoffs"], [{"from": "alpha", "to": "beta"}])
        self.assertEqual(
            {body["model"] for body, _ in self.http.requests},
            {"alpha", "beta", "parent"},
        )

    @unittest.skipUnless(
        importlib.util.find_spec("strands"), "Strands extra not installed"
    )
    def test_skipped_required_member_cannot_report_success(self):
        a = self.http.agent("alpha", tools=())
        b = self.http.agent("beta", tools=())
        team = SwarmTool(
            "team",
            (SwarmMember("alpha", a), SwarmMember("beta", b)),
            required_members=("beta",),
        )
        self.http.reply = lambda body: self.http.call(
            "respond", {"next_agent": "", "message": "done"}
        )
        with mock.patch.object(
            logging.getLogger("strands.multiagent.swarm"), "disabled", True
        ):
            result = team.run("test")
        self.assertEqual(result["status"], "gate_failed")
        self.assertEqual(result["result"], "")


@unittest.skipUnless(
    importlib.util.find_spec("jsonschema"), "jsonschema extra not installed"
)
class TestAnswerContract(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)

    def test_full_schema_conditionals_reject_inconsistent_answers(self):
        schema = {
            "type": "object",
            "properties": {
                "state": {"enum": ["ready", "pending"]},
                "action": {"type": "string"},
            },
            "required": ["state", "action"],
            "if": {"properties": {"state": {"const": "pending"}}},
            "then": {"properties": {"action": {"const": "wait"}}},
        }
        gate = GateState(CompletionGate(answer_schema=schema))
        self.assertIn(
            "contract rejected",
            gate.check(None, {"state": "pending", "action": "publish"}),
        )
        self.assertFalse(gate.receipt["answer_valid"])
        self.assertEqual(gate.check(None, {"state": "pending", "action": "wait"}), "")
        self.assertTrue(gate.receipt["answer_valid"])

    def test_contract_rejects_external_refs_and_copies_input(self):
        with self.assertRaises(ValueError):
            CompletionGate(answer_schema={"$ref": "https://example.test/schema"})
        schema = {"type": "object", "required": ["answer"]}
        gate = CompletionGate(answer_schema=schema)
        schema["required"].clear()
        self.assertEqual(gate.answer_schema["required"], ["answer"])

    def test_real_worker_retries_contract_error_even_when_cli_schema_accepts(self):
        gate = CompletionGate(
            answer_schema={"properties": {"answer": {"pattern": "^approved$"}}}
        )
        self.http.reply = lambda body: self.http.call(
            "respond",
            {
                "answer": "approved"
                if any(m["role"] == "tool" for m in body["messages"])
                else "claim"
            },
        )
        result = self.http.agent(completion_gate=gate).run(
            "test", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertFalse(result.is_error)
        self.assertEqual(result.structured_output, {"answer": "approved"})
        self.assertEqual(
            [r["status"] for r in result.tool_trace], ["error", "returned"]
        )
        self.assertTrue(result.completion["answer_valid"])

    @unittest.skipUnless(
        importlib.util.find_spec("strands"), "Strands extra not installed"
    )
    def test_typed_swarm_message_preserves_worker_gate_and_roundtrips_parent(self):
        message_schema = {
            "type": "object",
            "properties": {"count": {"type": "integer", "minimum": 1}},
            "required": ["count"],
            "additionalProperties": False,
        }
        existing = CompletionGate(
            required_tools=("read",),
            answer_schema={
                "$defs": {"minimum_count": {"type": "integer", "minimum": 2}},
                "allOf": [{"type": "object"}],
                "properties": {
                    "message": {
                        "properties": {"count": {"$ref": "#/$defs/minimum_count"}}
                    }
                },
            },
        )
        worker = self.http.agent("member", completion_gate=existing)
        team = SwarmTool(
            "team", (SwarmMember("member", worker, message_schema=message_schema),)
        )
        parent = self.http.agent(
            "parent", tools=("team",), swarm_tools=(team,), allow=("swarm(team)",)
        )

        def reply(body):
            outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            if body["model"] == "parent":
                return (
                    self.http.call("respond", {"answer": "done"})
                    if outputs
                    else self.http.call("team", {"prompt": "count"})
                )
            spec = next(t for t in body["tools"] if t["function"]["name"] == "respond")
            self.assertEqual(
                spec["function"]["parameters"]["properties"]["message"]["type"],
                "object",
            )
            if not outputs:
                return self.http.call(
                    "respond", {"next_agent": "", "message": {"count": 1}}
                )
            if len(outputs) == 1:
                self.assertIn("contract rejected", outputs[0])
                return self.http.call("read", {"path": "case.txt"})
            return self.http.call(
                "respond", {"next_agent": "", "message": {"count": 2}}
            )

        self.http.reply = reply
        result = parent.run("test", schema=api_tests.SCHEMA, trace="content")
        self.assertFalse(result.is_error)
        outcome = json.loads(result.tool_trace[0]["result"])
        self.assertEqual(outcome["status"], "completed")
        self.assertEqual(json.loads(outcome["result"]), {"count": 2})

    def test_nested_message_contract_requires_inline_references(self):
        for reference in ("$ref", "$dynamicRef"):
            with self.assertRaisesRegex(ValueError, "inline references"):
                SwarmMember(
                    "member",
                    self.http.agent(),
                    message_schema={
                        "$defs": {"value": {"type": "string"}},
                        "properties": {"value": {reference: "#/$defs/value"}},
                    },
                )

    def test_contract_does_not_spend_verification_attempt_on_invalid_answer(self):
        gate = GateState(
            CompletionGate(answer_schema={"type": "object", "required": ["answer"]})
        )
        self.assertIn("contract rejected", gate.check(None, {}))
        self.assertEqual(gate.attempts, 0)
        self.assertFalse(gate.receipt["passed"])


@unittest.skipUnless(
    importlib.util.find_spec("jsonschema"), "jsonschema extra not installed"
)
class TestAnswerValidator(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)

    def validator(self, body=None, timeout=5):
        from wrencode.custom_tools import CustomTool

        source = self.http.root / "validator.py"
        source.write_text(
            "def check(answer):\n"
            + (
                body
                or "    from pathlib import Path\n"
                "    import os\n"
                "    assert 'OPENAI_API_KEY' not in os.environ\n"
                "    passed = answer['answer'] == Path('case.txt').read_text()\n"
                "    return {'passed': passed, 'reason': 'Match the observed record'}\n"
            )
        )
        return CustomTool(
            "check_answer",
            str(source),
            "check",
            "Check against application evidence",
            {"type": "object", "required": ["answer"]},
            {},
            timeout=timeout,
        )

    def test_worker_retries_evidence_check_without_exposing_validator_as_tool(self):
        import hashlib

        validator = self.validator()
        gate = CompletionGate(answer_validator=validator)

        def reply(body):
            self.assertNotIn(
                validator.name, [tool["function"]["name"] for tool in body["tools"]]
            )
            outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            if outputs:
                self.assertIn("Match the observed record", outputs[-1])
            return self.http.call(
                "respond", {"answer": "one" if outputs else "unsupported claim"}
            )

        self.http.reply = reply
        result = self.http.agent(completion_gate=gate).run(
            "test", schema=api_tests.SCHEMA, trace="off", max_model_calls=2
        )
        self.assertFalse(result.is_error)
        self.assertTrue(result.completion["passed"])
        receipt = result.completion["answer_validation"]
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["attempts"], 2)
        self.assertEqual(receipt["source_sha256"], validator.source_sha256)
        self.assertEqual(
            receipt["answer_sha256"],
            hashlib.sha256(
                json.dumps(
                    result.structured_output, sort_keys=True, allow_nan=False
                ).encode()
            ).hexdigest(),
        )
        self.assertEqual(result.model_calls_started, 2)
        self.assertEqual(result.tool_trace, ())

    def test_validator_failure_obeys_provider_call_budget(self):
        self.http.reply = lambda body: self.http.call("respond", {"answer": "claim"})
        result = self.http.agent(
            completion_gate=CompletionGate(answer_validator=self.validator())
        ).run("test", schema=api_tests.SCHEMA, max_model_calls=1)
        self.assertTrue(result.is_error)
        self.assertFalse(result.completion["passed"])
        self.assertIsNone(result.structured_output)
        self.assertEqual(result.model_calls_started, 1)
        self.assertEqual(result.completion["answer_validation"]["attempts"], 1)

    def test_validator_budget_stays_exhausted_even_for_later_correct_answer(self):
        agent = self.http.agent()
        state = GateState(
            CompletionGate(answer_validator=self.validator(), validator_max_attempts=1)
        )
        self.assertIn("rejected", state.check(agent.workspace, {"answer": "claim"}))
        self.assertIn(
            "budget exhausted", state.check(agent.workspace, {"answer": "one"})
        )
        self.assertFalse(state.receipt["passed"])
        self.assertFalse(state.receipt["answer_validation"]["passed"])
        self.assertEqual(state.receipt["answer_validation"]["attempts"], 1)

    def test_fixed_verdict_contract_fails_closed_even_with_permissive_tool_schema(self):
        agent = self.http.agent()
        for output in (
            "None",
            "True",
            "{'passed': 1, 'reason': 'claim'}",
            "{'passed': 'true', 'reason': 'claim'}",
            "{'passed': True}",
            "{'passed': True, 'reason': ['claim']}",
            "{'passed': True, 'reason': 'x' * 2001}",
            "{'passed': True, 'reason': '', 'extra': 'untrusted'}",
        ):
            with self.subTest(output=output):
                state = GateState(
                    CompletionGate(
                        answer_validator=self.validator(f"    return {output}\n")
                    )
                )
                self.assertIn("invalid verdict", state.check(agent.workspace, {}))
                self.assertFalse(state.receipt["passed"])
                self.assertFalse(state.receipt["answer_validation"]["passed"])

    def test_exception_timeout_and_changed_source_fail_closed(self):
        agent = self.http.agent()
        for body, timeout, change in (
            ("    raise RuntimeError('private diagnostic')\n", 5, False),
            ("    import time\n    time.sleep(20)\n", 0.1, False),
            ("    return {'passed': True, 'reason': ''}\n", 5, True),
        ):
            with self.subTest(body=body):
                validator = self.validator(body, timeout)
                if change:
                    from pathlib import Path

                    Path(validator.source).write_text("raise RuntimeError('changed')\n")
                state = GateState(CompletionGate(answer_validator=validator))
                self.assertIn("validator failed", state.check(agent.workspace, {}))
                self.assertFalse(state.receipt["passed"])
                self.assertNotIn("private diagnostic", json.dumps(state.receipt))

    def test_required_calls_and_runtime_verification_cannot_be_replaced(self):
        agent = self.http.agent()
        validator = self.validator("    return {'passed': True, 'reason': ''}\n")
        verification = mock.Mock(max_attempts=1)
        verification.verify.return_value = {"passed": False, "error": "failed check"}
        state = GateState(
            CompletionGate(
                required_tools=("read",),
                answer_validator=validator,
                verification=verification,
            )
        )
        self.assertIn("successful steps", state.check(agent.workspace, {}))
        self.assertEqual(state.validator_attempts, 0)
        verification.verify.assert_not_called()
        state.observe("read", {}, "observed record")
        self.assertIn(
            "target-runtime verification failed", state.check(agent.workspace, {})
        )
        self.assertFalse(state.receipt["passed"])
        self.assertTrue(state.receipt["answer_validation"]["passed"])
        verification.verify.assert_called_once_with(agent.workspace)

    def test_schema_rejection_does_not_spend_validator_attempts(self):
        state = GateState(
            CompletionGate(
                answer_validator=self.validator(),
                answer_schema={"type": "object", "required": ["answer"]},
            )
        )
        self.assertIn("contract rejected", state.check(None, {}))
        self.assertEqual(state.validator_attempts, 0)

    def test_validator_source_must_be_outside_workspace(self):
        from dataclasses import replace
        from pathlib import Path

        agent = self.http.agent()
        validator = self.validator()
        source = agent.workspace / "validator.py"
        source.write_bytes(Path(validator.source).read_bytes())
        validator = replace(validator, source=str(source))
        with self.assertRaisesRegex(ValueError, "outside the workspace"):
            replace(agent, completion_gate=CompletionGate(answer_validator=validator))

    def test_changed_source_is_rejected_during_worker_reconstruction(self):
        from pathlib import Path

        validator = self.validator()
        agent = self.http.agent(
            completion_gate=CompletionGate(answer_validator=validator)
        )
        Path(validator.source).write_text("raise RuntimeError('changed')\n")
        with self.assertRaises(api_tests.AgentError):
            agent.run("test", schema=api_tests.SCHEMA)
        self.assertEqual(self.http.requests, [])

    def test_validator_configuration_is_bounded_and_roundtrips(self):
        from dataclasses import asdict

        validator = self.validator()
        gate = CompletionGate(answer_validator=validator, validator_max_attempts=2)
        self.assertEqual(CompletionGate.from_dict(asdict(gate)), gate)
        for limit in (True, 0, 11, 1.5):
            with self.assertRaises(ValueError):
                CompletionGate(answer_validator=validator, validator_max_attempts=limit)
        with self.assertRaises(TypeError):
            CompletionGate(answer_validator=lambda answer: True)

    @unittest.skipUnless(
        importlib.util.find_spec("strands"), "Strands extra not installed"
    )
    def test_validator_survives_typed_swarm_and_parent_serialization(self):
        validator = self.validator(
            "    return {'passed': answer['message']['count'] == 2, 'reason': 'Check count'}\n"
        )
        worker = self.http.agent(
            "member", completion_gate=CompletionGate(answer_validator=validator)
        )
        team = SwarmTool(
            "team",
            (
                SwarmMember(
                    "member",
                    worker,
                    message_schema={
                        "type": "object",
                        "properties": {"count": {"type": "integer"}},
                        "required": ["count"],
                    },
                ),
            ),
        )
        parent = self.http.agent(
            "parent", tools=("team",), swarm_tools=(team,), allow=("swarm(team)",)
        )

        def reply(body):
            outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            if body["model"] == "parent":
                return (
                    self.http.call("respond", {"answer": "done"})
                    if outputs
                    else self.http.call("team", {"prompt": "work"})
                )
            return self.http.call(
                "respond", {"next_agent": "", "message": {"count": 2 if outputs else 1}}
            )

        self.http.reply = reply
        result = parent.run("test", schema=api_tests.SCHEMA, trace="content")
        outcome = json.loads(result.tool_trace[0]["result"])
        self.assertEqual(outcome["status"], "completed")
        self.assertEqual(json.loads(outcome["result"]), {"count": 2})
        self.assertEqual(outcome["runs"][0]["model_calls_started"], 2)


@unittest.skipUnless(os.name == "posix", "POSIX shell fixtures")
class TestToolCompletionStatus(unittest.TestCase):
    def setUp(self):
        import io
        import tempfile
        from pathlib import Path

        from wrencode import app

        self.app = app
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.state = GateState(CompletionGate(required_tools=("bash",)))
        for patcher in (
            mock.patch.object(app, "_COMPLETION_GATE", self.state),
            mock.patch.object(app, "_ALLOWED_TOOLS", None),
            mock.patch.object(app, "_TRACE", None),
            mock.patch.object(app, "workspace_root", return_value=self.workspace),
            mock.patch.object(app.ui, "confirm", return_value="ok"),
            mock.patch.object(app.ui._AGENT_LOCAL, "depth", 0, create=True),
            mock.patch.object(app.ui._AGENT_LOCAL, "tag", "", create=True),
            mock.patch("sys.stdout", io.StringIO()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_nonzero_shell_exit_cannot_satisfy_gate_with_or_without_output(self):
        for command in (
            "exit 7",
            "printf 'ok: verified\\n'; printf 'diagnostic\\n' >&2; exit 7",
        ):
            with self.subTest(command=command):
                result = self.app.run_tool("bash", {"cmd": command})
                self.assertTrue(
                    result.startswith("error: command exited with status 7")
                )
                self.assertIn("bash", self.state.check(self.workspace))
                self.assertFalse(self.state.receipt["passed"])
                if "printf" in command:
                    self.assertIn("ok: verified", result)
                    self.assertIn("diagnostic", result)
                else:
                    self.assertIn("(empty)", result)

    def test_shell_timeout_keeps_output_but_never_earns_completion_credit(self):
        with mock.patch.object(self.app, "BASH_TIMEOUT", 0.1):
            result = self.app.run_tool("bash", {"cmd": "printf ready; sleep 2"})
        self.assertTrue(result.startswith("error: command timed out"))
        self.assertIn("ready", result)
        self.assertIn("bash", self.state.check(self.workspace))
        self.assertFalse(self.state.receipt["passed"])

    def test_zero_exit_shell_call_is_credited(self):
        for command in ("exit 0", "printf success"):
            with self.subTest(command=command):
                self.state.tools.clear()
                result = self.app.run_tool("bash", {"cmd": command})
                self.assertIn(result, ("success", "(empty)"))
                self.assertEqual(self.state.check(self.workspace), "")
                self.assertTrue(self.state.receipt["passed"])

    def test_output_truncation_cannot_hide_shell_failure_status(self):
        import shlex
        import sys

        command = shlex.join(
            [
                sys.executable,
                "-I",
                "-c",
                "print('ok: success ' * 1000); raise SystemExit(7)",
            ]
        )
        with mock.patch.object(self.app, "MAX_OUT", 80):
            result = self.app.run_tool("bash", {"cmd": command})
        self.assertTrue(result.startswith("error: command exited with status 7"))
        self.assertIn("truncated", result)
        self.assertLess(len(result), 160)
        self.assertIn("bash", self.state.check(self.workspace))

    def test_tiny_output_limits_preserve_error_and_cancelled_markers(self):
        for limit in (0, 3):
            with (
                self.subTest(limit=limit),
                mock.patch.object(self.app, "MAX_OUT", limit),
            ):
                result = self.app.run_tool("bash", {"cmd": "exit 7"})
                self.assertTrue(result.startswith("error:"))
                self.assertIn("bash", self.state.check(self.workspace))
                with mock.patch.object(
                    self.app.ui, "confirm", return_value="cancelled: denied"
                ):
                    result = self.app.run_tool("bash", {"cmd": "exit 0"})
                self.assertTrue(result.startswith("cancelled:"))
                self.assertIn("bash", self.state.check(self.workspace))

    def test_unsuccessful_task_stop_reasons_never_satisfy_gate(self):
        self.state.gate = CompletionGate(required_tools=("task",))
        for reason in (
            "max_turns",
            "max_tokens",
            "tool_errors",
            "no_structured_output",
            "malformed_tool_call",
            "cancelled",
        ):
            with (
                self.subTest(reason=reason),
                mock.patch.object(self.app, "run_agent_turn", return_value=reason),
            ):
                result = self.app.run_tool("task", {"prompt": "work"})
                prefix = "cancelled:" if reason == "cancelled" else "error:"
                self.assertTrue(result.startswith(prefix))
                self.assertIn(reason, result)
                self.assertIn("task", self.state.check(self.workspace))
                self.assertFalse(self.state.receipt["passed"])
                self.assertEqual(self.app.ui._subagent_depth(), 0)


class TestDelegateCompletionWorker(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)

    @staticmethod
    def plain_reply(text):
        return {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    def test_sequential_delegate_read_does_not_replace_parent_read(self):
        def reply(body):
            outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            parent = any(t["function"]["name"] == "respond" for t in body["tools"])
            if not parent:
                return (
                    self.plain_reply("I read the record")
                    if outputs
                    else self.http.call("read", {"path": "case.txt"})
                )
            if not outputs:
                return self.http.call("task", {"prompt": "Read the record"})
            if len(outputs) == 1:
                return self.http.call("respond", {"answer": "The delegate read it"})
            if len(outputs) == 2:
                self.assertIn('"tools": ["read"]', outputs[-1])
                return self.http.call("read", {"path": "case.txt"})
            return self.http.call("respond", {"answer": "I read it too"})

        self.http.reply = reply
        result = self.http.agent(
            tools=("read", "task"),
            completion_gate=CompletionGate(required_tools=("read", "task")),
        ).run("test", schema=api_tests.SCHEMA, trace="content", max_model_calls=6)
        self.assertFalse(result.is_error)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(result.model_calls_started, 6)
        responses = [row for row in result.tool_trace if row["tool"] == "respond"]
        self.assertEqual([row["status"] for row in responses], ["error", "returned"])

    def test_exhausted_real_delegate_cannot_satisfy_required_task(self):
        def reply(body):
            parent = any(t["function"]["name"] == "respond" for t in body["tools"])
            if not parent:
                return self.http.call("read", {"path": "case.txt"})
            outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            return (
                self.http.call("respond", {"answer": "claimed task success"})
                if outputs
                else self.http.call("task", {"prompt": "Keep reading"})
            )

        self.http.reply = reply
        result = self.http.agent(
            tools=("read", "task"),
            completion_gate=CompletionGate(required_tools=("task",)),
        ).run(
            "test",
            schema=api_tests.SCHEMA,
            trace="content",
            max_turns=2,
            max_model_calls=14,
        )
        self.assertTrue(result.is_error)
        self.assertFalse(result.completion["passed"])
        self.assertIsNone(result.structured_output)
        task = next(row for row in result.tool_trace if row["tool"] == "task")
        self.assertEqual(task["status"], "error")
        self.assertIn("subagent stopped: max_turns", task["result"])

    def test_parallel_tasks_are_credited_without_crediting_their_children(self):
        def reply(body):
            outputs = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            parent = any(t["function"]["name"] == "respond" for t in body["tools"])
            if not parent:
                return (
                    self.plain_reply("Read complete")
                    if outputs
                    else self.http.call("read", {"path": "case.txt"})
                )
            if not outputs:
                batch = self.http.call("task", {"prompt": "Read first"})
                second = self.http.call("task", {"prompt": "Read second"})["choices"][
                    0
                ]["message"]["tool_calls"][0]
                second["id"] = "second"
                batch["choices"][0]["message"]["tool_calls"].append(second)
                return batch
            if len(outputs) == 2:
                return self.http.call("respond", {"answer": "Delegates read it"})
            if len(outputs) == 3:
                self.assertIn('"tools": ["read"]', outputs[-1])
                return self.http.call("read", {"path": "case.txt"})
            return self.http.call("respond", {"answer": "I read it too"})

        self.http.reply = reply
        result = self.http.agent(
            tools=("read", "task"),
            completion_gate=CompletionGate(required_tools=("read", "task")),
        ).run("test", schema=api_tests.SCHEMA, trace="content", max_model_calls=8)
        self.assertFalse(result.is_error)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(result.model_calls_started, 8)
