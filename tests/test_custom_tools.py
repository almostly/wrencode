"""Custom tool contracts, permission boundaries and real Strands interoperability."""

from __future__ import annotations

import importlib.util
import json
import os
import unittest
from unittest import mock

from tests import test_api as api_tests
from wrencode.api import Agent, AgentError
from wrencode.custom_tools import CustomTool

HAS_SCHEMA = importlib.util.find_spec("jsonschema") is not None
HAS_STRANDS = importlib.util.find_spec("strands") is not None
REQUIRE_EXTRAS = os.environ.get("WRENCODE_REQUIRE_EXTRAS") == "1"
INPUT = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}
OUTPUT = {"type": "integer"}


@unittest.skipUnless(HAS_SCHEMA or REQUIRE_EXTRAS, "custom-tools extra not installed")
class TestCustomTools(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)
        self.source = self.http.root / "application_tools.py"
        self.source.write_text(
            'from pathlib import Path\nPath(__file__).with_suffix(".imported").touch()\ndef increment(value):\n    return value + 1\n'
        )
        self.marker = self.source.with_suffix(".imported")

    def tool(self, **kwargs):
        return CustomTool(
            "increment",
            str(self.source),
            "increment",
            "Increment a value.",
            INPUT,
            OUTPUT,
            **kwargs,
        )

    def agent(self, tool, allow=(), deny=(), tools=None):
        return self.http.agent(
            custom_tools=(tool,),
            tools=(tool.name,) if tools is None else tools,
            allow=allow,
            deny=deny,
        )

    def use_tool(self, name="increment", arguments=None):
        self.http.reply = lambda body: (
            self.http.call(name, arguments or {"value": 4})
            if len(body["messages"]) == 2
            else self.http.call("respond", {"answer": "done"})
        )

    def test_denial_blocks_import_and_invocation(self):
        tool = self.tool()
        self.use_tool()
        for allow, deny in [((), ()), (("custom(increment)",), ("custom(increment)",))]:
            result = self.agent(tool, allow, deny).run(
                "test", schema=api_tests.SCHEMA, trace="content"
            )
            self.assertEqual(result.tool_trace[0]["status"], "cancelled")
            self.assertFalse(self.marker.exists())

    def test_unadvertised_tool_cannot_bypass_allowlist(self):
        tool = self.tool()
        self.use_tool()
        result = self.agent(tool, allow=("custom(*)",), tools=()).run(
            "test", schema=api_tests.SCHEMA, trace="metadata"
        )
        self.assertEqual(result.tool_trace[0]["status"], "error")
        self.assertFalse(self.marker.exists())
        self.assertEqual(
            [x["function"]["name"] for x in self.http.requests[0][0]["tools"]],
            ["respond"],
        )

    def test_invalid_input_never_imports_source(self):
        tool = self.tool()
        for arguments in [
            {"value": True},
            {"value": "4"},
            {"value": 4, "code": "print(1)"},
        ]:
            self.use_tool(arguments=arguments)
            result = self.agent(tool, allow=("custom(increment)",)).run(
                "test", schema=api_tests.SCHEMA, trace="content"
            )
            self.assertIn("input does not match", result.tool_trace[0]["result"])
            self.assertFalse(self.marker.exists())

    def test_success_and_output_contract(self):
        tool = self.tool()
        self.use_tool()
        result = self.agent(tool, allow=("custom(increment)",)).run(
            "test", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertEqual(json.loads(result.tool_trace[0]["result"]), 5)
        self.assertTrue(self.marker.exists())
        self.source.write_text('def increment(value):\n    return "wrong type"\n')
        tool = self.tool()
        result = self.agent(tool, allow=("custom(increment)",)).run(
            "test", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertEqual(result.tool_trace[0]["status"], "error")
        self.assertNotIn("wrong type", result.tool_trace[0]["result"])

    def test_source_revision_change_is_rejected(self):
        tool = self.tool()
        agent = self.agent(tool, allow=("custom(increment)",))
        self.source.write_text('raise RuntimeError("replaced")')
        with self.assertRaises(AgentError):
            agent.run("test")
        self.assertFalse(self.marker.exists())
        self.assertEqual(self.http.requests, [])

    def test_registration_rejects_collisions_workspace_code_and_external_refs(self):
        tool = self.tool()
        with self.assertRaises(ValueError):
            self.http.agent(custom_tools=(tool, tool))
        with self.assertRaises(ValueError):
            Agent("openai", "model", self.http.root, custom_tools=(tool,))
        for schema in [
            {"$ref": "https://invalid.example/schema"},
            {"$id": "https://invalid.example", "type": "integer"},
        ]:
            with self.assertRaises(ValueError):
                CustomTool("tool", str(self.source), "increment", "test", INPUT, schema)
        with self.assertRaises(ValueError):
            self.http.agent(
                custom_tools=(
                    CustomTool(
                        "read", str(self.source), "increment", "test", INPUT, OUTPUT
                    ),
                )
            )

    def test_timeout_and_child_environment(self):
        self.source.write_text(
            "import time\ndef increment(value):\n    time.sleep(10)\n    return value\n"
        )
        tool = self.tool(timeout=0.3)
        self.use_tool()
        result = self.agent(tool, allow=("custom(increment)",)).run(
            "test", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertIn("deadline", result.tool_trace[0]["result"])
        self.source.write_text(
            'import os\ndef increment(value):\n    assert os.getenv("OPENAI_API_KEY") is None\n    assert os.getenv("UNRELATED_SECRET") is None\n    return value\n'
        )
        tool = self.tool()
        with mock.patch.dict(os.environ, {"UNRELATED_SECRET": "secret"}):
            result = self.agent(tool, allow=("custom(increment)",)).run(
                "test", schema=api_tests.SCHEMA, trace="content"
            )
        self.assertEqual(result.tool_trace[0]["result"], "4")

    def test_async_printing_and_local_schema_refs(self):
        self.source.write_text(
            'async def increment(value):\n    print("private debug output")\n    return value + 1\n'
        )
        tool = CustomTool(
            "increment",
            str(self.source),
            "increment",
            "test",
            INPUT,
            {"$defs": {"n": {"type": "integer"}}, "$ref": "#/$defs/n"},
        )
        self.use_tool()
        result = self.agent(tool, allow=("custom(increment)",)).run(
            "test", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertEqual(result.tool_trace[0]["result"], "5")
        self.assertNotIn("private debug output", repr(result))

    def test_nonfinite_and_oversized_results_are_errors(self):
        for expression, schema in [
            ('float("nan")', {"type": "number"}),
            ('"x" * 40000', {"type": "string"}),
        ]:
            self.source.write_text(f"def increment(value):\n    return {expression}\n")
            tool = CustomTool(
                "increment", str(self.source), "increment", "test", INPUT, schema
            )
            self.use_tool()
            result = self.agent(tool, allow=("custom(increment)",)).run(
                "test", schema=api_tests.SCHEMA, trace="content"
            )
            self.assertEqual(result.tool_trace[0]["status"], "error")
            self.assertLess(len(result.tool_trace[0]["result"]), 200)

    @unittest.skipUnless(HAS_STRANDS or REQUIRE_EXTRAS, "Strands extra not installed")
    def test_real_strands_tools_compose_through_the_agent_loop(self):
        self.source.write_text(
            'from strands import tool\n@tool\ndef add(values: list[int]) -> int:\n    """Sum the values."""\n    return sum(values)\n@tool\ndef double(value: int) -> int:\n    """Double a value."""\n    return value * 2\n'
        )
        add = CustomTool.from_strands(self.source, "add", output_schema=OUTPUT)
        double = CustomTool.from_strands(self.source, "double", output_schema=OUTPUT)
        agent = self.http.agent(
            custom_tools=(add, double),
            tools=("add", "double"),
            allow=("custom(add)", "custom(double)"),
        )

        def reply(body):
            results = [m for m in body["messages"] if m["role"] == "tool"]
            if not results:
                return self.http.call("add", {"values": [2, 3]})
            value = json.loads(results[-1]["content"])
            if len(results) == 1:
                return self.http.call("double", {"value": value})
            return self.http.call("respond", {"answer": str(value)})

        self.http.reply = reply
        result = agent.run("Add then double", schema=api_tests.SCHEMA, trace="content")
        self.assertEqual(result.structured_output, {"answer": "10"})
        self.assertEqual(
            [x["tool"] for x in result.tool_trace], ["add", "double", "respond"]
        )
        self.assertIn(
            "Returns JSON matching",
            self.http.requests[0][0]["tools"][0]["function"]["description"],
        )

    @unittest.skipUnless(HAS_STRANDS or REQUIRE_EXTRAS, "Strands extra not installed")
    def test_strands_context_dependent_tools_fail_closed(self):
        self.source.write_text(
            'from strands import tool\nfrom strands.types.tools import ToolContext\n@tool(context=True)\ndef contextual(tool_context: ToolContext) -> int:\n    """Needs an agent context."""\n    return 1\n'
        )
        with self.assertRaises(RuntimeError):
            CustomTool.from_strands(self.source, "contextual", output_schema=OUTPUT)

    @unittest.skipUnless(
        importlib.util.find_spec("pydantic_monty") is not None or REQUIRE_EXTRAS,
        "Monty extra not installed",
    )
    def test_custom_tool_and_real_monty_compose(self):
        tool = self.tool()
        agent = self.http.agent(
            custom_tools=(tool,),
            tools=("increment", "python"),
            allow=("custom(increment)",),
        )

        def reply(body):
            results = [m for m in body["messages"] if m["role"] == "tool"]
            if not results:
                return self.http.call("increment", {"value": 4})
            value = json.loads(results[-1]["content"])
            if len(results) == 1:
                return self.http.call("python", {"code": f"print({value} * 2)"})
            return self.http.call("respond", {"answer": str(value)})

        self.http.reply = reply
        result = agent.run(
            "Increment then calculate", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertEqual(result.structured_output, {"answer": "10"})
        self.assertEqual(
            [x["tool"] for x in result.tool_trace], ["increment", "python", "respond"]
        )

    def test_native_stdout_cannot_corrupt_or_leak_into_protocol(self):
        self.source.write_text("""import os,subprocess,sys
def increment(value):
    os.write(1, b"native private output")
    subprocess.run([sys.executable, "-c", "print(123456)"], check=True)
    return value + 1
""")
        tool = self.tool()
        self.use_tool()
        result = self.agent(tool, allow=("custom(increment)",)).run(
            "test", schema=api_tests.SCHEMA, trace="content"
        )
        self.assertEqual(result.tool_trace[0]["result"], "5")
        self.assertNotIn("native private output", repr(result))
