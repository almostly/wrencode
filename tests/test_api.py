"""Exercise real independent workers against a deterministic local HTTP provider."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shlex
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from wrencode.api import Agent, AgentError
from wrencode.sampling import Sampling

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.requests = []
        self.lock = threading.Lock()
        self.reply = self.normal_reply
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with owner.lock:
                    owner.requests.append((body, dict(self.headers)))
                response = owner.reply(body)
                data = json.dumps(response).encode()
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def agent(self, model="one", **kwargs):
        workspace = self.root / model
        workspace.mkdir(exist_ok=True)
        (workspace / "case.txt").write_text(model)
        return Agent(
            "openai",
            model,
            workspace,
            api_key=f"key-{model}",
            api_base=self.url,
            **kwargs,
        )

    @staticmethod
    def call(name, args):
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args),
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    def normal_reply(self, body):
        observed = [m for m in body["messages"] if m["role"] == "tool"]
        if not observed:
            return self.call("read", {"path": "case.txt"})
        return self.call("respond", {"answer": body["model"]})

    def test_anthropic_workspaces_are_explicit_and_isolated_between_workers(self):
        from dataclasses import replace

        def reply(body):
            return {
                "content": [{"type": "text", "text": "ready"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }

        self.reply = reply
        agents = [
            replace(
                self.agent(name, tools=()),
                backend="anthropic",
                anthropic_workspace_id=workspace,
            )
            for name, workspace in [
                ("first", "wrkspc_first"),
                ("second", "wrkspc_second"),
                ("empty", ""),
            ]
        ]
        with (
            mock.patch.dict(os.environ, {"ANTHROPIC_WORKSPACE_ID": "wrkspc_ambient"}),
            ThreadPoolExecutor(3) as pool,
        ):
            results = list(pool.map(lambda a: a.run("test"), agents))
        self.assertTrue(all(not r.is_error for r in results))
        headers = {
            body["model"]: {k.lower(): v for k, v in header.items()}
            for body, header in self.requests
        }
        self.assertEqual(headers["first"]["anthropic-workspace-id"], "wrkspc_first")
        self.assertEqual(headers["second"]["anthropic-workspace-id"], "wrkspc_second")
        self.assertNotIn("anthropic-workspace-id", headers["empty"])

    def test_anthropic_workspace_rejects_wrong_provider_and_header_injection(self):
        from dataclasses import replace

        agent = self.agent()
        for workspace in ("wrkspc_first", "wrkspc_bad\r\nInjected: yes"):
            with self.assertRaises(ValueError):
                replace(agent, anthropic_workspace_id=workspace)
        with self.assertRaises(ValueError):
            replace(agent, backend="anthropic", anthropic_workspace_id="wrkspc_bad\n")
        with self.assertRaises(TypeError):
            replace(agent, backend="anthropic", anthropic_workspace_id=1)

    def test_concurrent_providers_have_separate_settings_and_usage(self):
        first = self.agent("first")
        second = Agent(
            "openrouter",
            "second",
            self.agent("second").workspace,
            api_key="key-second",
            api_base=self.url,
            tools=(),
        )
        ambient = {
            "MODEL": "wrong",
            "BACKEND": "wrong",
            "OPENAI_API_KEY": "ambient-secret",
            "WRENCODE_AUTO_APPROVE": "1",
            "WRENCODE_TOOL_ENV_ALLOW": "OPENAI_API_KEY",
        }
        with mock.patch.dict(os.environ, ambient), ThreadPoolExecutor(2) as pool:
            before = dict(os.environ)
            jobs = [
                pool.submit(
                    a.run,
                    "Read and answer",
                    schema=SCHEMA,
                    trace="content",
                    sampling=Sampling(temperature=t, max_tokens=123),
                )
                for a, t in [(first, 0), (second, 0.8)]
            ]
            results = [job.result() for job in jobs]
            self.assertEqual(dict(os.environ), before)
        self.assertEqual([r.backend for r in results], ["openai", "openrouter"])
        self.assertEqual(
            [r.structured_output for r in results],
            [{"answer": "first"}, {"answer": "second"}],
        )
        self.assertTrue(all(not r.is_error for r in results))
        for result in results:
            self.assertEqual(result.usage["model_calls"], 2)
            self.assertEqual(result.usage["input_tokens"], 20)
        self.assertIn("first", results[0].tool_trace[0]["result"])
        self.assertEqual(results[1].tool_trace[0]["status"], "error")
        for body, headers in self.requests:
            model = body["model"]
            self.assertEqual(headers["Authorization"], f"Bearer key-{model}")
            self.assertEqual(body["temperature"], 0 if model == "first" else 0.8)
            self.assertEqual(body["max_tokens"], 123)
            names = [t["function"]["name"] for t in body["tools"]]
            self.assertEqual(
                names,
                ["respond"]
                if model == "second"
                else ["read", "glob", "grep", "respond"],
            )

    def test_disabled_write_cannot_execute_and_trace_is_metadata_only(self):
        agent = self.agent()
        self.reply = lambda body: (
            self.call("write", {"path": "bad.txt", "content": "sensitive"})
            if len(body["messages"]) == 2
            else self.call("respond", {"answer": "done"})
        )
        result = agent.run("Write", schema=SCHEMA, trace="metadata")
        self.assertFalse((agent.workspace / "bad.txt").exists())
        self.assertEqual(result.tool_trace[0]["status"], "error")
        self.assertNotIn("sensitive", repr(result.tool_trace))
        self.assertNotIn("result", result.tool_trace[0])

    def test_allowed_write_needs_explicit_rule_despite_ambient_auto_approve(self):
        agent = self.agent(tools=("write",))
        self.reply = lambda body: (
            self.call("write", {"path": "allowed.txt", "content": "ok"})
            if len(body["messages"]) == 2
            else self.call("respond", {"answer": "done"})
        )
        with mock.patch.dict(os.environ, {"WRENCODE_AUTO_APPROVE": "1"}):
            result = agent.run("Write", schema=SCHEMA, trace="metadata")
        self.assertEqual(result.tool_trace[0]["status"], "cancelled")
        self.assertFalse((agent.workspace / "allowed.txt").exists())
        permitted = self.agent(tools=("write",), allow=("write(allowed.txt)",))
        result = permitted.run("Write", schema=SCHEMA)
        self.assertFalse(result.is_error)
        self.assertEqual((agent.workspace / "allowed.txt").read_text(), "ok")
        self.assertEqual(result.tool_trace, ())

    def test_project_dotenv_and_python_modules_are_not_loaded(self):
        agent = self.agent()
        (agent.workspace / ".env").write_text(
            "OPENAI_API_KEY=project-secret\nWRENCODE_AUTO_APPROVE=1"
        )
        (agent.workspace / "wrencode.py").write_text("raise RuntimeError('shadowed')")
        (agent.workspace / "AGENTS.md").write_text("UNTRUSTED-INSTRUCTIONS")
        result = agent.run("Read", schema=SCHEMA)
        self.assertFalse(result.is_error)
        self.assertNotIn("UNTRUSTED-INSTRUCTIONS", json.dumps(self.requests))
        self.assertNotIn("project-secret", json.dumps(self.requests))
        self.assertNotIn("key-one", repr(agent))

    def test_explicit_key_is_redacted_if_provider_echoes_it(self):
        agent = self.agent()
        self.reply = lambda body: self.call("respond", {"answer": "key-one"})
        result = agent.run("Answer", schema=SCHEMA, trace="content")
        self.assertEqual(result.structured_output, {"answer": "[redacted]"})
        self.assertNotIn("key-one", repr(result))

    def test_budget_exhaustion_and_timeout(self):
        agent = self.agent()
        self.reply = lambda body: self.call("read", {"path": "case.txt"})
        result = agent.run("Read", schema=SCHEMA, max_turns=1)
        self.assertTrue(result.is_error)
        self.assertEqual(result.stop_reason, "max_turns")

        def delayed(body):
            time.sleep(2)
            return self.call("respond", {"answer": "late"})

        self.reply = delayed
        with self.assertRaises(TimeoutError):
            agent.run("Wait", timeout=0.4)

    def test_invalid_configuration_rejected_without_requests(self):
        agent = self.agent()
        for kwargs in [{"max_turns": 0}, {"timeout": float("nan")}, {"trace": "all"}]:
            with self.assertRaises(ValueError):
                agent.run("test", **kwargs)
        with self.assertRaises(ValueError):
            self.agent(allow=("invalid",))
        self.assertEqual(self.requests, [])

    def test_protocol_failure_does_not_expose_raw_worker_output(self):
        agent = self.agent()
        with mock.patch("wrencode.api.subprocess.Popen") as spawn:
            spawn.return_value.communicate.return_value = (
                "private broken protocol",
                None,
            )
            spawn.return_value.returncode = 2
            with self.assertRaisesRegex(AgentError, "diagnostics suppressed") as caught:
                agent.run("test")
        self.assertNotIn("private", str(caught.exception))

    def test_workspace_escape_is_rejected(self):
        agent = self.agent()
        (self.root / "hidden.txt").write_text("hidden-evidence")
        self.reply = lambda body: (
            self.call("read", {"path": "../hidden.txt"})
            if len(body["messages"]) == 2
            else self.call("respond", {"answer": "done"})
        )
        result = agent.run("Read", schema=SCHEMA, trace="content")
        self.assertIn("outside workspace", result.tool_trace[0]["result"])
        self.assertNotIn("hidden-evidence", repr(result))

    @unittest.skipUnless(os.name == "posix", "POSIX shell command fixture")
    def test_tool_environment_does_not_inherit_worker_or_ambient_keys(self):
        agent = self.agent()
        (agent.workspace / ".env").write_text("OTHER_API_KEY=project-secret")
        code = "import os; print([os.getenv(k) for k in ['OPENAI_API_KEY', 'OTHER_API_KEY', 'AMBIENT_TOKEN']])"
        command = shlex.join([sys.executable, "-c", code])
        agent = self.agent(tools=("bash",), allow=(f"bash({command})",))
        self.reply = lambda body: (
            self.call("bash", {"cmd": command})
            if len(body["messages"]) == 2
            else self.call("respond", {"answer": "done"})
        )
        with mock.patch.dict(
            os.environ,
            {
                "AMBIENT_TOKEN": "ambient-secret",
                "WRENCODE_TOOL_ENV_ALLOW": "OPENAI_API_KEY",
            },
        ):
            result = agent.run("Check", schema=SCHEMA, trace="content")
        self.assertEqual(result.tool_trace[0]["result"], "[None, None, None]")

    @unittest.skipUnless(os.name == "posix", "POSIX signal and shell cleanup")
    def test_timeout_cleans_up_an_active_shell_child(self):
        agent = self.agent()
        code = (
            "import pathlib,time; pathlib.Path('started').touch(); "
            "time.sleep(2); pathlib.Path('leaked').touch()"
        )
        command = shlex.join([sys.executable, "-c", code])
        agent = self.agent(tools=("bash",), allow=(f"bash({command})",))
        self.reply = lambda body: self.call("bash", {"cmd": command})
        with self.assertRaises(TimeoutError):
            agent.run("Run", timeout=1)
        self.assertTrue((agent.workspace / "started").exists())
        time.sleep(2)
        self.assertFalse((agent.workspace / "leaked").exists())

    def test_delegates_keep_application_instructions_and_tool_policy(self):
        agent = self.agent(
            tools=("task", "read"), instructions="APPLICATION-INSTRUCTIONS"
        )
        (agent.workspace / "AGENTS.md").write_text("WORKSPACE-INSTRUCTIONS")

        def delegated(body):
            child = body["messages"][1]["content"] == "child"
            observed = any(m["role"] == "tool" for m in body["messages"])
            if child:
                if not observed:
                    return self.call("read", {"path": "case.txt"})
                return {
                    "choices": [
                        {"message": {"role": "assistant", "content": "child answer"}}
                    ]
                }
            if not observed:
                return self.call("task", {"prompt": "child"})
            return self.call("respond", {"answer": "done"})

        self.reply = delegated
        result = agent.run(
            "root", schema=SCHEMA, trace="metadata", sampling=Sampling(0.6)
        )
        self.assertFalse(result.is_error)
        self.assertEqual(
            [event["tool"] for event in result.tool_trace], ["read", "task", "respond"]
        )
        for body, _ in self.requests:
            self.assertIn("APPLICATION-INSTRUCTIONS", body["messages"][0]["content"])
            self.assertNotIn("WORKSPACE-INSTRUCTIONS", body["messages"][0]["content"])
            self.assertEqual(body["temperature"], 0.6)
            self.assertLessEqual(
                {t["function"]["name"] for t in body["tools"]},
                {"read", "task", "respond"},
            )
