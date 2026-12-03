"""Verify target-runtime gates with deterministic tests and optional real Docker execution."""

import dataclasses
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from tests import test_api as api_tests
from wrencode.api import AgentCancelled
from wrencode.completion import CompletionGate, GateState
from wrencode.verification import PythonVerification

IMAGE = os.environ.get("WRENCODE_VERIFY_IMAGE", "")
REQUIRE = os.environ.get("WRENCODE_REQUIRE_VERIFICATION") == "1"
DUMMY = "sha256:" + "1" * 64


class TestVerificationConfig(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.checks = self.root / "checks.py"
        self.checks.write_text("assert True\n")
        (self.work / "solution.py").write_text("answer=42\n")

    def config(self, **kwargs):
        return PythonVerification(DUMMY, str(self.checks), **kwargs)

    def test_pins_checks_and_rejects_mutation(self):
        v = self.config()
        self.checks.write_text("assert False\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            dataclasses.replace(v)
        self.assertFalse(v.verify(self.work)["passed"])

    def test_rejects_unpinned_images_bad_paths_and_limits(self):
        with self.assertRaises(ValueError):
            PythonVerification("python:latest", str(self.checks))
        for values in (
            {"files": ("../secret",)},
            {"files": ("/secret",)},
            {"files": ("a,b",)},
            {"files": ()},
            {"timeout": 0},
            {"timeout": float("nan")},
            {"max_attempts": 0},
            {"docker_host": "tcp://host:2375"},
        ):
            with self.assertRaises(ValueError):
                self.config(**values)

    def test_missing_and_symlink_files_fail_without_docker(self):
        v = self.config()
        (self.work / "solution.py").unlink()
        with mock.patch("wrencode.verification.subprocess.Popen") as popen:
            self.assertFalse(v.verify(self.work)["passed"])
            (self.work / "solution.py").symlink_to(self.checks)
            self.assertFalse(v.verify(self.work)["passed"])
            popen.assert_not_called()

    def test_changed_candidate_invalidates_success(self):
        v = self.config()

        def execute(*args):
            (self.work / "solution.py").write_text("changed=1\n")
            return {"passed": True}

        with mock.patch.object(PythonVerification, "_execute", side_effect=execute):
            result = v.verify(self.work)
        self.assertFalse(result["passed"])
        self.assertIn("changed", result["error"])

    def test_unavailable_runtime_is_not_success(self):
        with mock.patch("wrencode.verification.shutil.which", return_value=None):
            result = self.config().verify(self.work)
        self.assertFalse(result["passed"])
        self.assertIn("unavailable", result["error"])

    def test_rechecks_every_candidate_and_bounds_attempts(self):
        state = GateState(CompletionGate(verification=self.config(max_attempts=2)))
        with mock.patch.object(
            PythonVerification,
            "verify",
            side_effect=[{"passed": True}, {"passed": False}],
        ) as check:
            self.assertEqual(state.check(self.work), "")
            (self.work / "solution.py").write_text("new=1\n")
            self.assertIn("failed", state.check(self.work))
            self.assertIn("budget exhausted", state.check(self.work))
            self.assertEqual(check.call_count, 2)
        self.assertFalse(state.receipt["passed"])


@unittest.skipUnless(
    IMAGE or REQUIRE, "set WRENCODE_VERIFY_IMAGE to a pinned local CPython image"
)
class TestDockerVerification(unittest.TestCase):
    def setUp(self):
        self.http = api_tests.TestAgent()
        self.http.setUp()
        self.addCleanup(self.http.doCleanups)
        self.work = self.http.agent().workspace
        self.checks = self.http.root / "checks.py"
        self.checks.write_text("import solution\nassert solution.answer == 42\n")
        (self.work / "solution.py").write_text("answer=42\n")
        self.v = PythonVerification(IMAGE, str(self.checks))

    def test_real_runtime_receipt_and_environment_isolation(self):
        self.checks.write_text(
            'import os,socket,pathlib,solution\nassert solution.answer==42\nassert "OPENAI_API_KEY" not in os.environ\nassert os.geteuid()==65534\ntry:\n pathlib.Path("solution.py").write_text("changed")\nexcept OSError: pass\nelse: raise AssertionError("writable candidate")\nassert not pathlib.Path("/var/run/docker.sock").exists()\nassert len(pathlib.Path("/proc/net/route").read_text().splitlines()) == 1\n'
        )
        v = PythonVerification(IMAGE, str(self.checks))
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "fixture-secret"}):
            r = v.verify(self.work)
        self.assertTrue(r["passed"], r)
        self.assertEqual(
            r["artifacts"]["solution.py"], hashlib.sha256(b"answer=42\n").hexdigest()
        )
        self.assertTrue(r["cleanup_ok"])

    def test_target_version_mismatch_and_early_exit_fail(self):
        self.assertFalse(
            dataclasses.replace(self.v, python_version="3.9").verify(self.work)[
                "passed"
            ]
        )
        (self.work / "solution.py").write_text("import os\nos._exit(0)\n")
        self.assertFalse(self.v.verify(self.work)["passed"])

    def test_cpython_rejects_monty_regex_false_positive(self):
        self.checks.write_text(
            "import solution\nassert solution.allowed_filename('a.txt')\nassert not solution.allowed_filename('a.txt\\n')\n"
        )
        v = PythonVerification(IMAGE, str(self.checks))
        (self.work / "solution.py").write_text(
            "import re\ndef allowed_filename(n): return bool(re.match(r'^[A-Za-z0-9_-]+\\.txt$',n))\n"
        )
        self.assertFalse(v.verify(self.work)["passed"])
        (self.work / "solution.py").write_text(
            "import re\ndef allowed_filename(n): return bool(re.fullmatch(r'[A-Za-z0-9_-]+\\.txt',n))\n"
        )
        self.assertTrue(v.verify(self.work)["passed"])

    def test_cpython_supports_json_hook_rejected_by_monty(self):
        self.checks.write_text(
            'import solution\nassert solution.parse(\'{"a":1}\')=={"a":1}\ntry: solution.parse(\'{"a":1,"a":2}\')\nexcept ValueError: pass\nelse: raise AssertionError("duplicate accepted")\n'
        )
        v = PythonVerification(IMAGE, str(self.checks))
        (self.work / "solution.py").write_text(
            'import json\ndef pairs(items):\n d={}\n for k,v in items:\n  if k in d: raise ValueError("duplicate")\n  d[k]=v\n return d\ndef parse(raw): return json.loads(raw,object_pairs_hook=pairs)\n'
        )
        self.assertTrue(v.verify(self.work)["passed"])

    def test_timeout_removes_container_and_bounds_output(self):
        (self.work / "solution.py").write_text(
            'import time\nprint("x"*50000,flush=True)\ntime.sleep(30)\n'
        )
        before = time.monotonic()
        result = dataclasses.replace(self.v, timeout=1).verify(self.work)
        self.assertFalse(result["passed"])
        self.assertTrue(result["timed_out"])
        self.assertTrue(result["cleanup_ok"])
        self.assertLess(time.monotonic() - before, 10)
        self.assertLessEqual(len(result["diagnostics"]), 16000)
        self.assertTrue(result["diagnostics_truncated"])

    def test_worker_must_repair_before_respond_is_accepted(self):
        agent = self.http.agent(
            completion_gate=CompletionGate(verification=self.v),
            tools=("write",),
            allow=("write(solution.py)",),
        )
        (agent.workspace / "solution.py").write_text("answer=0\n")

        def reply(body):
            results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            if len(results) == 1:
                self.assertIn("verification failed", results[0])
                return self.http.call(
                    "write", {"path": "solution.py", "content": "answer=42\n"}
                )
            return self.http.call("respond", {"answer": "verified"})

        self.http.reply = reply
        result = agent.run("test", schema=api_tests.SCHEMA, trace="off")
        self.assertFalse(result.is_error, result)
        self.assertTrue(result.completion["passed"])
        self.assertEqual(result.completion["verification_attempts"], 2)

    def test_verification_attempt_budget_stops_repeat_checks(self):
        agent = self.http.agent(
            completion_gate=CompletionGate(
                verification=dataclasses.replace(self.v, max_attempts=1)
            ),
            tools=(),
        )
        (agent.workspace / "solution.py").write_text("answer=0\n")
        self.http.reply = lambda b: self.http.call("respond", {"answer": "trust me"})
        result = agent.run(
            "test", schema=api_tests.SCHEMA, max_turns=3, trace="content"
        )
        self.assertTrue(result.is_error)
        self.assertIn("budget exhausted", result.tool_trace[-1]["result"])

    def test_interruption_removes_daemon_owned_container(self):
        (self.work / "solution.py").write_text("import time\ntime.sleep(60)\n")
        identifier = uuid.uuid4().hex
        name = "wrencode-verify-" + identifier
        script = (
            "import json,sys,types; from unittest.mock import patch; "
            "from pathlib import Path; from wrencode.verification import PythonVerification; "
            "v=PythonVerification(**json.loads(sys.argv[1])); "
            "p=patch('wrencode.verification.uuid.uuid4',return_value=types.SimpleNamespace(hex=sys.argv[3])); "
            "p.start(); v.verify(Path(sys.argv[2]))"
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                script,
                json.dumps(dataclasses.asdict(self.v)),
                str(self.work),
                identifier,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        base = ["docker", "--host", self.v.docker_host]
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                check = subprocess.run(
                    [*base, "inspect", "--format", "{{.State.Running}}", name],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                if check.stdout.strip() == b"true":
                    break
                time.sleep(0.05)
            else:
                self.fail("verification container did not start")
            proc.send_signal(signal.SIGINT)
            proc.communicate(timeout=10)
            check = subprocess.run(
                [*base, "inspect", name], capture_output=True, timeout=5, check=False
            )
            self.assertNotEqual(check.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=5)
            subprocess.run(
                [*base, "rm", "-f", name], capture_output=True, timeout=5, check=False
            )

    def test_agent_cancellation_cleans_up_target_verification(self):
        self.checks.write_text(
            "# cancellation " + uuid.uuid4().hex + "\nimport solution\n"
        )
        verification = PythonVerification(IMAGE, str(self.checks), timeout=60)
        agent = self.http.agent(
            tools=(), completion_gate=CompletionGate(verification=verification)
        )
        (agent.workspace / "solution.py").write_text("import time\ntime.sleep(60)\n")
        self.http.reply = lambda body: self.http.call("respond", {"answer": "done"})
        cancel = threading.Event()
        command = [
            "docker",
            "--host",
            verification.docker_host,
            "ps",
            "-q",
            "--filter",
            f"label=wrencode.verification.checks={verification.checks_sha256}",
        ]
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(
                agent.run, "test", schema=api_tests.SCHEMA, cancel=cancel
            )
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    result = subprocess.run(
                        command, capture_output=True, timeout=5, check=False
                    )
                    if result.stdout.strip():
                        break
                    time.sleep(0.05)
                else:
                    self.fail("worker verification container did not start")
            finally:
                cancel.set()
            with self.assertRaises(AgentCancelled):
                future.result(timeout=20)
        result = subprocess.run(command, capture_output=True, timeout=5, check=False)
        self.assertEqual(result.stdout.strip(), b"")
