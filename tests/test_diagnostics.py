"""Check honest model discovery and CLI diagnostics without network access."""

from __future__ import annotations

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


class TestDiagnostics(unittest.TestCase):
    """Keep reported catalogs separate from picker suggestions."""

    def setUp(self) -> None:
        """Isolate configuration, permissions, workspace and both network probes."""
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = pathlib.Path(root.name)
        rules = mock.Mock()
        rules.rules.return_value = []
        rules.project_allow_rules.return_value = []
        patches = (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(configure, "resolve_configuration"),
            mock.patch.object(app, "workspace_root", return_value=self.root),
            mock.patch.object(app, "tool_specs", return_value=[]),
            mock.patch.multiple(
                backends,
                CONFIG_DIR=self.root / "config",
                PROFILE=ModelProfile(),
                OLLAMA_OVERRIDE="",
            ),
            mock.patch.object(commands.permissions, "Permissions", return_value=rules),
            mock.patch.object(commands.subprocess, "run"),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.probes = []
        for module in (configure, backends):
            patch = mock.patch.object(
                module,
                "open_url",
                side_effect=AssertionError("Unexpected network probe"),
            )
            self.probes.append(patch.start())
            self.addCleanup(patch.stop)

    def report(self, models: list[str]) -> None:
        """Supply equivalent Ollama and OpenAI-compatible wire catalogs."""
        payload = {
            "models": [{"name": model} for model in models],
            "data": [{"id": model} for model in models],
        }
        for probe in self.probes:
            probe.side_effect = None
            probe.return_value.__enter__.return_value = io.StringIO(json.dumps(payload))

    def unreachable(self) -> None:
        """Make either catalog request fail as an unreachable server would."""
        for probe in self.probes:
            probe.side_effect = OSError("connection refused")

    def execute(
        self,
        command: str,
        backend: str = "ollama",
        model: str = "llama3.2",
        address: str = "http://localhost:11434",
        accessible: bool = True,
    ) -> tuple[int, str, str]:
        """Run an inspection with controlled settings and capture both streams."""
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.multiple(backends, BACKEND=backend, MODEL=model),
            mock.patch.dict(
                os.environ,
                {"OLLAMA_HOST": address, "OPENAI_COMPATIBLE_BASE_URL": address},
            ),
            mock.patch.object(commands.os, "access", return_value=accessible),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = commands.inspect_command([command])
        return code, out.getvalue(), err.getvalue()

    def assert_catalog(self, output: str, reachable: bool, found: bool) -> None:
        """Check the public reachability and model-membership status line."""
        self.assertIn(f"Catalog reachable  {reachable}   Model listed  {found}", output)

    def test_unreachable_local_ollama(self) -> None:
        """Local failures recommend serving Ollama and never print model IDs."""
        for address in (
            "http://localhost:11434",
            "http://127.0.0.1:11434",
            "http://[::1]:11434",
        ):
            for command in ("doctor", "models"):
                with self.subTest(address=address, command=command):
                    self.unreachable()
                    code, out, err = self.execute(command, address=address)
                    self.assertEqual(code, 1)
                    diagnostic = out if command == "doctor" else err
                    self.assertIn(address, diagnostic)
                    self.assertIn("connection refused", diagnostic)
                    self.assertIn(
                        "Next step: start Ollama with ollama serve.", diagnostic
                    )
                    self.assertEqual(diagnostic.count("Next step:"), 1)
                    self.assertNotIn("ollama pull", diagnostic)
                    if command == "doctor":
                        self.assert_catalog(out, False, False)
                        self.assertEqual(err, "")
                    else:
                        self.assertEqual(out, "")

    def test_unreachable_remote_ollama(self) -> None:
        """Remote failures identify the remote machine without local serve advice."""
        for address in (
            "http://gpu.example:11434",
            "http://192.168.1.20:11434",
            "http://localhost.example:11434",
            "http://[2001:db8::1]:11434",
        ):
            for command in ("doctor", "models"):
                with self.subTest(address=address, command=command):
                    self.unreachable()
                    code, out, err = self.execute(command, address=address)
                    self.assertEqual(code, 1)
                    diagnostic = out if command == "doctor" else err
                    self.assertIn(f"check the server on {address}", diagnostic)
                    self.assertIn("network connection", diagnostic)
                    self.assertEqual(diagnostic.count("Next step:"), 1)
                    self.assertNotIn("ollama serve", out + err)
                    if command == "doctor":
                        self.assert_catalog(out, False, False)
                    else:
                        self.assertEqual(out, "")

    def test_empty_ollama_catalog(self) -> None:
        """Empty reachable catalogs fail with pull advice rather than defaults."""
        for command in ("doctor", "models"):
            with self.subTest(command=command):
                self.report([])
                code, out, err = self.execute(command)
                self.assertEqual(code, 1)
                diagnostic = out if command == "doctor" else err
                self.assertIn("Ollama reported no models.", diagnostic)
                self.assertIn("ollama pull llama3.2", diagnostic)
                self.assertEqual(diagnostic.count("Next step:"), 1)
                self.assertNotIn("Installed models:", diagnostic)
                if command == "doctor":
                    self.assert_catalog(out, True, False)
                    self.assertEqual(err, "")
                else:
                    self.assertEqual(out, "")

    def test_missing_ollama_model(self) -> None:
        """A missing selection fails doctor but models lists installed IDs only."""
        self.report(["qwen:latest", "gemma:latest"])
        code, out, err = self.execute("doctor")
        self.assertEqual((code, err), (1, ""))
        self.assert_catalog(out, True, False)
        self.assertIn("Selected model llama3.2 was not reported", out)
        self.assertIn("Installed models: gemma:latest, qwen:latest", out)
        self.assertIn("ollama pull llama3.2", out)
        self.assertEqual(out.count("Next step:"), 1)
        self.report(["qwen:latest", "gemma:latest"])
        self.assertEqual(self.execute("models"), (0, "gemma:latest\nqwen:latest\n", ""))

    def test_healthy_ollama(self) -> None:
        """A reported selection passes without recovery guidance."""
        self.report(["llama3.2", "qwen:latest"])
        code, out, err = self.execute("doctor")
        self.assertEqual((code, err), (0, ""))
        self.assert_catalog(out, True, True)
        self.assertNotIn("Next step:", out)
        self.report(["llama3.2", "qwen:latest"])
        self.assertEqual(self.execute("models"), (0, "llama3.2\nqwen:latest\n", ""))

    def test_latest_tag_matching(self) -> None:
        """An untagged selection matches latest without rewriting model output."""
        for backend in ("ollama", "openai-compatible"):
            for selected, reported, expected in (
                ("llama3.2", "llama3.2:latest", 0),
                ("llama3.2:latest", "llama3.2:latest", 0),
                ("llama3.2", "llama3.2:small", 1),
                ("llama3.2:small", "llama3.2:latest", 1),
            ):
                with self.subTest(
                    backend=backend, selected=selected, reported=reported
                ):
                    self.report([reported])
                    code, out, err = self.execute("doctor", backend, selected)
                    self.assertEqual((code, err), (expected, ""))
                    self.assert_catalog(out, True, expected == 0)
                    if backend == "ollama":
                        self.report([reported])
                        self.assertEqual(
                            self.execute("models", backend, selected),
                            (0, reported + "\n", ""),
                        )

    def test_unreachable_openai_compatible(self) -> None:
        """Compatible servers preserve errors and identify the failing address."""
        for address in ("http://localhost:8000/v1", "https://gpu.example/v1"):
            with self.subTest(address=address):
                self.unreachable()
                code, out, err = self.execute(
                    "doctor", "openai-compatible", address=address
                )
                self.assertEqual((code, err), (1, ""))
                self.assert_catalog(out, False, False)
                self.assertIn("connection refused", out)
                self.assertIn(f"check the server on {address}", out)
                self.assertNotIn("ollama serve", out)
                self.assertEqual(out.count("Next step:"), 1)

    def test_empty_openai_compatible_catalog(self) -> None:
        """Compatible servers with empty catalogs are reachable but not ready."""
        self.report([])
        code, out, err = self.execute("doctor", "openai-compatible")
        self.assertEqual((code, err), (1, ""))
        self.assert_catalog(out, True, False)
        self.assertIn("reported no models", out)
        self.assertIn("Next step: load a model on the server", out)

    def test_missing_openai_compatible_model(self) -> None:
        """Compatible server diagnostics show real alternatives to a missing ID."""
        self.report(["qwen"])
        code, out, err = self.execute("doctor", "openai-compatible")
        self.assertEqual((code, err), (1, ""))
        self.assert_catalog(out, True, False)
        self.assertIn("Selected model llama3.2 was not reported", out)
        self.assertIn("Installed models: qwen", out)
        self.assertIn("Next step: set MODEL", out)
        self.assertNotIn("ollama pull", out)

    def test_healthy_openai_compatible(self) -> None:
        """A compatible server reporting the selected ID passes doctor."""
        self.report(["llama3.2"])
        code, out, err = self.execute("doctor", "openai-compatible")
        self.assertEqual((code, err), (0, ""))
        self.assert_catalog(out, True, True)
        self.assertNotIn("Next step:", out)

    def test_openai_compatible_without_selection(self) -> None:
        """Keep accepting any nonempty compatible catalog for auto selection."""
        for models, expected in (([], 1), (["one"], 0), (["one", "two"], 0)):
            with self.subTest(models=models):
                self.report(models)
                code, out, err = self.execute("doctor", "openai-compatible", model="")
                self.assertEqual((code, err), (expected, ""))
                self.assert_catalog(out, True, bool(models))
        self.unreachable()
        code, out, err = self.execute("doctor", "openai-compatible", model="")
        self.assertEqual((code, err), (1, ""))
        self.assert_catalog(out, False, False)

    def test_inaccessible_workspace(self) -> None:
        """Healthy servers do not hide an inaccessible workspace."""
        for backend in ("ollama", "openai-compatible"):
            with self.subTest(backend=backend):
                self.report(["llama3.2"])
                code, out, err = self.execute("doctor", backend, accessible=False)
                self.assertEqual((code, err), (1, ""))
                self.assert_catalog(out, True, True)
                self.assertIn("unavailable", out)
                self.assertIn("Next step: set WRENCODE_WORKSPACE", out)

    def test_discovery_and_picker_defaults(self) -> None:
        """Discovery stays factual while picker APIs retain suggested models."""
        default = backends.BACKEND_SPECS["ollama"]["model"]
        for reachable in (True, False):
            with self.subTest(reachable=reachable):
                if reachable:
                    self.report([])
                else:
                    self.unreachable()
                with redirect_stdout(io.StringIO()) as out:
                    discovery = configure.discover_ollama_models()
                self.assertEqual(discovery.models, [])
                self.assertEqual(discovery.reachable, reachable)
                self.assertEqual(bool(discovery.error), not reachable)
                self.assertEqual(out.getvalue(), "")
                if reachable:
                    self.report([])
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(configure.fetch_ollama_models(), [default])
                if reachable:
                    self.report([])
                with (
                    mock.patch.multiple(backends, BACKEND="ollama", MODEL="custom"),
                    redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(
                        configure.list_models_for_backend("ollama"),
                        ["custom", default, configure.CUSTOM_MODEL_OPTION],
                    )

    def test_openai_compatible_discovery(self) -> None:
        """The compatible adapter preserves errors and the list-returning API."""
        self.report([])
        discovery = configure.discover_openai_compatible_models()
        self.assertEqual(discovery, configure.ModelDiscovery([], True))
        self.unreachable()
        discovery = configure.discover_openai_compatible_models()
        self.assertEqual(discovery.models, [])
        self.assertFalse(discovery.reachable)
        self.assertIn("connection refused", discovery.error)
        self.report(["z", "a"])
        self.assertEqual(configure.fetch_openai_compatible_models(), ["a", "z"])

    def test_ollama_connection_override(self) -> None:
        """A selected remote connection controls both probing and recovery advice."""
        self.unreachable()
        address = "https://selected.example"
        with mock.patch.object(backends, "OLLAMA_OVERRIDE", address):
            code, out, err = self.execute("doctor")
        self.assertEqual((code, err), (1, ""))
        self.probes[0].assert_called_once_with(f"{address}/api/tags", timeout=5)
        self.assertIn(f"check the server on {address}", out)
        self.assertNotIn("ollama serve", out)
