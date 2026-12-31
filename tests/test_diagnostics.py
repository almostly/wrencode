"""Check honest model discovery and CLI diagnostics without network access."""

from __future__ import annotations

import io
import json
import os
import pathlib
import tempfile
import unittest
import urllib.error
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from typing import Any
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
        self.report_payload(
            {
                "models": [{"name": model} for model in models],
                "data": [{"id": model} for model in models],
            }
        )

    def report_payload(self, payload: Any) -> None:
        """Supply a fresh JSON response for either mocked catalog transport."""
        for probe in self.probes:
            probe.side_effect = None
            probe.return_value.__enter__.return_value = io.StringIO(json.dumps(payload))

    def malformed_payloads(self, backend: str) -> list[Any]:
        """Cover invalid roots, collections, entries and unsafe model identifiers."""
        collection, field = (
            ("models", "name") if backend == "ollama" else ("data", "id")
        )
        payloads: list[Any] = [None, [], "dummy-server-text", 7, True, {}]
        payloads.extend(
            {collection: value} for value in (None, {}, "dummy-server-text", 7, True)
        )
        payloads.extend(
            {collection: [{field: "valid-model"}, entry]}
            for entry in (None, [], "dummy-server-text", 7, True, {})
        )
        payloads.extend(
            {collection: [{field: "valid-model"}, {field: model}]}
            for model in (
                None,
                7,
                True,
                [],
                {},
                "",
                "dummy\nsecond-model",
                "dummy\rsecond-model",
                "dummy\tmodel",
                "dummy\x00model",
                "dummy\x1b[31mmodel",
                "dummy\x7fmodel",
                "dummy\x85model",
                "dummy\u2028model",
            )
        )
        return payloads

    def execute_load_model(
        self,
        backend: str,
        model: str = "llama3.2",
        address: str = "https://example.invalid/gateway/dummy-path-token/v1",
    ) -> tuple[int, str, str, str]:
        """Capture startup diagnostics and model selection without real network I/O."""
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.multiple(
                backends,
                BACKEND=backend,
                MODEL=model,
                API_BASE=f"{address}/v1/chat/completions",
            ),
            mock.patch.dict(
                os.environ,
                {"OLLAMA_HOST": address, "OPENAI_COMPATIBLE_BASE_URL": address},
            ),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = 0
            try:
                self.assertIsNone(backends.load_model())
            except SystemExit as exc:
                code = int(exc.code)
            selected = backends.MODEL
        return code, out.getvalue(), err.getvalue(), selected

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

    def test_unreachable_loopback_tunnel(self) -> None:
        """Nondefault loopback ports recommend checking the tunnel before serving."""
        for address in (
            "http://localhost:21434",
            "http://127.0.0.1:21434",
            "http://[::1]:21434",
        ):
            for command in ("doctor", "models"):
                with self.subTest(address=address, command=command):
                    self.unreachable()
                    code, out, err = self.execute(command, address=address)
                    self.assertEqual(code, 1)
                    diagnostic = out if command == "doctor" else err
                    steps = [
                        line
                        for line in diagnostic.splitlines()
                        if line.startswith("Next step:")
                    ]
                    self.assertEqual(len(steps), 1)
                    self.assertIn("check the tunnel or port", steps[0])
                    self.assertIn(address, steps[0])
                    self.assertIn("ollama serve", steps[0])
                    self.assertLess(
                        steps[0].index("tunnel"), steps[0].index("ollama serve")
                    )
                    self.assertEqual(err if command == "doctor" else out, "")

    def test_failure_credentials_are_not_printed(self) -> None:
        """Neither stream echoes raw, decoded or encoded endpoint credentials."""
        for address in (
            "https://example.invalid/gateway/dummy-path-token/v1",
            "https://example.invalid/gateway/dummy%2Dpath%2Dtoken/v1",
            "https://example.invalid/v1?token=dummy-value",
            (
                "https://dummy-user:dummy-password@example.invalid/v1"
                "?token=dummy-value#dummy-fragment"
            ),
            (
                "https://dummy%2Duser:dummy%2Dpassword@example.invalid/v1"
                "?token=dummy%2Dvalue#dummy%2Dfragment"
            ),
        ):
            for echoed in (
                address,
                urllib.parse.unquote(address),
                urllib.parse.quote(address, safe=""),
                urllib.parse.quote(urllib.parse.quote(address, safe=""), safe=""),
                "dummy-user:dummy-password@example.invalid; token=dummy-value",
            ):
                for backend in ("ollama", "openai-compatible"):
                    for command in ("doctor", "models"):
                        with self.subTest(
                            address=address,
                            echoed=echoed,
                            backend=backend,
                            command=command,
                        ):
                            for probe in self.probes:
                                probe.side_effect = OSError(
                                    f"connection refused: {echoed}"
                                )
                            code, out, err = self.execute(
                                command, backend, address=address
                            )
                            self.assertEqual(code, 1)
                            diagnostic = out if command == "doctor" else err
                            self.assertIn("https://example.invalid", diagnostic)
                            self.assertNotIn("/v1", diagnostic)
                            self.assertNotIn("/gateway", diagnostic)
                            self.assertIn("connection refused", diagnostic)
                            self.assertNotIn("dummy", out + err)
                            self.assertNotIn("token=", out + err)
                            self.assertNotIn("?", diagnostic)
                            self.assertNotIn("#", diagnostic)
                            self.assertEqual(err if command == "doctor" else out, "")

    def test_ollama_picker_warning_hides_credentials(self) -> None:
        """Picker warnings share the safe endpoint and error formatting."""
        for address in (
            "https://example.invalid/gateway/dummy-path-token/v1",
            "https://example.invalid/gateway/dummy%2Dpath%2Dtoken/v1",
            (
                "https://dummy%2Duser:dummy%2Dpassword@example.invalid"
                "?token=dummy%2Dvalue#dummy-fragment"
            ),
        ):
            for echoed in (address, urllib.parse.unquote(address), "dummy-password"):
                with self.subTest(address=address, echoed=echoed):
                    self.probes[0].side_effect = OSError(
                        f"connection refused: {echoed}"
                    )
                    with (
                        mock.patch.object(backends, "OLLAMA_OVERRIDE", address),
                        redirect_stdout(io.StringIO()) as out,
                        redirect_stderr(io.StringIO()) as err,
                    ):
                        self.assertEqual(
                            configure.fetch_ollama_models(),
                            [backends.BACKEND_SPECS["ollama"]["model"]],
                        )
                    self.assertIn("https://example.invalid", out.getvalue())
                    self.assertIn("connection refused", out.getvalue())
                    self.assertNotIn("/gateway", out.getvalue())
                    self.assertNotIn("dummy", out.getvalue() + err.getvalue())
                    self.assertEqual(err.getvalue(), "")

    def test_malformed_catalog_addresses(self) -> None:
        """Malformed URLs fail safely without echoing credentials or crashing."""
        for address in (
            "https://dummy-user:dummy-password@[broken?token=dummy-value#dummy",
            "http://localhost:dummy-password?token=dummy-value",
            "http://localhost:99999?token=dummy-value",
            "not-a-url?token=dummy-value",
            "https://dummy-user%3Adummy-password%40example.invalid?token=dummy-value",
        ):
            for backend in ("ollama", "openai-compatible"):
                for command in ("doctor", "models"):
                    with self.subTest(
                        address=address, backend=backend, command=command
                    ):
                        self.unreachable()
                        code, out, err = self.execute(command, backend, address=address)
                        self.assertEqual(code, 1)
                        self.assertIn("(invalid endpoint)", out + err)
                        self.assertIn(
                            "Next step: correct the server address", out + err
                        )
                        self.assertNotIn("dummy", out + err)
            self.unreachable()
            with (
                mock.patch.object(backends, "OLLAMA_OVERRIDE", address),
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                configure.fetch_ollama_models()
            self.assertIn("(invalid endpoint)", out.getvalue())
            self.assertNotIn("dummy", out.getvalue() + err.getvalue())

    def test_catalog_error_summaries(self) -> None:
        """Known reasons remain useful and unknown exception details stay private."""
        for error, summary in (
            ("connection refused: dummy-password", "connection refused"),
            ("timed out: dummy-password", "connection timed out"),
            (
                "HTTP 403: dummy-password connection refused",
                "server refused the request: rejected the key (HTTP 403)",
            ),
            ("HTTP 503: dummy-password", "server returned HTTP 503"),
            (
                "nodename nor servname provided: dummy-password",
                "hostname could not be resolved",
            ),
            ("unexpected dummy-password", "catalog request failed"),
        ):
            with self.subTest(error=error):
                self.assertEqual(configure.catalog_error(error), summary)

    def test_endpoint_display_is_origin_only(self) -> None:
        """Rebuild safe origins with validated numeric ports and IPv6 brackets."""
        for address, expected in (
            (
                (
                    "https://dummy-user:dummy-password@example.invalid:8443/"
                    "gateway/dummy-path-token/v1?token=dummy#dummy"
                ),
                "https://example.invalid:8443",
            ),
            (
                "http://[2001:db8::1]:11434/dummy%2Dpath",
                "http://[2001:db8::1]:11434",
            ),
            ("https://example.invalid:99999/dummy", "(invalid endpoint)"),
            ("https://example.invalid:dummy/dummy", "(invalid endpoint)"),
        ):
            with self.subTest(address=address):
                self.assertEqual(configure.catalog_endpoint(address), expected)

    def test_malformed_catalogs_fail_without_partial_models(self) -> None:
        """Reject malformed catalogs atomically in inspection, pickers and startup."""
        for backend in ("ollama", "openai-compatible"):
            for payload in self.malformed_payloads(backend):
                with self.subTest(backend=backend, payload=payload):
                    for command in ("models", "doctor"):
                        self.report_payload(payload)
                        code, out, err = self.execute(command, backend)
                        self.assertEqual(code, 1)
                        diagnostic = err if command == "models" else out
                        self.assertEqual(out if command == "models" else err, "")
                        self.assertIn("malformed model catalog", diagnostic)
                        self.assertNotIn("reported no models", diagnostic)
                        self.assertNotIn("valid-model", diagnostic)
                        self.assertNotIn("dummy", diagnostic)
                        self.assertNotIn("network", diagnostic)
                        self.assertEqual(diagnostic.count("Next step:"), 1)
                    self.report_payload(payload)
                    with redirect_stdout(io.StringIO()) as warning:
                        models = (
                            configure.fetch_ollama_models()
                            if backend == "ollama"
                            else configure.fetch_openai_compatible_models()
                        )
                    expected = (
                        [backends.BACKEND_SPECS["ollama"]["model"]]
                        if backend == "ollama"
                        else []
                    )
                    self.assertEqual(models, expected)
                    self.assertNotIn("dummy", warning.getvalue())
                    if backend == "ollama":
                        self.assertEqual(warning.getvalue().count("Next step:"), 1)
                    self.report_payload(payload)
                    code, out, err, selected = self.execute_load_model(backend)
                    self.assertEqual((code, selected), (0, "llama3.2"))
                    self.assertIn("malformed model catalog", out + err)
                    self.assertNotIn("dummy", out + err)
                    self.assertNotIn("valid-model", out + err)
                    self.assertEqual((out + err).count("Next step:"), 1)
                    if backend == "openai-compatible":
                        self.report_payload(payload)
                        code, out, err, selected = self.execute_load_model(
                            backend, model=""
                        )
                        self.assertEqual((code, selected), (1, ""))
                        self.assertNotIn("dummy", out + err)
                        self.assertEqual((out + err).count("Next step:"), 1)

    def test_invalid_json_is_a_safe_catalog_failure(self) -> None:
        """Invalid JSON and undecodable responses never expose server text."""
        for backend in ("ollama", "openai-compatible"):
            for raw in (b"dummy-server-text", b'{"data": dummy}', b"\xffdummy"):
                for command in ("models", "doctor", "load"):
                    with self.subTest(backend=backend, raw=raw, command=command):
                        for probe in self.probes:
                            probe.side_effect = None
                            probe.return_value.__enter__.return_value = io.BytesIO(raw)
                        if command == "load":
                            code, out, err, _ = self.execute_load_model(backend)
                            self.assertEqual(code, 0)
                        else:
                            code, out, err = self.execute(command, backend)
                            self.assertEqual(code, 1)
                            self.assertEqual(out if command == "models" else err, "")
                        self.assertIn("malformed model catalog", out + err)
                        self.assertNotIn("dummy", out + err)
                        self.assertEqual((out + err).count("Next step:"), 1)

    def test_http_failures_do_not_blame_the_network(self) -> None:
        """HTTP responses get safe authentication or server advice on both streams."""
        address = "https://example.invalid/gateway/dummy-path-token/v1"
        for backend in ("ollama", "openai-compatible"):
            for status in (302, 401, 403, 404, 429, 500, 503):
                for command in ("models", "doctor", "load", "picker"):
                    with self.subTest(backend=backend, status=status, command=command):
                        for probe in self.probes:
                            error = urllib.error.HTTPError(
                                address,
                                status,
                                "dummy-server-text connection refused",
                                Message(),
                                io.BytesIO(b"dummy-server-body"),
                            )
                            self.addCleanup(error.close)
                            probe.side_effect = error
                        if command == "picker":
                            if backend != "ollama":
                                continue
                            with (
                                mock.patch.object(backends, "OLLAMA_OVERRIDE", address),
                                redirect_stdout(io.StringIO()) as output,
                                redirect_stderr(io.StringIO()) as errors,
                            ):
                                configure.fetch_ollama_models()
                            out, err = output.getvalue(), errors.getvalue()
                        elif command == "load":
                            code, out, err, _ = self.execute_load_model(
                                backend, address=address
                            )
                            self.assertEqual(code, 0)
                        else:
                            code, out, err = self.execute(
                                command, backend, address=address
                            )
                            self.assertEqual(code, 1)
                            self.assertEqual(out if command == "models" else err, "")
                        diagnostic = out + err
                        self.assertIn(f"HTTP {status}", diagnostic)
                        self.assertNotIn("dummy", diagnostic)
                        self.assertNotIn("/gateway", diagnostic)
                        self.assertNotIn("network", diagnostic)
                        self.assertNotIn("Could not reach", diagnostic)
                        self.assertNotIn("ollama serve", diagnostic)
                        self.assertEqual(diagnostic.count("Next step:"), 1)
                        if status in {401, 403}:
                            self.assertIn("server refused the request", diagnostic)
                            self.assertIn("check the configured API key", diagnostic)
                        else:
                            self.assertIn("check the server configuration", diagnostic)

    def test_startup_hides_addresses_and_errors(self) -> None:
        """Startup diagnostics sanitize raw, encoded and decoded credentials."""
        for backend in ("ollama", "openai-compatible"):
            for address in (
                "https://example.invalid/gateway/dummy-path-token/v1",
                (
                    "https://dummy-user:dummy-password@example.invalid:8443/"
                    "gateway/dummy%2Dpath%2Dtoken/v1?token=dummy#dummy"
                ),
            ):
                for error in (
                    f"connection refused: {address}",
                    urllib.parse.unquote(address),
                    urllib.parse.quote(address, safe=""),
                ):
                    with self.subTest(backend=backend, address=address, error=error):
                        for probe in self.probes:
                            probe.side_effect = OSError(error)
                        code, out, err, selected = self.execute_load_model(
                            backend, address=address
                        )
                        self.assertEqual((code, selected), (0, "llama3.2"))
                        self.assertIn(configure.catalog_endpoint(address), out + err)
                        self.assertNotIn("dummy", out + err)
                        self.assertNotIn("/gateway", out + err)
                        self.assertEqual((out + err).count("Next step:"), 1)

    def test_valid_startup_and_picker_behavior(self) -> None:
        """Valid catalogs preserve auto-selection, tag matching and request paths."""
        address = "https://example.invalid/gateway/dummy-path-token/v1"
        for backend, models, model, expected in (
            ("ollama", ["llama3.2:latest"], "llama3.2", "llama3.2"),
            ("ollama", ["llama3.2:small"], "llama3.2", "llama3.2"),
            ("openai-compatible", ["only-model"], "", "only-model"),
            ("openai-compatible", ["a", "b"], "b", "b"),
        ):
            with self.subTest(backend=backend, models=models, model=model):
                self.report(models)
                code, out, err, selected = self.execute_load_model(
                    backend, model, address
                )
                self.assertEqual((code, selected), (0, expected))
                self.assertNotIn("dummy", out + err)
                self.assertNotIn("Next step:", out + err)
                request = self.probes[1].call_args.args[0]
                self.assertEqual(
                    request if backend == "ollama" else request.full_url,
                    f"{address}/api/tags"
                    if backend == "ollama"
                    else f"{address}/models",
                )
                self.report(models)
                with (
                    mock.patch.multiple(backends, BACKEND=backend, MODEL=expected),
                    redirect_stdout(io.StringIO()),
                ):
                    choices = configure.list_models_for_backend(backend)
                self.assertIn(configure.CUSTOM_MODEL_OPTION, choices)
                for reported in models:
                    self.assertIn(reported, choices)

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
                self.assertIn(
                    f"check the server on {configure.catalog_endpoint(address)}", out
                )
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
        """Auto selection passes only for the single-model catalog startup accepts."""
        for models, expected in (
            ([], 1),
            (["one"], 0),
            (["one", "two"], 1),
            ([":latest", "two"], 1),
        ):
            with self.subTest(models=models):
                self.report(models)
                code, out, err = self.execute("doctor", "openai-compatible", model="")
                self.assertEqual((code, err), (expected, ""))
                self.assert_catalog(out, True, expected == 0)
                if len(models) > 1:
                    self.assertIn("No model selected", out)
                    self.assertIn(f"Installed models: {', '.join(sorted(models))}", out)
                    self.assertIn("Next step: set MODEL to one of", out)
                    self.assertNotIn("Selected model  was not reported", out)
                    self.assertEqual(out.count("Next step:"), 1)
                elif expected == 0:
                    self.assertNotIn("Next step:", out)
        self.unreachable()
        code, out, err = self.execute("doctor", "openai-compatible", model="")
        self.assertEqual((code, err), (1, ""))
        self.assert_catalog(out, False, False)

    def test_openai_compatible_models_are_reported_only(self) -> None:
        """Compatible model listings never substitute an unreported selected model."""
        self.report(["two", "one"])
        self.assertEqual(
            self.execute("models", "openai-compatible", model="missing"),
            (0, "one\ntwo\n", ""),
        )
        self.report([])
        code, out, err = self.execute("models", "openai-compatible")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("reported no models", err)
        self.assertEqual(err.count("Next step:"), 1)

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
