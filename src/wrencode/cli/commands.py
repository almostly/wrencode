"""Noninteractive inspection commands and headless flags."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import backends, configure, permissions
from ..auth import chatgpt, manager
from ..completion import CompletionGate
from ..profiles import load_profile
from ..runtime.events import RunEvent


def run_options(args: list[str] | dict[str, list[str | None]]) -> dict[str, Any]:
    """Collect repeatable evidence requirements and the estimated cost threshold."""
    from ..app import _arg_value

    result: dict[str, Any] = {}
    required = []
    entries = (
        [(flag, value) for flag, values in args.items() for value in values]
        if isinstance(args, dict)
        else [
            (arg.partition("=")[0], _arg_value(args[i:], arg.partition("=")[0]))
            for i, arg in enumerate(args)
            if arg.startswith("-")
        ]
    )
    for flag, value in entries:
        if flag not in {"--require-tool", "--max-cost", "--verify", "--profile"}:
            continue
        if not value or not value.strip():
            raise ValueError(f"{flag} requires a value")
        if flag == "--require-tool":
            required.append(value)
        elif flag == "--max-cost":
            if "max_cost" in result:
                raise ValueError("Specify --max-cost once")
            try:
                amount = float(value)
            except ValueError:
                raise ValueError(
                    "--max-cost must be a positive finite USD amount"
                ) from None
            if not math.isfinite(amount) or amount <= 0:
                raise ValueError("--max-cost must be a positive finite USD amount")
            result["max_cost"] = amount
    if required:
        try:
            result["required_tools"] = CompletionGate(
                required_tools=tuple(required)
            ).required_tools
        except ValueError:
            raise ValueError("Invalid --require-tool value") from None
    return result


def _catalog_next_steps(backend: str, discovery: configure.ModelDiscovery) -> list[str]:
    """Explain a failed catalog check and give one server-appropriate next step."""
    address = configure.catalog_endpoint(
        backends.ollama_host()
        if backend == "ollama"
        else backends._openai_compatible_base()
    )
    label = "Ollama" if backend == "ollama" else "OpenAI-compatible server"
    if not discovery.reachable:
        response_step = configure.catalog_response_next_step(discovery.error)
        detail = (
            f": {configure.catalog_error(discovery.error)}" if discovery.error else ""
        )
        if response_step:
            return [
                f"Could not list models from {label} at {address}{detail}",
                response_step,
            ]
        lines = [f"Could not reach {label} at {address}{detail}"]
        endpoint = urllib.parse.urlsplit(address)
        if not endpoint.hostname:
            setting = (
                "OLLAMA_HOST" if backend == "ollama" else "OPENAI_COMPATIBLE_BASE_URL"
            )
            lines.append(
                f"Next step: correct the server address in {setting} or the connection."
            )
        elif backend == "ollama" and endpoint.hostname in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            if endpoint.port == 11434:
                lines.append("Next step: start Ollama with ollama serve.")
            else:
                lines.append(
                    f"Next step: check the tunnel or port at {address}; "
                    "if using a local server, start Ollama with ollama serve."
                )
        else:
            lines.append(
                f"Next step: check the server on {address} and the network connection."
            )
        return lines
    lines = (
        [f"{label} reported no models."]
        if not discovery.models
        else (
            [f"No model selected for {label}."]
            if not backends.MODEL
            else [f"Selected model {backends.MODEL} was not reported by {label}."]
        )
    )
    if discovery.models:
        lines.append(f"Installed models: {', '.join(discovery.models)}")
    if backend == "ollama":
        model = backends.MODEL or backends.BACKEND_SPECS["ollama"]["model"]
        lines.append(f"Next step: run ollama pull {model} on the server at {address}.")
    elif not discovery.models:
        lines.append(f"Next step: load a model on the server at {address}.")
    else:
        lines.append("Next step: set MODEL to one of the model IDs reported above.")
    return lines


def _backend_next_step() -> str:
    """Give one setup instruction usable in a terminal or an automated run."""
    return (
        "Next step: run `wrencode` in a terminal to choose a backend, "
        "or set BACKEND and its matching API key."
    )


def _local_doctor(workspace: Path, *, backend_missing: bool = False) -> bool:
    """Report workspace, permission and Git checks without contacting a provider."""
    accessible = workspace.is_dir() and os.access(workspace, os.R_OK | os.X_OK)
    print(f"Workspace  {workspace}  {'accessible' if accessible else 'unavailable'}")
    if not accessible and not backend_missing:
        print("Next step: set WRENCODE_WORKSPACE to an accessible directory.")
    rules = permissions.Permissions(backends.CONFIG_DIR / "permissions.json", workspace)
    active = rules.rules()
    if backend_missing and not rules.project_trusted():
        active = [
            rule
            for rule in active
            if rule.source != "project" or rule.effect != "allow"
        ]
    print(f"Active permission rules  {len(active)}")
    if rules.project_allow_rules() and not rules.project_trusted():
        print("Untrusted project allow rules are ignored")
    try:
        git = (
            subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                check=False,
                cwd=workspace,
                capture_output=True,
                timeout=3,
            ).stdout.strip()
            == b"true"
        )
    except (OSError, subprocess.TimeoutExpired):
        git = False
    print(f"Git work tree  {git}")
    return accessible


def inspect_command(args: list[str]) -> int:
    """Inspect effective settings without launching model inference, MCP or a chooser."""
    from .. import app

    command = args[0]
    if command == "config" and args[1:2] != ["show"]:
        print("Usage: wrencode config show", file=sys.stderr)
        return 2
    configured = bool(
        backends.BACKEND
        or manager.PENDING
        or os.environ.get("BACKEND")
        or backends.load_config().get("backend") in backends.BACKEND_SPECS
    )
    if configured:
        configure.resolve_configuration(interactive=False)
    else:
        backends.PROFILE = load_profile(os.environ.get("WRENCODE_PROFILE", ""))
    workspace = app.workspace_root()
    backend = backends.BACKEND if configured else ""
    if not configured and command in {"doctor", "models"}:
        if command == "models":
            print("No backend configured.", file=sys.stderr)
            print(_backend_next_step(), file=sys.stderr)
            return 1
        print(f"Wrencode  {app.WRENCODE_VERSION}   Python  {sys.version.split()[0]}")
        _local_doctor(workspace, backend_missing=True)
        for executable in ("ollama", "claude"):
            print(f"{executable} on PATH  {shutil.which(executable) or 'not found'}")
        print("No backend configured.")
        print(_backend_next_step())
        return 1
    settings = {
        "backend": backend or None,
        "connection": (manager.ACTIVE or None) if configured else None,
        "ollama_host": backends.ollama_host()
        if backend == "ollama" and backends.OLLAMA_OVERRIDE
        else None,
        "model": backends.MODEL if configured else None,
        "context_tokens": backends.CONTEXT_TOKENS if configured else None,
        "native_tools": backend in backends.NATIVE_TOOL_BACKENDS
        if configured
        else None,
        "workspace": str(workspace),
        "tools": [name for name, _, _ in app.tool_specs()],
        "profile": os.environ.get("WRENCODE_PROFILE"),
        "capabilities": asdict(backends.PROFILE),
    }
    if command == "config":
        print(json.dumps(settings, indent=2))
        return 0
    if command == "tools":
        if not configured:
            print("Backend  not configured")
        for name, description, _ in app.tool_specs():
            print(f"{name:18} {description.splitlines()[0]}")
        return 0
    if command == "models":
        if backend in {"ollama", "openai-compatible"}:
            discovery = (
                configure.discover_ollama_models()
                if backend == "ollama"
                else configure.discover_openai_compatible_models()
            )
            if not discovery.models:
                for line in _catalog_next_steps(backend, discovery):
                    print(line, file=sys.stderr)
                return 1
            for model in discovery.models:
                print(model)
            return 0
        for model in configure.list_models_for_backend(backend):
            if model != configure.CUSTOM_MODEL_OPTION:
                print(model)
        return 0
    print(f"Backend  {backend}   Model  {backends.MODEL or '(auto)'}")
    print(
        f"Context  {backends.CONTEXT_TOKENS}   Native tool protocol  {settings['native_tools']}"
    )
    accessible = _local_doctor(workspace)
    if backend == "chatgpt":
        models = configure.list_models_for_backend(backend)
        print(
            f"Using ChatGPT plan ({chatgpt.ACCOUNT}) · {len(models)} visible models · {chatgpt.USAGE}"
        )
        return int(
            not accessible or bool(backends.MODEL and backends.MODEL not in models)
        )
    if backend in {"ollama", "openai-compatible"}:
        discovery = (
            configure.discover_ollama_models()
            if backend == "ollama"
            else configure.discover_openai_compatible_models()
        )
        models = discovery.models
        found = (
            discovery.reachable
            and bool(models)
            and (
                (backend == "openai-compatible" and len(models) == 1)
                if not backends.MODEL
                else (backends.MODEL in models or backends.MODEL + ":latest" in models)
            )
        )
        print(f"Catalog reachable  {discovery.reachable}   Model listed  {found}")
        if not found:
            for line in _catalog_next_steps(backend, discovery):
                print(line)
        return int(not (accessible and found))
    if backends.BACKEND_SPECS[backend]["kind"] in (*backends.KEYED_KINDS, "aws"):
        state, _ = configure.verify_api_key()
        print(f"Credential probe  {state}")
        if state != "ok":
            return 1
        # An accepted key can still belong to an account with nothing to spend.
        credit, detail = configure.check_credit()
        if credit == "unchecked":
            print(f"Credit  not checked ({detail})")
        else:
            print(f"Credit  {'none left: ' if credit == 'none' else ''}{detail}")
        free = backends.MODEL.endswith(":free")  # OpenRouter's no-cost models
        return int(not accessible or (credit == "none" and not free))
    print("Provider connectivity untested")
    return int(not accessible)


def print_summary(
    summary: dict[str, Any],
    turns: int,
    limit: int,
    reason: str,
    verified: bool | None,
    cost: float | None,
) -> None:
    """Keep the text answer pipeable by rendering execution details on stderr."""
    rounds = f"{turns}/{limit}" if limit else str(turns)
    check = (
        ""
        if verified is None
        else (" · verification passed" if verified else " · verification failed")
    )
    price = "unknown" if cost is None else f"${cost:.6f}"
    billing = "ChatGPT plan" if backends.BACKEND == "chatgpt" else f"cost {price}"
    print(
        f"{reason} · {backends.MODEL} · turns {rounds} · tools {summary['tool_calls']} · files written {summary['files_written']}{check} · {billing} · {summary['duration_seconds']:.2f}s",
        file=sys.stderr,
    )


def event_writer() -> Callable[[RunEvent], None]:
    """Capture stdout before headless redirection and serialize concurrent events."""
    stream = sys.stdout
    lock = threading.Lock()

    def publish(event: RunEvent) -> None:
        """Flush one complete JSON object for streaming consumers."""
        with lock:
            print(
                json.dumps({k: v for k, v in asdict(event).items() if v is not None}),
                file=stream,
                flush=True,
            )

    return publish
