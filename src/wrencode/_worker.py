"""Private stdin/stdout protocol for one fresh Agent run."""

from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import threading
from dataclasses import asdict, replace
from typing import Any

from .runtime.events import RunEvent


def _redact(value: Any, secret: str) -> Any:
    """Remove the explicitly supplied credential from returned text recursively."""
    if isinstance(value, str):
        return value.replace(secret, "[redacted]") if secret else value
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {
            _redact(key, secret): _redact(item, secret) for key, item in value.items()
        }
    return value


def _register_custom_tools(config: dict[str, Any]) -> None:
    """Offer explicitly registered functions through the normal permission and trace path."""
    from . import app, ui
    from .custom_tools import CustomTool

    def runner(tool: CustomTool) -> Any:
        """Bind one registration without sharing loop variables between tools."""

        def execute(arguments: dict[str, Any]) -> str:
            """Require permission before importing or invoking application code."""
            approval = ui.confirm("custom", f"Run {tool.name}?", tool.name)
            if approval != "ok":
                return approval
            result = tool.invoke(arguments, app.workspace_root())
            if len(result) > app.MAX_OUT:
                return "error: custom tool output exceeds MAX_TOOL_OUTPUT_CHARS"
            return result

        return execute

    for data in config.get("custom_tools", []):
        tool = CustomTool(**data)
        if tool.name in app.TOOLS or tool.name == app.RESPOND_TOOL:
            raise ValueError("custom tool name conflicts with a built-in")
        name, description, schema = tool.specification()
        app.TOOLS[name] = (description, schema, runner(tool))


def _failure(config: dict[str, Any], error: str, error_type: str) -> dict[str, Any]:
    """Build the normal output shape for a run that could not start."""
    return {
        "error_type": error_type,
        "result": "",
        "is_error": True,
        "stop_reason": "error",
        "num_turns": 0,
        "backend": config["backend"],
        "model": config["model"],
        "error": error,
    }


def main() -> None:
    """Configure only this process, run the real loop, and emit its JSON result."""
    import sys

    from . import backends, permissions
    from .sampling import Sampling

    payload = json.load(sys.stdin)
    config = payload["config"]
    if payload.get("events"):
        from .tracing import TIMELINE

        # Reserve a private, non-inheritable copy of the pipe. Diagnostics
        # and child process stderr still go to the null device.
        channel = os.fdopen(os.dup(2), "w", encoding="utf-8")
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), 2)
        lock = threading.Lock()

        def publish(event: RunEvent) -> None:
            """Serialize only progress metadata, including from parallel tools."""
            safe = replace(
                event,
                name=_redact(event.name, config["api_key"]),
                agent=_redact(event.agent, config["api_key"]),
            )
            with lock:
                print(
                    "wrencode-event", json.dumps(asdict(safe)), file=channel, flush=True
                )

        TIMELINE.publish = publish
        publish(RunEvent("run.started", config["model"]))
    backend = config["backend"]
    os.environ.update(
        {
            "BACKEND": backend,
            "MODEL": config["model"],
            "WRENCODE_WORKSPACE": config["workspace"],
            "WRENCODE_NO_DOTENV": "1",
            "WRENCODE_STREAM": "0",
            "WRENCODE_WEB_SEARCH": "0",
        }
    )
    if key_env := backends.BACKEND_SPECS[backend].get("key_env"):
        os.environ[key_env] = config["api_key"]
    if backend == "anthropic":
        os.environ["ANTHROPIC_WORKSPACE_ID"] = config.get("anthropic_workspace_id", "")
    for rule in [*config["allow"], *config["deny"]]:
        permissions.parse(rule)
    (pathlib.Path(os.environ["WRENCODE_CONFIG_DIR"]) / "permissions.json").write_text(
        json.dumps({"allow": config["allow"], "deny": config["deny"]}), encoding="utf-8"
    )
    # Backends was imported to find the key name; these controls must therefore
    # be explicit too, independent of its import-time environment defaults.
    backends.STREAM = False
    backends.WEB_SEARCH = False
    if payload.get("max_model_calls") is not None:
        from .budgets import CallBudget

        backends.CALL_BUDGET = CallBudget(
            payload["max_model_calls"], payload["sampling"].get("max_tokens") or 8192
        )
        backends.HTTP_RETRIES = 0
    if memory := config.get("memory"):
        os.environ.update(
            {
                "WRENCODE_MEMORY_DB": memory["path"],
                "WRENCODE_MEMORY_NAMESPACE": memory["namespace"],
                "WRENCODE_AGENT_NAME": memory["agent_name"],
            }
        )
        if memory.get("key_file"):
            os.environ["WRENCODE_STORAGE_KEY_FILE"] = memory["key_file"]
    if config.get("peers_key_file"):
        os.environ["WRENCODE_STORAGE_KEY_FILE"] = config["peers_key_file"]
    from . import app
    from .tracing import TIMELINE

    TIMELINE.enabled = bool(payload.get("telemetry"))
    TIMELINE.content = TIMELINE.enabled and payload["trace"] == "content"
    if config.get("memory"):
        app._setup_memory()
    _register_custom_tools(config)
    if config.get("swarm_tools"):
        from .swarm import register_tools

        register_tools(config["swarm_tools"])

    instructions = config["instructions"] + (
        "\nUse native tool calls only. Paths must stay inside the workspace. "
        "Only the supplied tool schemas are available. If a respond tool is "
        "supplied, finish by calling it alone after reviewing tool results."
    )
    gate = None
    if config.get("completion_gate"):
        from .completion import CompletionGate, GateState

        gate = GateState(CompletionGate.from_dict(config["completion_gate"]))
        instructions += gate.gate.description()
    prompt = payload["prompt"]
    session = None
    if config.get("session"):
        from . import peers

        try:
            session = peers.Session(
                config["session"],
                namespace=config["peers_namespace"],
                directory=config["peers_dir"],
                kind="api",
                workspace=config["workspace"],
                inbound=config["inbound"],
            )
            session.register()
        except (peers.PeerError, ValueError) as err:
            print(json.dumps(_failure(config, str(err), "peer_session")))
            raise SystemExit(1) from None
        session.observe("prompt", prompt)
        prompt += session.note(session.take_waiting())
        app._setup_peers(session)
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            code = app.run_headless(
                prompt,
                "json",
                payload["max_turns"],
                payload["schema"],
                sampling=Sampling(**payload["sampling"]),
                allowed_tools=tuple(config["tools"]),
                instructions=instructions,
                trace=payload["trace"],
                extensions=False,
                api_base=config["api_base"],
                completion_gate=gate,
                max_cost=payload.get("max_cost"),
            )
        result = json.loads(output.getvalue())
        if session is not None:
            # Taken messages are consumed only by a completed run; otherwise they return.
            session.finish(code == 0 and not result.get("is_error"))
    finally:
        if session is not None:
            app._setup_peers(None)
            session.close()
    if session is not None:
        result.update(
            session=session.name,
            context_units=session.units,
            context_units_dropped=session.units_dropped,
        )
    result = _redact(result, config["api_key"])
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
