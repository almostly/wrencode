"""Bounded Strands swarm coordination over independent wrencode workers.

The caller fixes members, handoff destinations, policies and budgets. Models
supply tasks and routing decisions, never worker configuration or credentials.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from .api import Agent, SharedMemory
from .completion import CompletionGate
from .custom_tools import CustomTool


@dataclass(frozen=True)
class SwarmMember:
    """One fixed worker and the member names to which it may hand off."""

    name: str
    agent: Agent
    handoffs: tuple[str, ...] = ()
    can_finish: bool = True
    message_schema: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Validate a member identity and reject recursive delegation."""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", self.name):
            raise ValueError("invalid swarm member name")
        object.__setattr__(self, "handoffs", tuple(self.handoffs))
        if type(self.can_finish) is not bool or (
            not self.can_finish and not self.handoffs
        ):
            raise ValueError("a non-finishing member needs an allowed handoff")
        if self.agent.swarm_tools or "task" in self.agent.tools:
            raise ValueError("swarm members must not expose task or nested swarm tools")
        if self.message_schema is not None:
            contract = CompletionGate(answer_schema=self.message_schema)
            pending = [contract.answer_schema]
            while pending:
                value = pending.pop()
                if isinstance(value, dict):
                    if {"$ref", "$dynamicRef"} & value.keys():
                        raise ValueError("message_schema must inline references")
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
            object.__setattr__(self, "message_schema", contract.answer_schema)


@dataclass(frozen=True)
class SwarmTool:
    """An explicitly configured Strands swarm, callable directly or as an agent tool."""

    name: str
    members: tuple[SwarmMember, ...]
    max_handoffs: int = 4
    max_node_runs: int = 5
    max_model_calls: int = 20
    node_max_turns: int = 6
    max_output_tokens: int = 1024
    timeout: float = 120
    node_timeout: float = 45
    required_members: tuple[str, ...] = ()
    peer_sessions: bool = False

    def __post_init__(self) -> None:
        """Reject unbounded execution and routes to unregistered members."""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", self.name):
            raise ValueError("invalid swarm tool name")
        object.__setattr__(self, "members", tuple(self.members))
        names = [member.name for member in self.members]
        object.__setattr__(self, "required_members", tuple(self.required_members))
        if set(self.required_members) - set(names):
            raise ValueError("required members must be registered")
        if type(self.peer_sessions) is not bool:
            raise ValueError("peer_sessions must be a boolean")
        if not 1 <= len(names) <= 16 or len(set(names)) != len(names):
            raise ValueError("a swarm needs 1-16 uniquely named members")
        for member in self.members:
            if set(member.handoffs) - set(names):
                raise ValueError("handoffs must name registered members")
        for key in (
            "max_node_runs",
            "max_model_calls",
            "node_max_turns",
            "max_output_tokens",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.max_handoffs) is not int or self.max_handoffs < 0:
            raise ValueError("max_handoffs must be a non-negative integer")
        if self.max_node_runs > 64 or self.max_model_calls > 1024:
            raise ValueError("swarm limits exceed 64 node runs or 1024 model calls")
        for key in ("timeout", "node_timeout"):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 < value <= 3600
            ):
                raise ValueError(f"{key} must be finite and in (0, 3600]")

    def run(
        self, prompt: str, *, cancel: threading.Event | None = None
    ) -> dict[str, Any]:
        """Run the actual Strands coordinator and retain partial worker results on failure."""
        if not prompt.strip() or len(prompt) > 32000:
            raise ValueError("swarm prompt must be 1-32000 characters")
        try:
            from ._strands_swarm import run
        except ImportError:
            raise ImportError(
                "swarm execution requires pip install 'wrencode[strands]' (Python 3.10+)"
            ) from None
        return run(self, prompt, cancel or threading.Event())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SwarmTool:
        """Reconstruct only caller-supplied fixed configuration in a worker process."""
        config = dict(data)
        members = []
        for member in config.pop("members"):
            worker = dict(member["agent"])
            if worker.get("swarm_tools"):
                raise ValueError("nested swarm tools are unsupported")
            worker["custom_tools"] = tuple(
                CustomTool(**tool) for tool in worker.get("custom_tools", [])
            )
            if worker.get("memory") is not None:
                worker["memory"] = SharedMemory(**worker["memory"])
            if worker.get("completion_gate") is not None:
                worker["completion_gate"] = CompletionGate.from_dict(
                    worker["completion_gate"]
                )
            members.append(
                SwarmMember(
                    member["name"],
                    Agent(**worker),
                    tuple(member["handoffs"]),
                    member.get("can_finish", True),
                    member.get("message_schema"),
                )
            )
        return cls(members=tuple(members), **config)


def register_tools(configs: list[dict[str, Any]]) -> None:
    """Register fixed swarms with an explicit permission gate before any member runs."""
    from . import app, ui

    def runner(swarm: SwarmTool) -> Any:
        """Bind one swarm with budgets shared by repeated calls in this worker run."""
        remaining_calls = swarm.max_model_calls
        remaining_nodes = swarm.max_node_runs
        remaining_handoffs = swarm.max_handoffs
        deadline: float | None = None
        lock = threading.Lock()

        def execute(arguments: dict[str, Any]) -> str:
            """Gate delegation and return a bounded summary, retaining failure status."""
            if set(arguments) != {"prompt"} or not isinstance(arguments["prompt"], str):
                return "error: swarm requires exactly one string prompt"
            approval = ui.confirm("swarm", f"Run {swarm.name}?", swarm.name)
            if approval != "ok":
                return approval
            nonlocal remaining_calls, remaining_nodes, remaining_handoffs, deadline
            with lock:
                if deadline is None:
                    deadline = time.monotonic() + swarm.timeout
                seconds = deadline - time.monotonic()
                if remaining_calls <= 0 or remaining_nodes <= 0 or seconds <= 0:
                    return "error: swarm execution budget exhausted"
                bounded = dataclasses.replace(
                    swarm,
                    max_model_calls=remaining_calls,
                    max_node_runs=remaining_nodes,
                    max_handoffs=remaining_handoffs,
                    timeout=seconds,
                )
                result = bounded.run(arguments["prompt"])
                remaining_calls -= result["model_calls_charged"]
                remaining_nodes -= max(1, len(result["runs"]))
                remaining_handoffs -= len(result["handoffs"])

            summary = {key: value for key, value in result.items() if key != "runs"}
            summary["runs"] = [
                {
                    key: row.get(key)
                    for key in (
                        "agent",
                        "backend",
                        "model",
                        "is_error",
                        "stop_reason",
                        "model_calls_started",
                    )
                }
                for row in result["runs"]
            ]
            encoded = json.dumps(summary, ensure_ascii=False)
            if len(encoded) > app.MAX_OUT - 7:
                return "error: swarm result exceeds the tool output limit"
            return encoded if result["status"] == "completed" else "error: " + encoded

        return execute

    for data in configs:
        swarm = SwarmTool.from_dict(data)
        if swarm.name in app.TOOLS or swarm.name == app.RESPOND_TOOL:
            raise ValueError("swarm tool name conflicts with an existing tool")
        schema = {
            "type": "object",
            "properties": {"prompt": {"type": "string", "maxLength": 32000}},
            "required": ["prompt"],
            "additionalProperties": False,
        }
        app.TOOLS[swarm.name] = (
            "Delegate a task to a fixed, bounded team. Returns status, result, handoffs and worker outcomes.",
            schema,
            runner(swarm),
        )
