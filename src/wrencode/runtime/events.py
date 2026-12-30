"""Public progress events shared by the worker, tracing and Python clients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ..api import AgentResult

EventType = Literal[
    "run.started",
    "model.started",
    "model.completed",
    "tool.started",
    "tool.completed",
    "verification.completed",
    "run.completed",
]


@dataclass(frozen=True)
class RunEvent:
    """One observation. Duration is in seconds and result belongs to run.completed."""

    type: EventType
    name: str = ""
    agent: str = ""
    duration: float | None = None
    status: str = ""
    passed: bool | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    result: AgentResult | None = None
