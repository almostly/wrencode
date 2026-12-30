"""Bounded, opt-in tool observations and a run timeline; content mode can contain sensitive data."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

from .runtime.events import RunEvent


def _interval(started: float) -> tuple[int, int]:
    """Wall-clock start and end in nanoseconds for an interval begun at a monotonic time."""
    end = time.time_ns()
    if not started:
        return end, end
    return end - int(max(0.0, time.monotonic() - started) * 1e9), end


class Timeline:
    """Model and tool events of one run with wall-clock times, for the caller to export.

    Off unless enabled. Arguments and results are kept only when content is set.
    """

    def __init__(self, limit: int = 2000) -> None:
        """Start disabled with an event bound."""
        self.enabled = False
        self.publish: Callable[[RunEvent], None] | None = None
        self.content = False
        self.limit = limit
        self.events: list[dict[str, Any]] = []
        self.dropped = 0
        self.usage: dict[str, int] = {}
        self._lock = threading.Lock()

    def started(
        self, kind: Literal["model", "tool"], name: str, agent: str = ""
    ) -> None:
        """Publish progress without retaining extra timeline entries."""
        if self.publish:
            self.publish(
                RunEvent(
                    "tool.started" if kind == "tool" else "model.started", name, agent
                )
            )

    def verification(self, started: float, passed: bool, phase: str) -> None:
        """Share target verification outcomes without exposing verifier output."""
        if not self.enabled and not self.publish:
            return
        start, end = _interval(started)
        if self.publish:
            self.publish(
                RunEvent(
                    "verification.completed",
                    phase,
                    duration=(end - start) / 1e9,
                    passed=passed,
                )
            )
        if self.enabled:
            self._add(
                {
                    "kind": "verification",
                    "name": phase,
                    "passed": passed,
                    "start_ns": start,
                    "end_ns": end,
                }
            )

    def _add(self, event: dict[str, Any]) -> None:
        """Append one event within the bound."""
        with self._lock:
            if len(self.events) >= self.limit:
                self.dropped += 1
                return
            self.events.append(event)

    def model(self, started: float, **fields: Any) -> None:
        """Record one completed model request begun at a monotonic time; token totals ignore the bound."""
        if not self.enabled and not self.publish:
            return
        start, end = _interval(started)
        if self.publish:
            self.publish(
                RunEvent(
                    "model.completed",
                    fields.get("request_model", ""),
                    duration=(end - start) / 1e9,
                    input_tokens=fields.get("input_tokens"),
                    output_tokens=fields.get("output_tokens"),
                    cost_usd=fields.get("cost_usd"),
                )
            )
        if not self.enabled:
            return
        with self._lock:
            for key in ("input_tokens", "output_tokens"):
                if fields.get(key) is not None:
                    self.usage[key] = self.usage.get(key, 0) + int(fields[key])
        self._add({"kind": "chat", "start_ns": start, "end_ns": end, **fields})

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent copy of the events, drop count and token totals.

        Tools still running after a cancelled batch's join can finish later; their
        events are not in an earlier snapshot.
        """
        with self._lock:
            return {
                "timeline": list(self.events),
                "timeline_dropped": self.dropped,
                "timeline_usage": dict(self.usage),
            }

    def tool(
        self,
        name: str,
        started: float,
        status: str,
        agent: str,
        args: dict[str, Any],
        result: str,
    ) -> None:
        """Record one completed tool call begun at a monotonic time."""
        if not self.enabled and not self.publish:
            return
        start, end = _interval(started)
        if self.publish:
            self.publish(
                RunEvent(
                    "tool.completed",
                    name,
                    agent,
                    duration=(end - start) / 1e9,
                    status=status,
                )
            )
        if not self.enabled:
            return
        event: dict[str, Any] = {
            "kind": "tool",
            "name": name,
            "status": status,
            "agent": agent,
            "start_ns": start,
            "end_ns": end,
        }
        if self.content:
            event["arguments_json"] = json.dumps(args, ensure_ascii=False, default=str)[
                :16000
            ]
            event["result"] = result[:16000]
        self._add(event)


TIMELINE = Timeline()


class ToolTrace:
    """Collect completed calls without treating successful returns as verified effects."""

    def __init__(self, mode: str = "off", limit: int = 1000) -> None:
        """Select off, metadata, or content recording and bound the event count."""
        if mode not in {"off", "metadata", "content"}:
            raise ValueError("trace must be off, metadata or content")
        self.mode = mode
        self.limit = limit
        self.events: list[dict[str, Any]] = []
        self.dropped = 0
        self._lock = threading.Lock()

    def record(
        self, name: str, args: dict[str, Any], result: str, started: float, agent: str
    ) -> None:
        """Append a completion event, bounding content and preserving its truncation flag."""
        status = "returned"
        if result.startswith("error:"):
            status = "error"
        elif result.startswith("cancelled:"):
            status = "cancelled"
        TIMELINE.tool(name, started, status, agent, args, result)
        if self.mode == "off":
            return
        event: dict[str, Any] = {
            "tool": name,
            "agent": agent,
            "status": status,
            "duration_ms": round((time.monotonic() - started) * 1000, 3),
        }
        if self.mode == "content":
            encoded = json.dumps(args, ensure_ascii=False, default=str)
            event["arguments_json"] = encoded[:16000]
            event["result"] = result[:16000]
            event["truncated"] = len(encoded) > 16000 or len(result) > 16000
        with self._lock:
            if len(self.events) >= self.limit:
                self.dropped += 1
                return
            event["sequence"] = len(self.events) + 1
            self.events.append(event)
