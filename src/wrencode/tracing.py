"""Bounded, opt-in tool observations; content mode can contain sensitive data."""

from __future__ import annotations

import json
import threading
import time
from typing import Any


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
        if self.mode == "off":
            return
        status = "returned"
        if result.startswith("error:"):
            status = "error"
        elif result.startswith("cancelled:"):
            status = "cancelled"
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
