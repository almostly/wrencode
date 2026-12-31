"""Accounting shared across retries, compaction and delegated calls."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any


class CostLimitError(RuntimeError):
    """Stop when a request would continue past the estimated spending threshold."""


@dataclass
class RunContext:
    """Track a single headless invocation independently of retained conversation history."""

    max_cost: float | None = None
    started: float = field(default_factory=time.monotonic)
    turns: int = 0
    tools: int = 0
    files: set[str] = field(default_factory=set)
    requests: int = 0
    checks: int = 0

    def before_request(self, usage: Any) -> None:
        """Block subsequent requests when pricing is incomplete or the limit was reached."""
        if self.max_cost is None:
            return
        if (
            usage.session_calls != self.requests
            or usage.unpriced_calls
            or not math.isfinite(usage.session_cost)
        ):
            raise CostLimitError(
                "Cannot continue without complete model usage and pricing"
            )
        if usage.session_cost >= self.max_cost:
            raise CostLimitError("Estimated model cost limit reached")
        self.requests += 1

    def rejected(self, usage: Any) -> None:
        """Forget one request the provider refused for size before running it.

        A prompt rejected as too long reports no usage because none was spent.
        Without this, the compaction and retry that follow would be blocked as
        if usage had gone missing. Other failures keep blocking the next call.
        """
        if self.max_cost is not None and self.requests > usage.session_calls:
            self.requests -= 1

    def record(self, name: str, args: dict[str, Any], result: str) -> None:
        """Count top-level tool attempts and distinct successful file tool targets."""
        if name == "respond":
            return
        self.tools += 1
        if (
            name in {"write", "edit"}
            and not result.startswith(("error:", "cancelled:"))
            and args.get("path")
        ):
            self.files.add(str(args["path"]))

    def summary(self) -> dict[str, Any]:
        """Expose counts without file paths or tool payloads."""
        return {
            "tool_calls": self.tools,
            "files_written": len(self.files),
            "verification_attempts": self.checks,
            "duration_seconds": round(time.monotonic() - self.started, 3),
        }
