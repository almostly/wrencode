"""Atomic limits on model calls made by one worker, including helper calls."""

from __future__ import annotations

import threading


class CallBudget:
    """Reserve model calls before network I/O; failed calls still consume a slot."""

    def __init__(self, limit: int, output_tokens: int) -> None:
        """Set positive call and per-call output limits."""
        if (
            type(limit) is not int
            or limit < 1
            or type(output_tokens) is not int
            or output_tokens < 1
        ):
            raise ValueError("call and output-token limits must be positive integers")
        self.limit = limit
        self.output_tokens = output_tokens
        self.started = 0
        self._lock = threading.Lock()

    def reserve(self, output_tokens: int) -> int:
        """Consume one call slot and clamp the requested output-token budget."""
        with self._lock:
            if self.started >= self.limit:
                raise RuntimeError("model call budget exhausted")
            self.started += 1
        return min(output_tokens, self.output_tokens)
