"""Validated sampling overrides shared by requests and process-backed workers."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Sampling:
    """Optional request overrides; None preserves the backend's existing default."""

    temperature: float | None = None
    max_tokens: int | None = None

    def __post_init__(self) -> None:
        """Reject non-finite temperatures and invalid output-token budgets."""
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or not 0 <= self.temperature <= 2
        ):
            raise ValueError("temperature must be finite and between 0 and 2")
        if self.max_tokens is not None and (
            type(self.max_tokens) is not int or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer")

    def validate_backend(self, backend: str) -> None:
        """Check the narrower temperature range of Anthropic and Bedrock APIs."""
        if backend == "chatgpt" and (
            self.temperature is not None or self.max_tokens is not None
        ):
            raise ValueError(
                "ChatGPT plan requests do not support temperature or max-output-tokens"
            )
        if (
            backend in {"anthropic", "local", "bedrock"}
            and self.temperature is not None
            and self.temperature > 1
        ):
            raise ValueError(f"temperature must be at most 1 for {backend}")
