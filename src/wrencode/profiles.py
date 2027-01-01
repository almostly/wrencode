"""Opt-in model capabilities shared by a worker and its subagents."""

from __future__ import annotations

import json
import os
import pathlib
import sys
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelProfile:
    """Narrow tool exposure and tune the agent loop without changing credentials."""

    name: str = ""
    context_window: int | None = None
    tool_protocol: str = "auto"
    tools: tuple[str, ...] | None = None
    parallel_tools: bool | None = None
    compact_prompt: bool = False
    reasoning: bool | None = None
    fallback_model: str = ""
    malformed_calls: int = 2
    repeated_calls: int | None = None
    empty_responses: int | None = None

    def allows(self, name: str) -> bool:
        """Keep respond available for the application response contract."""
        return self.tools is None or name == "respond" or name in self.tools

    def validate(self, backend: str, model: str, native: bool) -> None:
        """Reject contradictory or unsupported options before sending a prompt."""
        if backend == "claude-agent-sdk":
            raise ValueError("model profiles require the wrencode agent loop")
        if self.name and self.name != model:
            raise ValueError("profile name differs from the selected model")
        if (
            self.reasoning is not None
            and backend != "openai-compatible"
            and not (
                backend == "ollama"
                and model.split(":")[0] == "qwen3"
                and not self.fallback_model
            )
        ):
            raise ValueError(
                "reasoning requires an openai-compatible template server or a single Ollama qwen3 model"
            )
        if self.tool_protocol == "native" and not native:
            raise ValueError("native tools unavailable for this backend")
        if self.tool_protocol == "xml" and native:
            raise ValueError("XML tools unavailable for this backend")
        if self.fallback_model:
            if (
                backend not in {"openai-compatible", "openai", "ollama", "openrouter"}
                or not native
            ):
                raise ValueError("fallback requires native OpenAI-style tool calls")
            if self.fallback_model == model:
                raise ValueError("fallback_model must differ from the primary model")
            if os.environ.get("WRENCODE_PRICE"):
                raise ValueError(
                    "a single WRENCODE_PRICE cannot price a fallback model"
                )


def _mapping(data: Any, keys: set[str]) -> dict[str, Any]:
    """Catch misspelled settings before they silently change behavior."""
    if not isinstance(data, dict) or set(data) - keys:
        raise ValueError(f"expected profile object with keys from {sorted(keys)}")
    return data


def load_profile(path: str) -> ModelProfile:
    """Read an explicit JSON or TOML file, rejecting implicit type conversions."""
    if not path:
        return ModelProfile()
    try:
        file = pathlib.Path(path).expanduser()
        text = file.read_text(encoding="utf-8")
        if file.suffix.lower() == ".toml":
            if sys.version_info < (3, 11):
                raise ValueError("TOML profiles require Python 3.11+, or use JSON")
            import tomllib

            data = tomllib.loads(text)
        else:
            data = json.loads(text)
    except (OSError, ValueError) as err:
        # An OSError's own text repeats the path, which may be a mistyped secret.
        detail = (
            (err.strerror or "Operating system error")
            if isinstance(err, OSError)
            else str(err)
        )
        raise ValueError(f"cannot load model profile: {detail}") from err
    root = _mapping(data, {"model", "recovery"})
    model = _mapping(
        root.get("model", {}),
        {
            "name",
            "context_window",
            "tools",
            "parallel_tools",
            "tool_protocol",
            "compact_prompt",
            "reasoning",
            "fallback_model",
        },
    )
    recovery = _mapping(
        root.get("recovery", {}),
        {"malformed_calls", "repeated_calls", "empty_responses"},
    )
    for key in ("name", "fallback_model"):
        if key in model and (
            not isinstance(model[key], str)
            or not model[key].strip()
            or not model[key].isprintable()
        ):
            raise ValueError(f"{key} must be a non-empty printable model name")
    for key in ("parallel_tools", "compact_prompt", "reasoning"):
        if key in model and type(model[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if model.get("tool_protocol", "auto") not in ("auto", "native", "xml"):
        raise ValueError("tool_protocol must be auto, native or xml")
    window = model.get("context_window", 1024)
    if type(window) is not int or window < 1024:
        raise ValueError("context_window must be an integer of at least 1024")
    if "tools" in model:
        names = model["tools"]
        if not isinstance(names, list) or not all(
            isinstance(n, str) and n.strip() for n in names
        ):
            raise ValueError("tools must be an array of tool names")
        model["tools"] = tuple(names)
    for key, value in recovery.items():
        minimum = 2 if key == "repeated_calls" else 0
        if type(value) is not int or not minimum <= value <= 20:
            raise ValueError(f"{key} must be an integer in {minimum}..20")
    return ModelProfile(**model, **recovery)
