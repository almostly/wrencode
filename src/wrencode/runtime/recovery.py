"""Decode textual tool calls and detect replies requiring a resend."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable
from typing import Any


def parse_tool_calls(text: str, known: Callable[[str], bool]) -> list[dict[str, Any]]:
    """Parse all <tool_call> blocks from model output into structured dicts.

    The JSON object is extracted by brace matching (handles nesting), and the
    closing </tool_call> tag is optional: the mlx/transformers streaming loop
    stops at the JSON's closing brace before the tag is emitted, so requiring
    it would drop every local-model tool call.
    """
    calls: list[dict[str, Any]] = []
    pos = 0
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    while (start := text.find(open_tag, pos)) != -1:
        brace = text.find("{", start)
        close = text.find(close_tag, start)
        if brace == -1:
            # malformed block with no JSON payload; skip and keep scanning
            pos = close + len(close_tag) if close != -1 else start + len(open_tag)
            continue
        payload: tuple[str, dict[str, Any]] | None = None
        with contextlib.suppress(Exception):
            obj, rel_end = json.JSONDecoder().raw_decode(text, brace)
            if isinstance(obj, dict):
                pos = rel_end
                if payload := _call_payload(obj, known):
                    calls.append(_tool_use(len(calls), *payload))
                continue
        if close != -1 and close > brace:
            with contextlib.suppress(Exception):
                payload = _call_payload(json.loads(text[brace:close]), known)
            pos = close + len(close_tag)
        else:
            break  # JSON may still be streaming
        if payload:
            calls.append(_tool_use(len(calls), *payload))
    return calls


def _call_payload(
    obj: Any, known: Callable[[str], bool]
) -> tuple[str, dict[str, Any]] | None:
    """Return (tool, args) from {"tool", "args"} or the Hermes/Qwen {"name", "arguments"} shape."""
    if not isinstance(obj, dict):
        return None
    name = obj.get("tool", obj.get("name"))
    args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
    if isinstance(args, str):  # OpenAI-style arguments are a JSON string
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(name, str) or not known(name) or not isinstance(args, dict):
        return None
    return name, args


def _tool_use(index: int, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Build an Anthropic-shaped tool-use block with a deterministic call ID."""
    return {"type": "tool_use", "id": f"call_{index}", "name": name, "input": args}


def _bare_tool_call(text: str, known: Callable[[str], bool]) -> bool:
    """Return whether a reply is nothing but tool calls written as untagged JSON.

    Small models sometimes print {"name": "edit", "arguments": {...}} as their
    whole message, optionally in a code fence. Nothing runs, and the model goes
    on as if it had. Only a reply made up entirely of such objects counts, each
    naming a known tool and giving its arguments, so prose that quotes a call
    stays a final answer.
    """
    body = text.strip()
    if fence := re.fullmatch(r"```[A-Za-z]*\s*(.*?)\s*```", body, re.DOTALL):
        body = fence.group(1)
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(body):
        try:
            obj, pos = decoder.raw_decode(body, pos)
        except json.JSONDecodeError:
            return False
        if (
            not isinstance(obj, dict)
            or not {"args", "arguments", "parameters"} & obj.keys()
            or not _call_payload(obj, known)
        ):
            return False
        while pos < len(body) and body[pos].isspace():
            pos += 1
    return bool(body)


def garbled_tool_call(text: str, native: bool, known: Callable[[str], bool]) -> str:
    """Explain why a tool call written in a reply wasn't run, or "" if there is none.

    Native backends parse tool calls server-side, so any call left in the text
    went unrun; on the XML path an unparsed block means bad JSON or an unknown tool.
    A reply that is only untagged tool-call JSON went unrun on either path.
    """
    m = re.search(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", text, re.DOTALL)
    if not m:
        if not _bare_tool_call(text, known):
            return ""
        if native:
            return "it was written as text instead of through the function-calling interface"
        return "it was written as bare JSON without the <tool_call> tags"
    body = m.group(1)
    try:
        obj, _ = json.JSONDecoder().raw_decode(body)
    except json.JSONDecodeError as err:
        near = body[max(0, err.pos - 40) : err.pos + 20].replace("\n", "\\n")
        return f"invalid JSON at character {err.pos} ({err.msg}) near: {near}"
    if native:
        return (
            "it was written as text instead of through the function-calling interface"
        )
    name = obj.get("tool", obj.get("name")) if isinstance(obj, dict) else None
    return (
        ""
        if _call_payload(obj, known)
        else f"unknown tool or bad arguments for {name!r}"
    )
