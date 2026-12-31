"""OpenAI-compatible streaming and chat history adapters."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

from .messages import flatten_content


def stream(
    events: Iterator[dict[str, Any]],
    on_text: Callable[[str], None],
    *,
    keep_reasoning: bool,
) -> dict[str, Any]:
    """Assemble streamed chat-completion chunks into one choice with its usage."""
    text = ""
    refusal = ""
    reasoning = ""
    calls: dict[int, dict[str, Any]] = {}
    finish = None
    usage: dict[str, Any] = {}
    for chunk in events:
        if chunk.get("error"):
            err = chunk["error"]
            raise RuntimeError(
                f"stream error: {err.get('message', err) if isinstance(err, dict) else err}"
            )
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if keep_reasoning and isinstance(delta.get("reasoning_content"), str):
                reasoning += delta["reasoning_content"]
            if isinstance(delta.get("refusal"), str):
                refusal += delta["refusal"]
            piece = delta.get("content")
            if piece:
                text += piece
                on_text(piece)
            for tc in delta.get("tool_calls") or []:
                if "index" in tc:
                    i = int(tc["index"])
                elif tc.get("id") and all(c["id"] != tc["id"] for c in calls.values()):
                    i = len(calls)  # servers that send whole calls without an index
                else:
                    i = max(calls, default=0)
                call = calls.setdefault(
                    i,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    call["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    call["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    call["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if refusal:
        message["refusal"] = refusal
    if reasoning:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage,
    }


def _defang_tool_tags(text: str) -> str:
    """Escape literal tool-call tags so quoted text cannot become a tool request."""
    return text.replace("<tool_call>", "<tool-call>").replace(
        "</tool_call>", "</tool-call>"
    )


def messages_for_chat(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Coerce history into OpenAI chat format.

    History is shared across backends (~/.wrencode/history.json), so turns saved by
    Anthropic/Bedrock backends carry content-block lists that OpenAI-compatible APIs
    reject. tool_use/toolUse blocks become assistant tool_calls and their results
    become role "tool" messages; other blocks are flattened to text. Native OpenAI
    turns pass through. Tool calls left without a result are dropped, since the API
    requires every tool_call id to be answered. Literal <tool_call> tags left in text
    (from XML-backend turns) are defanged: GLM models treat them as template tokens
    and NanoGPT fails the request with a 503.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        msg = m
        if isinstance(content, str) and "tool_call>" in content:
            msg = {**m, "content": _defang_tool_tags(content)}
        if content is None or isinstance(content, str):
            out.append(msg)
            continue
        texts: list[str] = []
        calls: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" or "toolUse" in block:
                tu = block.get("toolUse", block)
                calls.append(
                    {
                        "id": tu.get("id") or tu.get("toolUseId", ""),
                        "type": "function",
                        "function": {
                            "name": tu.get("name", ""),
                            "arguments": json.dumps(tu.get("input", {})),
                        },
                    }
                )
            elif block.get("type") == "tool_result" or "toolResult" in block:
                tr = block.get("toolResult", block)
                body = tr.get("content", "")
                if not isinstance(body, str):
                    body = flatten_content(body)
                body = _defang_tool_tags(body)
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.get("tool_use_id")
                        or tr.get("toolUseId", ""),
                        "content": body,
                    }
                )
            else:
                texts.append(flatten_content([block]))
        text = _defang_tool_tags("\n".join(t for t in texts if t))
        if m["role"] == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            out.extend(results)
            if text:
                out.append({"role": m["role"], "content": text})

    # Keep only tool_calls answered by the tool messages directly after them, and
    # only tool messages answering the assistant turn before them.
    fixed: list[dict[str, Any]] = []
    i = 0
    while i < len(out):
        m = out[i]
        if m["role"] == "tool":  # orphan: no preceding assistant tool_calls
            fixed.append({"role": "user", "content": f"Tool result: {m['content']}"})
            i += 1
            continue
        if m["role"] == "assistant" and m.get("tool_calls"):
            j = i + 1
            while j < len(out) and out[j]["role"] == "tool":
                j += 1
            answered = {t["tool_call_id"] for t in out[i + 1 : j]}
            calls = [c for c in m["tool_calls"] if c["id"] in answered]
            kept = {c["id"] for c in calls}
            msg = {k: v for k, v in m.items() if k != "tool_calls"}
            if calls:
                msg["tool_calls"] = calls
            fixed.append(msg)
            for t in out[i + 1 : j]:
                if t["tool_call_id"] in kept:
                    fixed.append(t)
                else:
                    fixed.append(
                        {"role": "user", "content": f"Tool result: {t['content']}"}
                    )
            i = j
            continue
        fixed.append(m)
        i += 1
    return fixed
