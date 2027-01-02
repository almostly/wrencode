"""Anthropic event assembly and server-side tool activity."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator
from typing import Any


def stream(
    events: Iterator[dict[str, Any]],
    on_text: Callable[[str], None],
    on_block: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Assemble a streamed Messages reply into the shape a plain request returns.

    Text deltas go to `on_text` as they arrive. Every block is kept whole, with
    tool inputs parsed from their JSON deltas and thinking blocks carrying their
    signature, so the message can go back into history unchanged. Server-side
    tool blocks (a web search and its results) are passed to `on_block` as each
    completes, so they can be shown in order.
    """
    message: dict[str, Any] = {"role": "assistant", "content": []}
    blocks: list[dict[str, Any]] = message["content"]
    partial: dict[int, str] = {}
    for event in events:
        kind = event.get("type")
        if kind == "message_start":
            message.update(event.get("message") or {})
            message["content"] = blocks
        elif kind == "content_block_start":
            block = dict(event.get("content_block") or {})
            if block.get("type") in ("tool_use", "server_tool_use"):
                partial[int(event.get("index", len(blocks)))] = ""
            blocks.append(block)
        elif kind == "content_block_delta":
            index = int(event.get("index", len(blocks) - 1))
            while index >= len(blocks):
                blocks.append({"type": "text", "text": ""})
            block = blocks[index]
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                text = str(delta.get("text", ""))
                block["text"] = block.get("text", "") + text
                if text:
                    on_text(text)
            elif dtype == "input_json_delta":
                partial[index] = partial.get(index, "") + str(
                    delta.get("partial_json", "")
                )
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + str(
                    delta.get("thinking", "")
                )
            elif dtype == "signature_delta":
                block["signature"] = str(delta.get("signature", ""))
        elif kind == "content_block_stop":
            index = int(event.get("index", -1))
            if index in partial:
                raw = partial.pop(index)
                if raw.strip():  # otherwise the input came whole with the block start
                    try:
                        blocks[index]["input"] = json.loads(raw)
                    except ValueError:
                        blocks[index]["input"] = {}
                elif not isinstance(blocks[index].get("input"), dict):
                    blocks[index]["input"] = {}
            if (
                on_block is not None
                and 0 <= index < len(blocks)
                and str(blocks[index].get("type", "")) in SERVER_BLOCKS
            ):
                on_block(blocks[index])
        elif kind == "message_delta":
            message.update({k: v for k, v in (event.get("delta") or {}).items()})
            usage = event.get("usage")
            if usage is None or isinstance(usage, dict):
                message["usage"] = {**message.get("usage", {}), **(usage or {})}
            else:
                # Final counts that cannot be read: the first ones are not the
                # bill, so the reply is left without usage and is not priced.
                message["usage"] = {}
        elif kind == "error":
            err = event.get("error") or {}
            raise RuntimeError(
                f"stream error: {err.get('type', '')}: {err.get('message', '')}"
            )
    for index, raw in partial.items():  # a stream cut before the block closed
        if raw.strip():
            with contextlib.suppress(ValueError):
                blocks[index]["input"] = json.loads(raw)
    # A text block opened but never written to (around a tool call, or a cut
    # stream) must not go back to the API: it rejects empty text blocks.
    message["content"] = [
        b for b in blocks if b.get("type") != "text" or str(b.get("text", "")).strip()
    ]
    return message


# Blocks a server-side tool leaves in a reply: what Claude searched and what came back.
SERVER_BLOCKS: frozenset[str] = frozenset({"server_tool_use", "web_search_tool_result"})


def describe_server_block(block: dict[str, Any]) -> str:
    """Describe server-side search activity, omitting internal filtering code.

    One line for a server-side tool block: the search, or how many results; '' for the
    code the search runs to filter its results, which is noise.
    """
    kind = block.get("type")
    if kind == "server_tool_use":
        if block.get("name") != "web_search":
            return ""
        query = (block.get("input") or {}).get("query", "")
        return f"web_search {json.dumps(query, ensure_ascii=False)}"
    content = block.get("content")
    if isinstance(content, dict):  # an error
        return f"search failed: {content.get('error_code', 'error')}"
    results = [c for c in (content or []) if isinstance(c, dict) and c.get("url")]
    titles = ", ".join(str(c.get("title") or c["url"])[:40] for c in results[:3])
    more = f" (+{len(results) - 3})" if len(results) > 3 else ""
    return f"{len(results)} results: {titles}{more}" if results else "no results"
