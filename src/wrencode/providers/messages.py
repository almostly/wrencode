"""Shared message conversion across provider formats."""

from __future__ import annotations

import json
from typing import Any


def flatten_content(content: Any) -> str:
    """Flatten a content list to plain string (Anthropic or Bedrock Converse blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            parts.append(block["text"])
        elif btype == "tool_use":
            parts.append(
                f'<tool_call>{{"tool": "{block["name"]}", "args": {json.dumps(block["input"])}}}</tool_call>'
            )
        elif btype == "tool_result":
            parts.append(f"Tool result: {block.get('content', '')}")
        # Bedrock Converse blocks have no "type" key.
        elif "text" in block:
            parts.append(block["text"])
        elif "toolUse" in block:
            tu = block["toolUse"]
            parts.append(
                f'<tool_call>{{"tool": "{tu.get("name", "")}", "args": {json.dumps(tu.get("input", {}))}}}</tool_call>'
            )
        elif "toolResult" in block:
            tr = block["toolResult"]
            txt = " ".join(
                c.get("text", "") for c in tr.get("content", []) if isinstance(c, dict)
            )
            parts.append(f"Tool result: {txt}")
    return "\n".join(parts)
