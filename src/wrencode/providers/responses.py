"""ChatGPT plan inference through the public, stateless Responses API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

from .. import ui
from ..auth import chatgpt
from ..transport import open_url
from .openai import messages_for_chat


def _failure(code: str, status: int = 0) -> ValueError:
    """Report a safe diagnostic without provider payloads or credentials."""
    if code == "subscription_sharing_usage_limit_exceeded" or status == 429:
        return ValueError(
            f"ChatGPT usage limit reached. Manage usage at {chatgpt.USAGE}"
        )
    if status in {401, 403} or code == "subscription_sharing_invalid_user":
        return ValueError(chatgpt.RELOGIN)
    if code == "subscription_sharing_unsupported_capability":
        return ValueError("This capability is unavailable for ChatGPT plan requests")
    return ValueError(
        f"ChatGPT request failed (HTTP {status})"
        if status
        else "ChatGPT response failed or was incomplete"
    )


@contextmanager
def _open(payload: dict[str, Any] | None = None) -> Generator[Any, None, None]:
    """Pin the resource and refresh once for a 401 before stream consumption."""
    from .. import backends

    account = chatgpt.ACCOUNT
    token = chatgpt.access(account)
    for attempt in range(2):
        req = urllib.request.Request(
            chatgpt.RESOURCE + ("/models" if payload is None else "/responses"),
            data=None if payload is None else json.dumps(payload).encode(),
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "Accept": "application/json"
                if payload is None
                else "text/event-stream",
            },
        )
        try:
            stream = open_url(
                req, timeout=20 if payload is None else backends.HTTP_TIMEOUT
            )
        except urllib.error.HTTPError as err:
            err.close()
            if err.code == 401 and not attempt:
                token = chatgpt.access(account, rejected=token)
                continue
            raise _failure("", err.code) from None
        with stream:
            yield stream
        return


def models() -> list[str]:
    """Return selectable model slugs in the account's own catalog order."""
    with _open() as response:
        catalog = json.load(response)
    choices = [
        m["slug"]
        for m in catalog.get("models", [])
        if m.get("visibility") == "list"
        and isinstance(m.get("slug"), str)
        and m["slug"]
        and m["slug"].isprintable()
    ]
    if not choices:
        raise ValueError("No visible ChatGPT plan models for this account")
    return choices


def _input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay the complete local history with native call IDs and tool outputs."""
    items = []
    for msg in messages_for_chat(messages):
        role = msg["role"]
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                }
            )
            continue
        if msg.get("content"):
            items.append(
                {
                    "role": "developer" if role == "system" else role,
                    "content": msg["content"],
                }
            )
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "namespace": "wrencode",
                    "name": fn["name"],
                    "arguments": fn["arguments"],
                }
            )
    return items


def _normalize(response: dict[str, Any]) -> dict[str, Any]:
    """Adapt only terminal output for the loop's atomic native argument validation."""
    calls = []
    parts = []
    for item in response["output"]:
        if item["type"] == "function_call":
            if item.get("namespace", "wrencode") != "wrencode":
                raise ValueError("Unexpected function namespace")
            calls.append(
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
            )
        elif item["type"] == "message":
            for block in item["content"]:
                if block["type"] == "refusal":
                    raise ValueError("ChatGPT declined this request")
                if block["type"] == "output_text":
                    parts.append(block["text"])
    if not calls and not any(parts):
        raise ValueError("ChatGPT returned no text or function calls")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(parts)}
    if calls:
        message["tool_calls"] = calls
    result: dict[str, Any] = {
        "choices": [
            {"message": message, "finish_reason": "tool_calls" if calls else "stop"}
        ]
    }
    if usage := response.get("usage"):
        result["usage"] = {
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "prompt_tokens_details": usage.get("input_tokens_details", {}),
        }
    return result


def generate(
    model: str,
    instructions: str,
    messages: list[dict[str, Any]],
    tools: list[tuple[str, str, dict[str, Any]]],
    on_text: Callable[[str], None] | None = None,
    *,
    required: bool = False,
) -> dict[str, Any]:
    """Consume SSE until explicit completion without dispatching partial calls."""
    body: dict[str, Any] = {
        "model": model,
        "store": False,
        "stream": True,
        "instructions": instructions,
        "input": _input(messages),
    }
    if tools:
        functions = [
            {
                "type": "function",
                "name": name,
                "description": desc,
                "parameters": params,
                "strict": False,
            }
            for name, desc, params in tools
        ]
        body["tools"] = [
            {
                "type": "namespace",
                "name": "wrencode",
                "description": "Local tools managed by Wrencode",
                "tools": functions,
            }
        ]
        if required:
            body["tool_choice"] = "required"
    with _open(body) as stream:
        for raw in stream:
            ui.check_cancelled()
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            kind = event.get("type")
            if kind == "response.output_text.delta" and on_text:
                on_text(event["delta"])
            if kind in {"error", "response.failed", "response.incomplete"}:
                error = (
                    event.get("response", {}).get("error")
                    or event.get("error")
                    or event
                )
                raise _failure(error.get("code", ""))
            if kind == "response.completed":
                return _normalize(event["response"])
    raise ValueError("ChatGPT stream ended without a completed response")
