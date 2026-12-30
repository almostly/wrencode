"""OpenTelemetry spans for Agent runs, emitted in the caller's process.

The isolated worker only records a timeline of model and tool calls. The caller
turns it into spans with the application's own tracer provider, so exporter
endpoints and credentials never enter the worker. Span names and attributes
follow the OpenTelemetry semantic conventions for generative AI. Without
opentelemetry-api installed, nothing is recorded or emitted.
"""

from __future__ import annotations

from typing import Any

from . import __version__


def available() -> bool:
    """Whether the OpenTelemetry API can be imported."""
    import importlib.util

    try:
        return importlib.util.find_spec("opentelemetry.trace") is not None
    except ModuleNotFoundError:
        return False


def emit(
    *,
    backend: str,
    model: str,
    start_ns: int,
    end_ns: int,
    data: dict[str, Any] | None,
    error: str = "",
) -> None:
    """Emit one invoke_agent span with chat and execute_tool children under the current context."""
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind, Status, StatusCode

    tracer = trace.get_tracer("wrencode", __version__)
    events = list((data or {}).get("timeline", []))
    root = tracer.start_span(
        "invoke_agent wrencode",
        kind=SpanKind.INTERNAL,
        start_time=start_ns,
        attributes={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "wrencode",
            "gen_ai.provider.name": backend,
            "gen_ai.request.model": model,
        },
    )
    if data is not None:
        usage = data.get("timeline_usage") or {}
        for key in ("input_tokens", "output_tokens"):
            if key in usage:  # absent when no response reported usage
                root.set_attribute(f"gen_ai.usage.{key}", int(usage[key]))
        root.set_attributes(
            {
                "wrencode.stop_reason": str(data.get("stop_reason", "")),
                "wrencode.num_turns": int(data.get("num_turns") or 0),
                "wrencode.timeline_dropped": int(data.get("timeline_dropped") or 0),
            }
        )
        if isinstance(data.get("cost_usd"), (int, float)):
            root.set_attribute("wrencode.cost_usd", float(data["cost_usd"]))
    context = trace.set_span_in_context(root)
    for event in events:
        if event.get("kind") == "chat":
            name = f"chat {event.get('request_model') or model}"
            attributes: dict[str, Any] = {
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": event.get("backend") or backend,
                "gen_ai.request.model": event.get("request_model") or model,
            }
            if event.get("response_model"):
                attributes["gen_ai.response.model"] = event["response_model"]
            if event.get("finish_reasons"):
                attributes["gen_ai.response.finish_reasons"] = list(
                    event["finish_reasons"]
                )
            for key, attribute in (
                ("input_tokens", "gen_ai.usage.input_tokens"),
                ("output_tokens", "gen_ai.usage.output_tokens"),
                ("cache_read_tokens", "gen_ai.usage.cache_read.input_tokens"),
                ("cache_write_tokens", "gen_ai.usage.cache_creation.input_tokens"),
            ):
                if event.get(key) is not None:
                    attributes[attribute] = int(event[key])
            if event.get("cost_usd") is not None:
                attributes["wrencode.cost_usd"] = float(event["cost_usd"])
            span = tracer.start_span(
                name,
                context=context,
                kind=SpanKind.CLIENT,
                start_time=event["start_ns"],
                attributes=attributes,
            )
        elif event.get("kind") == "verification":
            span = tracer.start_span(
                f"verify {event['name']}",
                context=context,
                kind=SpanKind.INTERNAL,
                start_time=event["start_ns"],
                attributes={"wrencode.verification.passed": event["passed"]},
            )
            if not event["passed"]:
                span.set_status(Status(StatusCode.ERROR))
        elif event.get("kind") == "tool":
            attributes = {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": str(event.get("name", "")),
                "gen_ai.tool.type": "function",
                "wrencode.tool.status": str(event.get("status", "")),
            }
            if event.get("agent"):
                attributes["wrencode.agent"] = str(event["agent"])
            if "arguments_json" in event:
                attributes["gen_ai.tool.call.arguments"] = event["arguments_json"]
                attributes["gen_ai.tool.call.result"] = event.get("result", "")
            span = tracer.start_span(
                f"execute_tool {event.get('name', '')}",
                context=context,
                kind=SpanKind.INTERNAL,
                start_time=event["start_ns"],
                attributes=attributes,
            )
            if event.get("status") == "error":
                span.set_status(Status(StatusCode.ERROR))
        else:
            continue
        span.end(end_time=event["end_ns"])
    if error or (data is not None and data.get("is_error")):
        root.set_status(
            Status(
                StatusCode.ERROR,
                error or str(data.get("stop_reason", "")) if data else error,
            )
        )
        root.set_attribute(
            "error.type", error or str((data or {}).get("stop_reason", "error"))
        )
    root.end(end_time=end_ns)
