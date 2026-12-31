"""Run a model turn, recovering malformed replies within the caller's budgets."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .. import backends, ui

# A request the provider turned down before running it, as _http_post reports it.
_SIZE_REJECTION = re.compile(r"HTTP (400|413|422)\b")


def run_agent_turn(
    messages: list[dict[str, Any]],
    system_prompt: str,
    mlx_state: tuple[Any, Any] | None,
    max_iters: int = 0,
) -> str:
    """Generate a response and execute any tool calls, repeating until no tools remain.

    max_iters > 0 caps the tool-calling rounds (used to bound subagents);
    0 means unlimited, preserving the interactive default. Returns why the turn
    ended: "done", "max_turns", "max_tokens", "tool_errors",
    "no_structured_output", "malformed_tool_call", "empty_response", or "cancelled".
    """
    from .. import app

    iters = 0
    last_tool_error: str | None = None
    repeated_tool_error_count = 0
    retried_overflow = False
    truncations = 0
    respond_nudges = 0
    garbled_nudges = 0
    empty_nudges = 0
    profile = backends.PROFILE
    request_model = ""
    repeat_limit = profile.repeated_calls or app.REPEATED_CALL_STOP
    failed_calls: dict[str, int] = {}
    # Per (name, args): hash of the last successful result and how often it repeated.
    seen_results: dict[str, tuple[int, int]] = {}
    answer_only = False
    refusals = 0
    try:
        while True:
            if max_iters and iters >= max_iters:
                print(f"{app.YELLOW}(stopped after {max_iters} iterations){app.RESET}")
                return "max_turns"
            iters += 1
            if backends.RUN is not None and not ui._subagent_depth():
                backends.RUN.turns += 1
            if app.COMPACT_AT and app.estimate_tokens(messages, system_prompt) > (
                backends.CONTEXT_TOKENS * app.COMPACT_AT
            ):
                app.auto_compact(messages, mlx_state)
            if (
                profile.fallback_model
                and not request_model
                and garbled_nudges + empty_nudges >= 2
            ):
                request_model = profile.fallback_model
                ui.print_system(f"Retrying with fallback model {request_model}")
            printer: ui.StreamPrinter | None = None
            try:
                with app.thinking_spinner() as spinner:
                    if app._streams_here():
                        printer = ui.StreamPrinter(on_first=spinner.stop)
                    response_text = app.get_response_cancellable(
                        messages,
                        system_prompt,
                        mlx_state,
                        printer.feed if printer else None,
                        app._server_block_printer(printer, spinner)
                        if printer
                        else None,
                        answer_only=answer_only,
                        request_model=request_model,
                    )
            except Exception as err:
                if printer is not None:
                    printer.close()
                # The window guess was too big: compact once and retry the round.
                if retried_overflow or not app._CONTEXT_ERROR.search(str(err)):
                    raise
                ui.print_system("⟳ Context limit hit, compacting and retrying")
                retried_overflow = True
                # Only a provider's own refusal of the request is known to be
                # unbilled; any other failure that mentions context stays counted.
                if backends.RUN is not None and _SIZE_REJECTION.match(str(err)):
                    backends.RUN.rejected(backends.USAGE)
                app.auto_compact(messages, mlx_state)
                # The refused round is not a turn, here or in the run's count.
                iters -= 1
                if backends.RUN is not None and not ui._subagent_depth():
                    backends.RUN.turns -= 1
                continue
            except BaseException:  # Escape: what the worker still streams is dropped
                if printer is not None:
                    printer.close()
                raise
            retried_overflow = False
            try:
                display_text, tool_calls, raw_data = app._parse_response(
                    response_text, request_model
                )
            except backends.NativeToolArgumentsError:
                if printer is not None:
                    printer.close()
                # Drop the whole batch: no partial execution or invalid tool history.
                garbled_nudges += 1
                if garbled_nudges > profile.malformed_calls:
                    return "malformed_tool_call"
                # The dropped reply still takes its turn, so roles keep alternating.
                messages.append({"role": "assistant", "content": "(invalid tool call)"})
                messages.append(
                    {
                        "role": "user",
                        "content": app.GARBLED_NUDGE.format(
                            why="invalid native tool-call arguments"
                        ),
                    }
                )
                continue
            if printer is not None and printer.started:
                printer.close()  # already on screen as it streamed
            else:
                if raw_data is not None and printer is None:
                    for block in raw_data.get("content") or []:
                        if (
                            isinstance(block, dict)
                            and block.get("type") in backends.SERVER_BLOCKS
                            and backends.describe_server_block(block)
                        ):
                            print(app._server_block_line(block))
                if display_text:
                    ui.print_agent_message(display_text)
            if (
                not tool_calls
                and raw_data is not None
                and backends._is_truncated(raw_data)
            ):
                # Cut off before acting (often spent on reasoning): nudge, don't stop.
                truncations += 1
                if truncations > app.MAX_TRUNCATION_RETRIES:
                    return "max_tokens"
                messages.append(
                    {"role": "assistant", "content": display_text or "(cut off)"}
                )
                messages.append({"role": "user", "content": app.TRUNCATION_NUDGE})
                continue
            truncations = 0
            garbled = (
                ""
                if tool_calls
                else app._garbled_tool_call(
                    display_text if raw_data is not None else response_text,
                    raw_data is not None,
                )
            )
            if (
                profile.empty_responses is not None
                and not (display_text or tool_calls or garbled)
                and (raw_data or {}).get("stop_reason") != "pause_turn"
            ):
                if (
                    backends.is_refusal(raw_data)
                    or empty_nudges >= profile.empty_responses
                ):
                    return "empty_response"
                empty_nudges += 1
                # Keep the roles alternating: Bedrock rejects two user turns in a row.
                messages.append({"role": "assistant", "content": "(empty reply)"})
                messages.append(
                    {
                        "role": "user",
                        "content": "Your reply was empty. Send a tool call or a final answer.",
                    }
                )
                continue
            backends._append_assistant(messages, display_text, tool_calls, raw_data)
            if garbled:
                # A tool call the model meant to make but that couldn't run.
                garbled_nudges += 1
                if garbled_nudges > profile.malformed_calls:
                    return "malformed_tool_call"
                print(
                    f"{app.YELLOW}Unparseable tool call ({garbled}); asking for a resend.{app.RESET}"
                )
                messages.append(
                    {"role": "user", "content": app.GARBLED_NUDGE.format(why=garbled)}
                )
                continue
            if (
                not tool_calls
                and raw_data is not None
                and raw_data.get("stop_reason") == "pause_turn"
            ):
                continue  # a server-side tool loop paused; sending again resumes it
            if not tool_calls:
                if app._respond_schema() is None or app._STRUCTURED_RESULT:
                    if (
                        app._respond_schema() is None
                        and app._COMPLETION_GATE is not None
                        and not ui._subagent_depth()
                    ):
                        rejection = app._COMPLETION_GATE.check(app.workspace_root())
                        if rejection:
                            missing = app._COMPLETION_GATE.receipt["missing"]["tools"]
                            ui.print_system(
                                "Waiting for successful tool calls: "
                                + ", ".join(missing)
                            )
                            respond_nudges += 1
                            if respond_nudges > app.MAX_TRUNCATION_RETRIES:
                                return "requirements_unmet"
                            messages.append({"role": "user", "content": rejection})
                            continue
                    return "done"
                # A structured answer is required but the model just stopped.
                respond_nudges += 1
                if respond_nudges > app.MAX_TRUNCATION_RETRIES:
                    return "no_structured_output"
                messages.append({"role": "user", "content": app.RESPOND_NUDGE})
                continue
            results: list[tuple[backends.ToolCall, str]] = []
            stop = False
            parallel: dict[int, str] = {}
            # Respond-only mode applies to calls generated after it was announced;
            # calls already in this batch were requested with the full tool list.
            refusing = answer_only
            for i, tc in enumerate(tool_calls):
                ui.check_cancelled()
                refused = False
                if (
                    not refusing
                    and i not in parallel
                    and (group := app._parallel_task_group(tool_calls, i))
                ):
                    for g in group:
                        app.print_tool_action("task", tool_calls[g].input)
                    batch = [tool_calls[g] for g in group]
                    parallel.update(zip(group, app._run_tasks_concurrently(batch)))
                if refusing and tc.name != app.RESPOND_TOOL:
                    # Not offered this turn: a model may still copy an earlier call.
                    refused = True
                    result = (
                        f"error: {tc.name} is not available now. Only {app.RESPOND_TOOL} "
                        "is offered: give your final answer through it."
                    )
                    if app._TRACE is not None:
                        app._TRACE.record(
                            tc.name, tc.input, result, time.monotonic(), ui._agent_tag()
                        )
                elif tc.name == app.RESPOND_TOOL and len(tool_calls) != 1:
                    # The model has not seen this batch's results yet. A final answer
                    # must be generated on a subsequent turn, after observing them.
                    result = (
                        "error: call respond alone after reviewing the other tools' "
                        "results. An answer in the same batch would be speculative."
                    )
                    if app._TRACE is not None:
                        app._TRACE.record(
                            tc.name, tc.input, result, time.monotonic(), ui._agent_tag()
                        )
                elif i in parallel:
                    result = parallel[i]
                    if app._COMPLETION_GATE is not None and not ui._subagent_depth():
                        app._COMPLETION_GATE.observe(
                            tc.name,
                            app.normalize_tool_args(tc.name, tc.input),
                            result,
                            ui._agent_tag(),
                        )
                else:
                    app.print_tool_action(tc.name, tc.input)
                    # A tool that outlasts a moment (a search, a command, a page)
                    # shows the loader; a quick one draws nothing.
                    with app.thinking_spinner(
                        f"running {tc.name}", app.TOOL_SPINNER_DELAY
                    ):
                        result = app.run_tool(tc.name, tc.input)
                if refused:
                    refusals += 1
                    if refusals >= repeat_limit:
                        print(
                            f"{app.YELLOW}Stopping: {refusals} calls to tools that were "
                            f"not offered.{app.RESET}"
                        )
                        stop = True
                else:
                    last_tool_error, repeated_tool_error_count, stop = app._track_error(
                        result, last_tool_error, repeated_tool_error_count
                    )
                if refused:
                    pass  # counted above; not an identical-error or loop signal
                elif result.startswith("error:"):
                    # Same failing call again, even with other calls in between?
                    key = (
                        f"{tc.name}:{json.dumps(tc.input, sort_keys=True, default=str)}"
                    )
                    failed_calls[key] = failed_calls.get(key, 0) + 1
                    if failed_calls[key] >= repeat_limit:
                        print(
                            f"{app.YELLOW}Stopping: the same failing {tc.name} call "
                            f"was made {failed_calls[key]} times.{app.RESET}"
                        )
                        stop = True
                    elif failed_calls[key] >= app.REPEATED_CALL_HINT:
                        result += app.REPEATED_CALL_NOTE.format(n=failed_calls[key])
                elif tc.name != app.RESPOND_TOOL:
                    # Same successful call with the same result: the model is looping.
                    key = (
                        f"{tc.name}:{json.dumps(tc.input, sort_keys=True, default=str)}"
                    )
                    digest = hash(result)
                    previous, count = seen_results.get(key, (None, 0))
                    count = count + 1 if previous == digest else 1
                    seen_results[key] = (digest, count)
                    if count >= app.REPEATED_RESULT_HINT:
                        result += app.REPEATED_RESULT_NOTE.format(n=count)
                    if (
                        count >= (profile.repeated_calls or app.REPEATED_RESULT_FORCE)
                        and app._respond_schema() is not None
                        and (
                            app._COMPLETION_GATE is None
                            or app._COMPLETION_GATE.requirements_met()
                        )
                    ):
                        if not answer_only:
                            print(
                                f"{app.YELLOW}Same {tc.name} result {count} times: "
                                f"offering only {app.RESPOND_TOOL}.{app.RESET}"
                            )
                        answer_only = True
                        result += app.REPEATED_RESULT_FORCE_NOTE
                    elif profile.repeated_calls and count >= profile.repeated_calls:
                        ui.print_system(
                            f"Stopping after {count} identical {tc.name} results"
                        )
                        stop = True
                if (
                    backends.RUN is not None
                    and not ui._subagent_depth()
                    and not refused
                ):
                    backends.RUN.record(
                        tc.name, app.normalize_tool_args(tc.name, tc.input), result
                    )
                app.print_tool_result(result, tc.name)
                if app._PEERS is not None and not ui._agent_tag():
                    app._PEERS.observe(
                        "shared_note"
                        if tc.name in app._MEMORY_TOOL_NAMES
                        else "tool_result",
                        result,
                        tool=tc.name,
                    )
                results.append((tc, result))
                if stop:
                    break
            # Every tool call needs a result, or the next request is rejected.
            skipped_calls = [
                (tc, "skipped: stopped after repeated errors")
                for tc in tool_calls[len(results) :]
            ]
            results += skipped_calls
            if app._PEERS is not None and not ui._agent_tag():
                for tc, text in skipped_calls:
                    app._PEERS.observe("tool_result", text, tool=tc.name)
            # Messages that arrived during these calls join the last result as data.
            if (
                app._PEERS is not None
                and results
                and not ui._agent_tag()
                and (note := app._PEERS.inbox_note())
            ):
                last, text = results[-1]
                results[-1] = (last, text + note)
            backends._append_tool_results(messages, results)
            if stop:
                return "tool_errors"
            if app._STRUCTURED_RESULT and app._respond_schema() is not None:
                return "done"
    except (ui.UserCancelled, KeyboardInterrupt):
        # Tool calls left without results would make every later request fail.
        backends.repair_history(messages)
        if ui._agent_tag():
            print(f"{app.YELLOW}cancelled{app.RESET}")
            return "cancelled"
        print(f"\n{app.YELLOW}Cancelled — back to prompt.{app.RESET}\n")
        return "cancelled"
    finally:
        if not ui._agent_tag():  # the batch owner clears the shared cancel state
            ui._CANCEL_REQUESTED.clear()
            ui._LISTENER_STOP.set()
