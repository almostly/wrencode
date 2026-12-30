# Code map

[Back to the README](../README.md)

Start with [`api.py`](../src/wrencode/api.py) when embedding wrencode, or
[`app.py`](../src/wrencode/app.py) for the terminal and headless tool loop.
`_`-prefixed modules are internal worker entry points.

| Area | Modules | Responsibility |
| --- | --- | --- |
| Entry points | `__init__.py`, `__main__.py` | Version and module launch |
| Sign-in and connections | `auth/`, `providers/responses.py` | OAuth, protected storage, named connections and ChatGPT plan requests |
| Agent loop | `runtime/loop.py`, `runtime/context.py`, `runtime/recovery.py` | Turn execution, run accounting and malformed tool calls |
| Built-in tools | `tools/filesystem.py`, `tools/shell.py`, `app.py` | File and shell operations, tool registry and dispatch |
| Provider adapters | `providers/`, `profiles.py` | Model catalog, message conversion, stream parsing and capability profiles |
| Application API | `api.py`, `_worker.py` | Immutable worker configuration and fresh-process runs |
| Model requests | `backends.py`, `transport.py`, `sampling.py`, `budgets.py` | Provider formats, HTTP policy, request settings and call limits |
| Terminal | `app.py`, `cli/commands.py`, `configure.py`, `ui.py` | Provider selection, editing, rendering and approval prompts |
| Execution policy | `permissions.py`, `processes.py` | Allow/deny rules, child environments and cleanup |
| Application tools | `custom_tools.py`, `_tool_worker.py` | Pinned Python/Strands tool contracts and invocation |
| External tools | `mcp.py`, `web.py`, `sandbox.py` | MCP, URL fetching and restricted Monty execution |
| Completion | `completion.py`, `verification.py`, `_verification_runner.py` | Required evidence, answer validation and target-runtime checks |
| Teams | `swarm.py`, `_strands_swarm.py` | Fixed worker teams, handoffs and shared budgets |
| Persistence | `history.py`, `memory.py`, `storage.py` | Conversation history, shared notes and encryption |
| Observations | `runtime/events.py`, `tracing.py`, `otel.py` | Live events, bounded traces and optional OpenTelemetry spans |
| Alternate workflows | `sdk.py`, `synthesize.py` | Claude Agent SDK integration and transcript synthesis |

## A worker run

`Agent.run()` starts `_worker.py` with explicit configuration over stdin.
The worker installs the requested tools and calls the headless loop in `app.py`.
`backends.py` formats model requests; permissions are checked when tools execute.
Custom functions run in `_tool_worker.py`, while completion requirements are
tracked by `completion.py` independently of optional trace output.

An accepted `respond` produces an `AgentResult`. Without a configured completion
validator, a successful result says the loop finished, not that the task is
correct. See [completion gates](completion-gates.md).

## Why separate files?

Transport, permission checks, storage and verification have different invariants
and can be tested independently. Keeping these boundaries visible is more useful
than merging modules to reduce the file count.

The main concentration of complexity is in `app.py`, `backends.py` and `ui.py`.
Future refactoring should extract cohesive responsibilities from those modules
while preserving the public API and worker protocols. Moving the same code into
subdirectories alone would not simplify the runtime.

Tests live in `tests/`. [Development](development.md) describes the checks used
for core, optional features, installed distributions and containers.
