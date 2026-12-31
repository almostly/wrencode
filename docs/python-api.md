# Python workers

`wrencode.api.Agent` runs the headless loop in a fresh Python process for each
call. Separate objects can use different providers, keys, models, workspaces and
tool policies concurrently. Install the Python package; this API does not launch
the standalone release binary.

```python
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wrencode.api import Agent
from wrencode.sampling import Sampling

reader = Agent(
    backend="openai",
    model=os.environ["READER_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    workspace=Path("./reader-workspace"),
)
reviewer = Agent(
    backend="openrouter",
    model=os.environ["REVIEWER_MODEL"],
    api_key=os.environ["OPENROUTER_API_KEY"],
    workspace=Path("./reviewer-workspace"),
    instructions="Review the supplied evidence. State what remains uncertain.",
)

with ThreadPoolExecutor(max_workers=2) as pool:
    runs = [
        pool.submit(
            agent.run,
            "Read report.txt and summarize the findings.",
            sampling=Sampling(temperature=0.3, max_tokens=2048),
            max_turns=8,
            timeout=120,
            trace="metadata",
        )
        for agent in (reader, reviewer)
    ]
    for run in runs:
        result = run.result()
        print(result.backend, result.model, result.stop_reason, result.result)
```

Create the workspace directories and populate their inputs first. Model names
are explicit caller configuration. This API supports `openai`, `anthropic`,
`openrouter`, `tinker`, `ollama` and `openai-compatible`. Use the last option for
vLLM or llama.cpp servers that implement OpenAI-compatible native tool calling.
`api_base`, when supplied, is the **full endpoint**, for example
`http://localhost:8000/v1/chat/completions`. Remote endpoints require HTTPS;
provider credentials are sent only to that endpoint, with redirects rejected.
Protocol support does not guarantee that every model accepts every sampling
field or produces correct tool calls. The Tinker path uses the core HTTP client;
this API does not add the optional OpenAI SDK transport.

For organization-scoped Anthropic keys, pass
`anthropic_workspace_id=os.environ["ANTHROPIC_WORKSPACE_ID"]` explicitly to the
`Agent(backend="anthropic", ...)` constructor. The worker sends this value as
`anthropic-workspace-id`. Workspace-scoped keys can leave it empty. Ambient
workspace selection is not inherited, so separate workers can select different
workspaces without sharing mutable provider configuration.

Pass `Agent(profile="path/to/profile.toml", ...)` to select an explicit
[model profile](model-profiles.md). The path resolves at construction time.

Each run gets an empty conversation and temporary configuration/home directory.
It does not load workspace `.env`, `AGENTS.md`, saved conversations, MCP servers,
or ambient shared memory. Pass application instructions and optional
`SharedMemory` configuration explicitly. No model weights
are started or managed by this API. Existing CLI memory and MCP features remain
available through their existing interfaces.

## Live events

Use `Agent.stream` with the same keyword arguments as `Agent.run`. Iteration
starts a worker and yields `wrencode.api.RunEvent` instances. Progress is
available with tracing and OpenTelemetry disabled.

```python
from contextlib import closing

with closing(reader.stream("Read report.txt", max_turns=8)) as events:
    for event in events:
        if event.type == "tool.started":
            print("Calling", event.name)
        elif event.type == "tool.completed":
            print(event.name, event.status, event.duration)
        elif event.type == "verification.completed":
            print(event.name, event.passed)
        elif event.type == "run.completed":
            result = event.result
            print(result.stop_reason, result.result)
```

| Event | Fields |
| --- | --- |
| `run.started` | `name` gives the configured model |
| `model.started`, `model.completed` | `name` gives the requested model. Completion includes duration and optional `input_tokens`, `output_tokens`, `cost_usd` |
| `tool.started`, `tool.completed` | `name` and `agent` identify the tool and delegate. Completion adds duration and `status` |
| `verification.completed` | `name` gives the verification phase. `passed` and duration cover one runtime check |
| `run.completed` | `result` holds the full `AgentResult`, including failures. `status` gives its stop reason |

Durations are in seconds. Progress events omit prompts, arguments and results.
The final result may contain sensitive data, especially with `trace="content"`.
Parallel calls may interleave. Calls rejected before dispatch can produce a
completion without a start. A failed request may have no completion.

Consume events promptly as the pipe can fill and block the worker. The run
timeout remains active throughout. Closing the generator stops an active
worker. As with `run`, timeout, cancellation and startup exceptions propagate
to the caller. A run interrupted by an exception has no final event.

## Tools and results

The default tools are `read`, `glob` and `grep`, restricted to the workspace.
`tools=()` allows no ordinary tools. Supplying `schema={...}` adds `respond` for
a validated structured answer, available as `result.structured_output`.
Schemas use the same supported subset as `--json-schema` in the CLI.

Enable tools explicitly, and give writes or commands narrowly scoped permission
rules when needed:

```python
editor = Agent(
    backend="openai",
    model=os.environ["EDITOR_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    workspace=Path("./scratch"),
    tools=("read", "write"),
    allow=("write(result.json)",),
)
```

The allowlist is checked at execution, including invented or unadvertised tool
calls. Permission rules still apply; project deny rules win. Ambient
`WRENCODE_AUTO_APPROVE` and provider credentials are not inherited. Built-in
`task` delegation, when explicitly enabled, shares that worker's provider,
workspace, application instructions and policy; use separate `Agent` objects
for different providers. `max_turns` caps the top-level loop; built-in delegates
have their own turn limits. The worker timeout applies to the whole run.
`max_model_calls` optionally caps provider requests across the loop, delegates
and compaction helpers; when set, HTTP retries are disabled. The result reports
`model_calls_started`. This does not count networking inside custom tools.

`max_cost` is an optional positive USD threshold for one metered model with
known pricing and no fallback. The worker checks estimated cost before each
request. The last request can overshoot the threshold. Incomplete usage
prevents further requests. This excludes work billed outside the model loop,
including custom tools and separately configured agents.

`result.summary` contains `tool_calls`, `files_written`, `verification_attempts`
and `duration_seconds` for the headless run. File counts cover distinct write
and edit targets. Commands can make other changes.

Pass a `threading.Event` as `cancel` to stop an active run. Cancellation raises
`AgentCancelled` after process cleanup. Deadlines and cancellation may take up
to three additional seconds for graceful cleanup before forceful termination.
Workers with target-runtime verification (including registered teams) allow up
to 15 seconds for cleanup so their Docker-owned execution can be removed.

`AgentResult` reports the actual backend/model, answer, structured output,
usage where supplied, stop reason and tool trace. `is_error` describes whether
the loop completed successfully; it does not establish that the answer is
correct or that every requested action succeeded. Tool failures may be recovered
from within a successful run. Check outcomes independently. A deadline raises
`TimeoutError`; worker startup/protocol failure raises `AgentError` without
returning raw stderr.

Credentials travel over the worker's stdin, not command-line arguments or saved
configuration. The supplied API key is removed if echoed in returned text.
This is not general secret detection: other sensitive input can appear in the
answer or in content traces. No results or traces are saved automatically.

Separate processes prevent Python global configuration from leaking between
runs. They are **not tenant or operating-system isolation**: workers run as the
same OS user. Approved shell commands can access that user's files and network.
Use dedicated containers or equivalent isolation for untrusted execution, and
give concurrent writers separate workspaces unless sharing is intentional.

## Application tools

Use `custom_tools=(...)` to register small Python or Strands-decorated functions.
Enable their names in `tools` and grant explicit `custom(name)` permission rules.
See [custom tools](custom-tools.md) for examples, JSON contracts and execution limits.
For fixed teams with independent providers, shared notes and bounded handoffs,
see [Strands swarms](swarm.md).
To let independent workers find and message each other by name, give them a
`session=` and see [named sessions](peers.md).
Use [completion gates](completion-gates.md) when successful tool use, shared-note
exchange, application answer validators or target-runtime tests must be enforced
before accepting an answer.

## Sampling and traces

`Sampling(temperature=..., max_tokens=...)` overrides each agent model call.
Omitted values preserve existing backend defaults; OpenAI-format temperature
is 0.3, while Anthropic temperature is omitted unless explicitly set. Temperature
must be finite in 0–2, or 0–1 for Anthropic and Bedrock. Individual models may
impose narrower constraints. Compaction helpers retain their own sampling
settings. These controls do not promise deterministic output.

Trace modes:

- `off` (default): no tool trace is returned.
- `metadata`: tool name, subagent tag, completion sequence, duration and status.
  Arguments and results are excluded.
- `content`: also includes `arguments_json`, result text and a truncation flag.
  Each content field is capped at 16,000 characters; a truncated arguments field
  may not be valid JSON.

Traces contain completed tool observations, ordered by completion. `returned`
means the tool returned without an error/cancellation prefix, not that an effect
was independently verified. Rejected mixed-batch `respond` calls are recorded.
The trace holds at most 1,000 events and reports additional events in
`trace_dropped`. Interrupted calls and calls skipped after the loop stops may
have no event. Traces are not token trajectories: they do not supply sampled
token IDs, log probabilities or training masks.

The CLI exposes the same sampling controls and optional JSON trace for the
core agent loop. The Claude Agent SDK backend rejects these controls because
it owns a separate loop and tool policy:

```sh
wrencode -p 'Read report.txt and summarize it' --output-format json \
  --temperature 0.3 --max-output-tokens 2048 --max-turns 8 --trace metadata
```

For integrations that already call `app.run_headless`, keyword arguments
`sampling`, `trace`, `allowed_tools` and `instructions` are available. That
function still owns process-global state and must not run concurrently in one
interpreter. Use `Agent` for independent workers.

## OpenTelemetry

With `pip install 'wrencode[otel]'`, each `Agent.run` is emitted as
OpenTelemetry spans through your application's tracer provider, so any backend
that accepts OTLP receives them: MLflow, AWS X-Ray, Logfire, Jaeger or Langfuse.
wrencode installs only `opentelemetry-api`; configure the SDK and exporter
yourself. Spans follow the OpenTelemetry semantic conventions for generative AI:

- `invoke_agent wrencode`: the whole run, with total input and output tokens,
  stop reason, turn count and cost where the price is known. It nests under the
  caller's current span, so a span per task or test case groups its runs.
- `chat {model}`: one per model request, with response model, finish reasons,
  input, output and cache tokens, and cost.
- `execute_tool {name}`: one per completed tool call, with its status. Tool
  arguments and results are added only with `trace="content"`.
- A `verify {phase}` span reports whether each runtime check passed.

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider = TracerProvider()
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter())
)  # OTEL_EXPORTER_OTLP_* settings
trace.set_tracer_provider(provider)

with trace.get_tracer("my-app").start_as_current_span("case-42"):
    result = agent.run("Classify the advisory", schema=schema)
```

The isolated worker never exports anything. It records the times of its model
and tool calls and returns them with the result; the calling process creates
the spans. Exporter endpoints and credentials therefore stay out of the worker,
and the worker needs no network access beyond the model API. Telemetry is on
by default when `opentelemetry-api` is installed and does nothing without a
configured SDK; pass `telemetry=False` to turn it off for a run. A run that
times out or is cancelled still emits its `invoke_agent` span, marked as an
error. Model requests that fail before a response arrives have no `chat` span.
Responses without usage leave the run's token totals unset rather than zero.
A run keeps at most 2,000 `chat` and `execute_tool` spans; later ones are
counted in `wrencode.timeline_dropped`, and the run's token totals still
include them. A tool still running when a cancelled batch stops waiting for it
has no span.
The `wrencode` CLI does not emit spans.
