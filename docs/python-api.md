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

Each run gets an empty conversation and temporary configuration/home directory.
It does not load workspace `.env`, `AGENTS.md`, saved conversations, MCP servers,
or ambient shared memory. Pass application instructions and optional
`SharedMemory` configuration explicitly. No model weights
are started or managed by this API. Existing CLI memory and MCP features remain
available through their existing interfaces.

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
