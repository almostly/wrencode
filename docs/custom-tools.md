# Small application tools

A tool should do one job and return data another tool can use. The application
chooses the tools; the agent chooses calls and arguments within that set.
`CustomTool` supports plain Python functions and standalone Strands `@tool`
functions. Monty remains the `python` tool for model-written snippets.

Install `wrencode[custom-tools]` for plain functions, or `wrencode[strands]` for
the Strands adapter (Python 3.10+). Add `sandbox` to enable Monty:

```sh
pip install 'wrencode[strands,sandbox]'
```

## Write and register tools

Keep trusted tool source outside the agent's workspace. The repository's
[record_tools.py](../examples/record_tools.py) contains two pure tools:
`select_records` performs an exact field comparison, and `count_records` counts
the resulting records. Neither reads files, makes network calls or changes data.
For example, the second is:

```python
from strands import tool


@tool
def count_records(records: list[dict]) -> int:
    """Count the supplied records."""
    return len(records)
```

Registration extracts the description and input schema from the real Strands
decorator. Supply an explicit output schema:

```python
import os
from pathlib import Path

from wrencode.api import Agent
from wrencode.custom_tools import CustomTool

source = Path("/opt/myapp/tools/record_tools.py")
select = CustomTool.from_strands(
    source,
    "select_records",
    output_schema={"type": "array", "items": {"type": "object"}},
)
count = CustomTool.from_strands(
    source,
    "count_records",
    output_schema={"type": "integer", "minimum": 0},
)
agent = Agent(
    backend="openai",
    model=os.environ["MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    workspace=Path("/srv/agent-workspace"),
    tools=("read", "select_records", "count_records", "python"),
    custom_tools=(select, count),
    allow=("custom(select_records)", "custom(count_records)"),
)
result = agent.run(
    "Read records.json, select records where status equals failed, "
    "then count the selected records. Return the count.",
    schema={
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
    },
    trace="metadata",
)
```

Create and populate the workspace first. Tools must appear in both
`custom_tools` (registration) and `tools` (execution allowlist). Permission rules
use `custom(name)`; a matching deny overrides an allow. Without permission, a
headless call is declined before importing or invoking the tool source.
Registration via `from_strands` does import trusted source in a separate process
to inspect its metadata, so module-level code must also be trusted.

For an ordinary Python function, declare the whole contract yourself:

```python
count = CustomTool(
    name="count_records",
    source="/opt/myapp/tools/plain_records.py",
    function="count_records",
    description="Count the supplied records.",
    input_schema={
        "type": "object",
        "properties": {
            "records": {"type": "array", "items": {"type": "object"}, "maxItems": 1000}
        },
        "required": ["records"],
        "additionalProperties": False,
    },
    output_schema={"type": "integer", "minimum": 0},
    timeout=5,
)
```

The named function must be defined at module level and accept JSON-compatible
keyword arguments. Async functions are supported. Files are loaded as standalone
modules; package-relative imports are unsupported. Installed dependencies can
be imported normally. There is no workspace tool discovery, arbitrary module
name supplied by the model, or pickled function transport.

## Contracts and execution

Inputs and outputs are checked against JSON Schema Draft 2020-12 without type
coercion. Local references such as `#/$defs/Record` are supported; external
references and `$id` are rejected. `format` remains an annotation, not an access
policy. Use bounds, enums and explicit validation inside a tool where needed.

Each invocation starts a fresh process with a filtered environment, temporary
home and the agent workspace as its working directory. Provider credentials and
ambient secrets are not passed. Tool prints and exception details are suppressed.
The tool returns JSON, including scalars or arrays; a failure returns the loop's
`error:` result. Invalid output is not delivered as a successful observation.
The protocol caps output at 32,000 characters, and the harness's lower configured
output limit also applies. Oversized results fail instead of returning broken
JSON. Traces follow the normal off/metadata/content modes.

`timeout` defaults to 10 seconds, covers import and execution, and must be at
most 300 seconds. A timeout terminates the owned process group. Source bytes are
hashed when registered and checked again before import; changing the file means
creating a new registration. This does not pin imported dependencies.

These are trusted application functions running as the same OS user, **not
Monty snippets or an OS sandbox**. A `custom(name)` grant permits that function
for all schema-valid inputs. File, network, tenant and resource restrictions
must be implemented in the function and/or its container. The source must stay
outside the agent workspace; separate workers still need OS isolation when
running untrusted workloads. Background daemons and processes that detach from
the owned group are outside the process-cleanup guarantee.

## Strands and Monty boundaries

The adapter uses the installed Strands SDK's `@tool` metadata and calls the
underlying JSON-compatible function through its public callable interface.
It does not start a second Strands agent loop. Context-dependent tools, class
instances and vended tools requiring an agent, sandbox, state or interrupt
handler are unsupported. They need specific adapters that map those facilities
to wrencode; an import alone would not preserve their behavior or permissions.
The deprecated `strands-agents-tools` package is not used.

For multi-agent coordination, use the dedicated [swarm adapter](swarm.md).
It runs the real Strands coordinator with fixed wrencode workers; do not register
a context-dependent swarm function with `CustomTool.from_strands`.

Monty is available independently as `python` when `wrencode[sandbox]` is
installed and that tool is enabled. The agent can alternate custom tool calls
and Monty calculations. Custom functions are not automatically exposed as host
functions inside Monty.
