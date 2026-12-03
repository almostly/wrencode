# Bounded Strands swarms

`SwarmTool` uses `strands.multiagent.Swarm` to coordinate independently configured
wrencode workers. Each member keeps its own provider, credentials, workspace,
tools and permissions. Install `wrencode[strands]` on Python 3.10 or later.
Add the `sandbox` extra when members use Monty's `python` tool.

## Configure a team

Create the workspaces and populate their input files first:

```python
import os
from pathlib import Path

from wrencode.api import Agent, SharedMemory
from wrencode.swarm import SwarmMember, SwarmTool

notes = SharedMemory("/srv/app-state/notes.db", namespace="review")
analyst = Agent(
    backend="openai",
    model=os.environ["ANALYST_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    workspace=Path("/srv/workspaces/analyst"),
    tools=("read", "memory_write"),
    memory=notes,
    allow=("memory(review:findings)",),
    instructions=(
        "Read report.txt, write findings to note findings using expected_revision=0, "
        "then hand off to reviewer. Report any conflict instead of overwriting it."
    ),
)
reviewer = Agent(
    backend="openrouter",
    model=os.environ["REVIEWER_MODEL"],
    api_key=os.environ["OPENROUTER_API_KEY"],
    workspace=Path("/srv/workspaces/reviewer"),
    tools=("read", "memory_read"),
    memory=notes,
    instructions="Read findings and report.txt. Verify the claims independently.",
)
team = SwarmTool(
    name="review_team",
    members=(
        SwarmMember("analyst", analyst, handoffs=("reviewer",)),
        SwarmMember("reviewer", reviewer),
    ),
    max_handoffs=1,
    max_node_runs=2,
    max_model_calls=12,
    node_max_turns=6,
    max_output_tokens=1024,
    timeout=120,
    node_timeout=60,
)
outcome = team.run("Review report.txt and verify the findings.")
print(outcome["status"], outcome["result"])
```

The first member starts. Workers finish each visit through a validated `respond`
call with `next_agent` and `message`. An empty destination finishes the task;
an allowed member name requests a handoff. The bridge invokes Strands' actual
`handoff_to_agent` tool and its scheduler runs the next worker. Each visit starts
a fresh wrencode conversation, with context supplied by the coordinator and
explicit shared notes. Swarm handoffs are sequential; applications can run
independent teams concurrently.

The application fixes membership and allowed routes. A model cannot supply
worker configuration, credentials or new handoff destinations. Members cannot
expose built-in `task` or nested swarm tools, which would bypass team accounting.
Any member may finish; a configured route does not require the model to take it.
If review is mandatory, the application must check the recorded handoff and
reviewer outcome before accepting a result.

For enforced review, set `SwarmMember(..., can_finish=False)` on the initial
member and `SwarmTool(..., required_members=("reviewer",))`. Add a
`CompletionGate` to each worker for required tool calls and shared notes.
See [completion gates and runtime verification](completion-gates.md).

## Structured messages

Set a member's `message_schema` when downstream code needs a typed result:

```python
reviewer_member = SwarmMember(
    "reviewer",
    reviewer,
    message_schema={
        "type": "object",
        "properties": {
            "status": {"enum": ["ready", "needs_changes"]},
            "reason": {"type": "string", "minLength": 1},
        },
        "required": ["status", "reason"],
        "additionalProperties": False,
    },
)
```

The model supplies an object in `respond.message`, not JSON inside a string.
The schema travels in the native tool definition and is also enforced through
the full completion-contract validator. Invalid messages cannot hand off or
finish. Existing tool, memory, answer-contract and runtime gates are preserved.
This works for intermediate members as well as the final reviewer. Member
message schemas must inline definitions: `$ref` and `$dynamicRef` are rejected
because nesting changes their reference root. Existing worker answer contracts
keep their original root and may use local references.

The coordinator transports the validated value as JSON text, and `outcome["result"]`
remains a string; use `json.loads` to consume typed final results. The structured
value is also retained in each worker's `structured_output.message`. Messages
without an explicit schema retain their existing plain-text behavior. Serialized
messages remain limited to 16,000 characters. Select schemas by the application's
task type, and include legitimate alternative outcomes instead of encoding a
case's expected answer.

## Expose the team as a tool

Register the same fixed team on a parent agent:

```python
dispatcher = Agent(
    backend="openai",
    model=os.environ["DISPATCHER_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    workspace=Path("/srv/workspaces/dispatcher"),
    tools=("review_team",),
    swarm_tools=(team,),
    allow=("swarm(review_team)",),
)
result = dispatcher.run("Use review_team to review report.txt.", max_model_calls=3)
```

The tool accepts only a task string in `prompt`. It requires `swarm(name)`
permission before any member starts; deny rules override allow rules. Its return
value includes status, final message, handoffs and worker summaries. Failed
teams return an `error:` observation. Repeated calls to this registered team
share its call, node, handoff and wall-clock budgets within one parent run.
The parent's own model-call limit is separate; sum the parent limit and each
registered team's limit when setting an application-wide allowance. Calling
`team.run(...)` directly starts a fresh allowance each time.

## Limits, cancellation and outcomes

`max_model_calls` counts provider requests made by the workers, including
compaction helpers. Reservations occur before requests and HTTP retries are
disabled. Every request is capped by `max_output_tokens`. A worker that dies
before returning accounting retains its full reserved allocation, so
`model_calls_charged` can exceed the number of requests actually sent.
These are harness limits, not a billing estimate: they do not bound input tokens,
provider-side reasoning charges or networking inside trusted custom tools.

`max_node_runs` bounds member visits; `max_handoffs` bounds accepted transfers.
`node_max_turns`, `node_timeout` and the overall `timeout` bound execution further.
Process cleanup may extend the deadline by up to three seconds. Pass a
`threading.Event` as `cancel` to stop an active team. The synchronous API can run
in a thread; async callers can use `await asyncio.to_thread(team.run, prompt)`
and signal the event when cancelling the caller task.

Direct calls return `status` (`completed`, `failed`, `budget_exhausted`, `timeout`
or `cancelled`; `gate_failed` when required review is missing), `result`, `runs`, `handoffs`, `model_calls_charged`, `duration_ms`
and the coordinator identity. Completed worker results include metadata tool
traces. Earlier results survive later failure; interrupted workers may not
return a trace. Failure does not roll back prior writes. A successful status
means execution completed, not that the findings are correct or that all tools
succeeded. Validate required actions and outputs independently.

## Shared notes and isolation

`SharedMemory` explicitly configures the existing local SQLite note store. Its
database and optional encryption key must be outside the worker workspace.
Reads and writes stay in the configured namespace; write permission uses
`memory(namespace:key)`. Use `expected_revision` for compare-and-swap updates
(`0` creates a new note). Conflicts return errors rather than overwriting the
winning revision. The bridge records the member name as write provenance.

Notes are marked as untrusted data and never supply permission grants. Namespace
selection is fixed by the caller, but namespaces are not tenant authorization.
For encrypted note contents, install `wrencode[encryption]` and pass
`SharedMemory(..., key_file="/run/secrets/notes.key")`; the file contains a
base64-encoded 32-byte key. Use fresh or explicitly migrated storage. Identifiers
and other metadata remain visible. Keys, access controls and storage lifecycle
remain application responsibilities.

Processes isolate Python configuration, **not OS users or tenants**. Approved
shell and custom tools run with the user's OS privileges. Use containers or
equivalent isolation for untrusted workloads. Native tool policies continue to
apply per member, even when a prior worker or shared note requests more access.
This adapter does not import the context-dependent vended swarm function as a
standalone custom tool.
