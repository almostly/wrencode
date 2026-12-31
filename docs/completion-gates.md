# Completion gates and runtime verification

An instruction to use a tool is not an execution guarantee. `CompletionGate`
rejects `respond` until the configured steps have succeeded in the current
worker. The rejection becomes a tool result, allowing recovery within the same
turn, provider-call and time budgets. Exhausting those budgets returns failure.

```python
from wrencode.completion import CompletionGate

gate = CompletionGate(
    required_tools=("read", "inspect_source", "python"),
    memory_reads=("analysis",),
)
# Pass completion_gate=gate to Agent alongside its tools/custom_tools/memory.
```

Required tools must be enabled. Only actual successful calls by the worker count;
failed calls, declined permissions, delegate activity and model claims do not.
`memory_reads` requires a successful read of an existing note with that exact key;
`memory_writes` requires a successful save of the exact key. Missing notes and
revision conflicts do not qualify. These requirements mean at least one successful
operation in this visit, not a guarantee of the latest revision at acceptance.
Tool completion does not prove that the calculation or interpretation was correct.

Malformed OpenAI-compatible native tool arguments discard the entire response
batch before any tool runs. The loop requests at most two corrected responses by
default. A [model profile](model-profiles.md) can adjust this shared
malformed-call retry allowance. Each request consumes the
normal turn and provider-call budgets. Discarded calls earn no completion credit,
and invalid tool-call history is never sent back to the provider.


Evidence tracking is independent of tracing and its truncation limits. The worker
returns `AgentResult.completion`, including `passed` and any missing steps. A
gated `Agent.run` requires a structured answer schema so plain text cannot bypass
the gate. Each run and each swarm visit starts with fresh evidence.

`answer_schema={...}` adds an application response contract. It validates the
entire `respond` argument object with JSON Schema Draft 2020-12, including
conditionals, local references and uniqueness constraints, before runtime tests
are attempted. Invalid answers receive feedback and consume the normal model-call
budget; they do not consume target-verification attempts. Install the
`custom-tools` or `strands` extra for this validator. External references and
`$id` are rejected, and schemas are limited to 32,000 characters.

For example, a contract can require an enum for task status and use `if`/`then`
to require a matching next action. This checks consistency with the declared
application policy; it cannot establish that the model's factual claims are true.

For application-specific evidence checks, register a pinned `CustomTool` as
`answer_validator`. It receives the entire `respond` argument object as the
keyword argument `answer`. Its result must contain exactly `passed` (a JSON
boolean) and `reason` (a string of at most 2,000 characters), regardless of the
tool's declared output schema. For example, an application can compare a proposed
record count with its independently maintained source of record:

```python
from wrencode.custom_tools import CustomTool

validator = CustomTool(
    name="check_answer",
    source="/opt/app/check_answer.py",
    function="check_answer",
    description="Compare the answer with application evidence",
    input_schema={"type": "object", "required": ["answer"]},
    output_schema={
        "type": "object",
        "properties": {"passed": {"type": "boolean"}, "reason": {"type": "string"}},
        "required": ["passed", "reason"],
        "additionalProperties": False,
    },
    timeout=5,
)
gate = CompletionGate(answer_validator=validator, validator_max_attempts=3)
```

The validator is application code, not a model-selected tool. Registering it on
the gate explicitly authorizes its execution; it need not appear in the agent's
`tools`, `custom_tools` or permission rules. Its source must be outside the worker
workspace and is hashed and checked using the same subprocess protocol as custom
tools. The subprocess filters provider credentials and has a per-call timeout;
it is not an operating-system sandbox. Do not execute candidate code in it.
Protect the validator, its dependencies and reference data from agent writes.

The check runs after the answer schema and required steps pass, before target
runtime verification. A false verdict, malformed output, exception, timeout or
changed source prevents acceptance. A true verdict cannot replace required calls
or runtime verification. `validator_max_attempts` is limited to 1–10 per worker
visit, including failures; the normal provider-call, turn and overall time budgets
still apply. Every acceptance attempt rechecks the answer. Rejection reasons are
sent to the model, so return concise corrective feedback without private reference
data. Internal exception diagnostics are suppressed.

`AgentResult.completion["answer_validation"]` records the verdict, reason,
attempt count, pinned validator source hash and hash of the checked answer
(SHA-256 of UTF-8 `json.dumps(answer, sort_keys=True, allow_nan=False)`). This
binds the receipt to that answer and validator source, not to mutable external
reference data. Validators in swarms receive the outer `next_agent`/`message`
object. Each visit gets a fresh attempt budget. Application validators establish
only what their checks actually test; arbitrary prose still requires an appropriate
independent evaluator.

For mandatory swarm review, set `can_finish=False` on members that must hand off
and `required_members=("reviewer",)` on the team. The coordinator checks actual
completed visits before returning success. It also checks each gated member's
completion receipt before allowing a handoff. A failed gate does not roll back
earlier writes.

## Verify in the target runtime

Monty is a restricted runtime with a subset of Python and its standard library.
Its behavior is not a guarantee of compatibility with CPython. Verify candidate
artifacts in the runtime they will use:

```python
import os
from wrencode.completion import CompletionGate
from wrencode.verification import PythonVerification

checks = PythonVerification(
    image=os.environ["VERIFICATION_IMAGE_DIGEST"],
    checks="/opt/app/checks/check_candidate.py",
    files=("solution.py",),
    python_version="3.12",
    timeout=20,
    max_attempts=3,
)
gate = CompletionGate(required_tools=("read", "write"), verification=checks)
```

`checks` is a trusted application-owned Python file outside the agent workspace.
For example, it can import `solution`, assert expected behavior and raise on a
failed check. Its bytes are hashed at configuration time and rechecked before
execution. The candidate cannot choose the image, tests, file list or invocation.
Do not grant agent write access to checks or the verification environment.

The image must already exist locally and be pinned as `sha256:<64 hex digits>`
or `repository@sha256:<64 hex digits>`; tags are rejected and images are never
pulled automatically. Supply an image containing the desired CPython version and
dependencies. A trusted runner checks the actual implementation and major/minor
version before running the checks. The default socket is
`unix:///var/run/docker.sock`; an explicit local Unix socket may be configured.
This feature requires a local Docker daemon and a POSIX host. There is no host
Python fallback if Docker, the image, the runtime or checks are unavailable.

Before each acceptance attempt, wrencode snapshots only the configured regular
files (maximum 16 files, 1 MB each), rejects symlinks, and mounts the snapshot and
trusted checks read-only. The container runs as UID/GID 65534, with no network,
all capabilities dropped, no new privileges, a read-only root, limited writable
temporary storage, 128 MB memory, 64 processes and one CPU. Provider credentials
are not forwarded. Use a trusted image without embedded secrets. Diagnostics are
bounded, and the owned container is removed on success, failure, timeout or
interruption. Cleanup failure prevents a successful receipt.

Checks must return normally with exit code zero; early exit is not a pass.
Failures reach the worker as rejected `respond` calls. At most `max_attempts`
checks run per worker visit. The worker deadline still bounds the visit; Docker
cleanup may add several seconds; the Agent API allows up to 15 seconds of graceful
cleanup for verification workers and parents hosting them. Tests that require unavailable services or
network access will fail rather than receive broader privileges.

The receipt binds the result to the image, expected CPython version, trusted
checks hash and each artifact's SHA-256. A changed candidate is checked afresh;
a file change during verification invalidates the result. Consume only artifacts
matching the receipt hashes, and prevent concurrent writers before deployment.
The gate does not deploy artifacts or promise that workspace files stay unchanged
after the result is returned.

This verifies behavior exercised by the trusted checks, not arbitrary correctness.
Candidate code and tests share an interpreter inside the container: a deliberately
malicious candidate may interfere with test machinery. Use external black-box
checks or a separate evaluation service when resisting oracle tampering is part
of the threat model. Container isolation also depends on the trusted daemon,
image and host; it is not a claim of multi-tenant isolation for the worker itself.

## Inspect verification before answering

Explicitly add `"verify_artifact"` to `Agent.tools` to let a worker run its fixed
verifier before composing an answer. The tool takes `{}`; model-supplied commands,
images, checks and other configuration are rejected. It requires a configured
`CompletionGate.verification` with `max_attempts >= 2`. The tool is absent by
default and unavailable inside delegated `task` calls. Independently configured
swarm members can opt in, with a fresh budget for each visit.

Preview and final checks share the same `max_attempts` budget, including failures.
Preview calls reserve the last attempt for the final gate: with three attempts,
at most two previews can run. Calls are serialized and attempts are charged
before execution. `respond` always checks the current artifact afresh, even after
a successful preview. A preview never establishes final completion; after the
shared budget is exhausted the worker cannot complete successfully. To require
a successful preview, also include `"verify_artifact"` in `required_tools`.

The tool result contains `phase="preview"`, the attempt number, remaining
attempts, `final_check_reserved=true` and the actual `verification` receipt. A
failed check returns the same JSON prefixed with `error:` and earns no tool
completion credit. Normal tool trace limits apply. `AgentResult.completion`
retains completed checks in `verification_history`, each with `phase`, `attempt`
and `verification`, including failed trials. Its top-level `verification` remains
the final acceptance check. Interrupted runs raise cancellation or timeout rather
than returning a successful receipt.

Applications should render verification claims from the returned completion
receipt, checking its artifact hashes against the artifacts they use. Text or JSON
written by the model is not a trusted receipt. A successful check establishes
only the properties exercised by the configured verifier.
