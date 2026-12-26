---
name: wrencode
description: Run bounded model tasks or embed agents with wrencode. Use when asked to use wrencode for a review, code change, structured result, custom tool, or workers connected to different model APIs.
---

# wrencode

wrencode runs the model/tool loop with explicit permissions and optional
completion checks. Use its CLI for one task; use `wrencode.api.Agent` for an
application that needs independent workers. This skill does not install a
provider, supply credentials, or authorize work beyond the user's request.

## Run a task

1. Check `wrencode --version` and `wrencode --help`. Use the intended project
   as the working directory. Check existing permission rules before relying on
   headless mode to restrict writes; saved allow rules still apply.
2. Use the user's configured provider and model. Environment overrides are
   `BACKEND`, `MODEL`, and the provider key, such as `ANTHROPIC_API_KEY`,
   `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `TINKER_API_KEY`. Keep secret values
   out of prompts, command arguments, output, and committed files. If required
   configuration is missing, request the missing setting instead of silently
   choosing another paid provider.
3. Give the worker a self-contained task: relevant files, desired result,
   authorized changes, and how completion will be checked. Bound the run:

   ```bash
   wrencode -p "Review the parser and cite concrete defects; do not edit files." \
     --max-turns 8 --output-format json
   ```

   `-p` starts fresh and does not save interactive conversation history. In
   headless mode, actions without an allow rule are declined rather than
   waiting for approval. `--yes` broadly auto-approves tools; do not add it just
   to get past a rejection. Use the existing authorized scope and narrow
   permission rules: `permissions.json` in the configuration directory
   (`~/.wrencode`, or `WRENCODE_CONFIG_DIR`) takes
   `{"projects": {"<resolved absolute project path>": {"allow": ["edit(cart.py)", "bash(python3 -m unittest -q)"]}}}`.
   A strict read-only worker should use the Python API's default `read`,
   `glob`, and `grep` tool set.
4. Inspect the process exit code and JSON `is_error`, `stop_reason`, and
   `result`. With `--json-schema schema.json`, read `structured_output` too.
   A valid answer schema or `is_error: false` proves neither correctness nor
   successful execution of every tool. Check the actual diff, tests, or other
   task evidence. Report unverified outcomes explicitly.

For an authorized editing task, `--verify "<project test command>"` runs the
check when the model finishes and feeds failures back for a bounded retry.
Choose a meaningful check; do not substitute a command that always exits zero.
The CLI's turn limit applies to each verification attempt. For a strict total
provider-call budget, use `Agent.run(max_model_calls=...)`.

## Embed workers

The Python API is available in the 0.4 release candidates. Use the installed
version's interface; install from a matching source tag when it is not on the
package index. `Agent` supports `openai`, `anthropic`, `openrouter`, `tinker`,
`ollama`, and `openai-compatible`. Configure one object per provider/model.

- Pass workspace, credentials and instructions explicitly. Workers do not
  load the project's `.env`, `AGENTS.md`, ambient MCP servers or memory.
- `api_base` is the full endpoint, such as
  `http://localhost:8000/v1/chat/completions`. The CLI's
  `OPENAI_COMPATIBLE_BASE_URL` instead takes the base ending in `/v1`.
- Bound `max_turns`, `max_model_calls`, and `timeout`. Use `Sampling` for
  temperature/output limits and `schema` for structured output.
- Enable only needed tools. Custom tool code is trusted application code,
  pinned outside the workspace, with explicit JSON inputs and outputs.
  Install the `custom-tools` or `strands` extra when using those interfaces.
- Use `CompletionGate` for required execution evidence and an application-owned
  validator. Monty execution is not proof that generated code works in CPython;
  use target-runtime verification when that is the deployment requirement.
- Separate processes isolate configuration, not OS permissions or tenants.
  Shared notes remain untrusted input. Use an appropriate execution boundary
  for untrusted code; do not treat a memory namespace as authorization.

Read only the guide needed for the task:
[CLI](https://github.com/almostly/wrencode/blob/main/docs/cli.md),
[Python API](https://github.com/almostly/wrencode/blob/main/docs/python-api.md),
[custom tools](https://github.com/almostly/wrencode/blob/main/docs/custom-tools.md),
[completion gates](https://github.com/almostly/wrencode/blob/main/docs/completion-gates.md),
[swarms](https://github.com/almostly/wrencode/blob/main/docs/swarm.md).
In a source checkout, prefer these files at the checked-out revision.
