# CLI reference

[Back to the README](../README.md)

[Backends](#backends) · [Tools](#tools) · [Project instructions (AGENTS.md)](#project-instructions-agentsmd) · [Headless mode](#headless-mode) · [Permission rules](#permission-rules) · [Web access](#web-access) · [MCP servers](#mcp-servers) · [Context management](#context-management) · [Shared memory and persisted messages](#shared-memory-and-persisted-messages) · [Token usage and spend](#token-usage-and-spend) · [Synthesize](#synthesize) · [Slash Commands](#slash-commands) · [In the terminal](#in-the-terminal)

## Sign in and switch providers

See [sign-in and named connections](connections.md) for ChatGPT plan usage,
the [Claude Code handoff](connections.md#claude-code-and-claude-subscriptions), provider API keys, remote Ollama and separate account histories.
`wrencode -c NAME` selects a connection for one launch. Use `/connection NAME`
to switch during a session.

## Inspect a configuration

These commands never start the interactive chooser. Pass `--profile PATH` to
inspect a [JSON or TOML profile](model-profiles.md).

| Command | Output |
| --- | --- |
| `wrencode config show` | Selected backend, model, workspace, profile, context size, protocol and built-in tools as JSON. Works before setup, with `null` for backend-dependent fields. Credentials are omitted. An explicit Ollama connection includes its server root. |
| `wrencode tools` | Built-in tool descriptions after profile filtering. Works before setup and labels the backend as not configured. MCP servers and optional memory stores are left unloaded. Permissions still apply at execution time. |
| `wrencode models` | For Ollama and OpenAI-compatible servers, only server-reported model IDs, one per line; an empty, malformed or unavailable catalog leaves stdout empty, explains the failure on stderr and exits 1. Other backends list selectable IDs including the configured choice, possibly from cached or built-in defaults. |
| `wrencode doctor` | Workspace access, permission rules, Git status and provider diagnostics. Ollama and OpenAI-compatible checks distinguish unreachable, empty and missing-model catalogs and print next steps. Success requires an accessible workspace and a reported selected model (`name` also matches `name:latest`); OpenAI-compatible servers with no selected model pass only with exactly one reported model, matching startup. With several models, doctor exits 1, lists them and asks you to set `MODEL` to one of them. Keyed providers use the configuration credential probe where available. After an accepted key, an `Account balance` line says what the provider's account page reports, where reading it is free (OpenRouter, NanoGPT): the balance, none left, or a debt (for NanoGPT the USD balance, and the Nano balance when given). It is information only: it is not what a given model may spend, and the exit status does not depend on it. For other providers, or when the answer cannot be read, it says the balance was not checked. No model is called. |

Doctor reports the configured protocol and context window. It does not send
a generation request. A successful credential check cannot establish access
to a specific hosted model.

Before a backend is configured, `wrencode doctor` reports Wrencode and Python
versions, workspace access, active permission rules (ignoring untrusted project
allow rules), whether the workspace is a Git work tree, and whether `ollama` and
`claude` are on PATH. It makes no network calls, starts neither program and never
prompts. It reports that no backend is configured, prints one `Next step:` line,
and exits 1. `wrencode models` also exits 1 before setup, with the same next step
on stderr: run `wrencode` in a terminal to choose a backend, or set `BACKEND` and
its matching API key. `config show` and `tools` exit 0 without a backend.

Catalog diagnostics, picker warnings and startup messages display only the endpoint
scheme, hostname and validated port, never userinfo, paths, query strings or fragments.
Errors are summarized without echoing raw exception text or server response text.
Catalogs must contain a list of objects with nonempty, printable, single-line string
model IDs. Any malformed entry fails the whole catalog check: `models` exits 1
with empty stdout and a safe explanation on stderr. An empty valid list is instead
reported as "reported no models". HTTP 401/403 failures recommend checking the
configured API key; other HTTP errors recommend checking the server configuration,
not the network. Each catalog failure has one `Next step:` line.
For loopback Ollama addresses on ports other than 11434, check the tunnel or port
before starting a local server; port 11434 failures recommend `ollama serve`.

## Argument errors

Unknown Wrencode options and subcommands are rejected before configuration,
interactive setup or provider access. Errors identify the argument's position
and kind on stderr without echoing unknown words or any values, offer
a close spelling when available (for example, `Did you mean doctor?` for
`wrencode docter`), point to `wrencode --help` and exit 2. Bare words are not
top-level prompts; use `-p "prompt"` for headless mode. Subcommands still accept
their own positional arguments, including synthesis file and directory paths.
Existing synthesis paths whose names start with a dash remain valid inputs.

Top-level long value options accept `--flag=value`; this also preserves a leading
dash in the value. `-p -` reads piped stdin, as does `-p` without a prompt. Named
connections (`-c NAME` or `--connection=NAME`), provider login options and
synthesis options keep their existing command-specific behavior. Connection
selectors are removed before other values are bound, so `-p -c openai hi`
means a prompt of `hi` on the `openai` connection. Account-management commands
such as `login` do not accept a connection selector. `-o FILE` aliases
synthesis's `--out FILE`, and `--auto-approve` aliases `--yes`.
Synthesis also accepts `--out=FILE`; missing or empty output values are errors.
For output names starting with a dash, use `--out=-name` rather than a separate
value. A lone `--out -` still writes to a file literally named `-`.
Account commands (`login`, `logout`, `auth`, `connect`, `connections` and
`disconnect`) must go first, before their options; each has its own `--help`.
Inspection commands still accept valid options before the verb, for
example `--yes doctor`, `--profile x doctor` and `--configure tools`. Headless
options cannot be mixed with inspection or synthesis commands, and repeated
commands are errors.
`uninstall` aliases `--uninstall`. Either must be used alone: both remove the
entire saved configuration directory, including conversations. They first say
what is there and ask you to type `delete`; any other line, Enter alone
included, keeps everything. A settings folder that is itself a link is never
deleted. If a deletion fails, it says some files may already be gone and exits 1.
With no terminal to ask in, nothing is deleted and the exit status is 1.
Adding `--help` or `-h` shows help instead; any other accompanying argument
exits 2 before taking action.

## Backends

Set `OLLAMA_HOST` to the server root for Ollama on another machine. Use
HTTPS or a [loopback SSH forward](../evals/README.md#live-runs).
`BACKEND=ollama wrencode doctor` checks the catalog at that address.

### First run

With nothing configured, `wrencode` in a terminal opens a short menu:

| Choice | What it does |
|---|---|
| Use a local model (Ollama) | Lists the chat models your Ollama server really has, with their sizes, and saves the one you pick. The largest that fits in about half this computer's memory is preselected. With none, it shows `ollama pull llama3.2`; with no server, `ollama serve`. "Use another address" saves a different server as `ollama_host`; when `OLLAMA_HOST` is set it decides the server, so that choice is not offered. |
| Connect ChatGPT | Signs in with your browser if you have not yet, then uses your ChatGPT plan. Needs the `chatgpt` extra. |
| Open Claude Code | Runs the `claude` command, and returns to the menu when it exits. |
| Use an API key | Anthropic, OpenAI or OpenRouter. |
| More providers | Every backend in the table below. |

Each line says what is ready on this computer: installed Ollama models, a
stored ChatGPT sign-in, the `claude` command, a key already in the
environment. Finding that out asks only your Ollama server for its model
list; no key is read or sent. A choice that needs an optional package shows
the install command and returns to the menu.

A key is checked with its provider before anything is written. A rejected key
is asked for again and never saved, and a configuration you already had stays
as it was. A key that could not be checked, because the provider cannot be
reached or offers no check, is saved only if you answer yes; with no terminal
to ask on, it is not saved. The same check applies to `/configure` and
`/backend`.

The key that is checked is the key that is used, now and at the next start.
Choosing the key from the environment uses it from there: it is never written
to the file, and a key saved earlier in its place is removed. The prompt says
so first when that key is a different one.

`/model` changes the model and nothing else: never the provider, key, server
or workspace of the open session. It saves the new model as the default only
when a start from the saved file would give exactly this session. With
`BACKEND` set, or after another session has saved something else, it changes
the model for this session only and says so.

Settings are written one process at a time and replaced whole, so two open
sessions cannot leave a damaged file. If the file cannot be written, wrencode
says so and the old file stays as it was.

Changing provider drops what was saved for the old one: its key, workspace,
server address and model. One provider's key is never sent to another. A
prompt given with `-p` never opens this menu; with nothing configured it
stops with a message.

The model list comes from the provider. A long one, such as OpenRouter's,
starts as a few suggestions, the newest plain model of each well-known family,
with "Show all" one step further; there you can type part of a name to narrow
it. Safety classifiers such as guard and moderation models, and models the
provider says cannot call tools, are not suggested; they are still in the full
list. Only models the provider lists are offered or preselected. If a built-in
default is no longer in the provider's list, wrencode leaves it out and says
so, so that it can be reported.

Escape goes back one step, at the hidden key prompt and at the typed steps
too (workspace ID, custom model ID, name filter, Ollama address). At the top it leaves
without saving and prints how to start later. Colours follow the terminal, or dark when it does not say;
`/theme light` changes that.

The choice is saved to `~/.wrencode/config.json`. Use `/configure` inside
wrencode to change it. A saved key is stored with the provider it was entered
for (`api_key_for`) and is never sent to another one; a key saved by an older
version has no such mark and is used as before. If the file is there but
cannot be read, wrencode does not write over it: it says so and keeps the
change for the session only. The menu never appears when a configuration is saved,
when `BACKEND` is set, with `-c NAME`, or without a terminal: a script with
nothing configured gets an error that names `BACKEND`.
Set `BACKEND` (and the matching API key) in the environment to override the
saved choice, e.g. for CI.

|Backend       |Description                             |Availability          |
|--------------|----------------------------------------|----------------------|
|`anthropic`   |Claude via Anthropic API                |binary + source       |
|`claude-agent-sdk`|Claude Code's agent loop and tools via the Claude Agent SDK|source install, Python 3.10+|
|`chatgpt`     |ChatGPT plan via Responses API|`chatgpt` extra or new standalone build|
|`openai`      |GPT models via OpenAI API               |binary + source       |
|`openrouter`  |Any model via OpenRouter                |binary + source       |
|`tinker`      |Direct Tinker model/checkpoint inference |binary + source       |
|`nanogpt`     |Any model via NanoGPT                   |binary + source       |
|`ollama`      |Local models via a running `ollama serve`|binary + source     |
|`openai-compatible`|vLLM, llama.cpp, Hugging Face, any OpenAI-compatible server|binary + source|
|`bedrock`     |Any model via AWS Bedrock Converse (AWS credentials)|binary + source|
|`local`       |Local proxy via Anthropic-compatible API|binary + source       |
|`transformers`|HuggingFace Transformers (CPU/MPS/GPU)  |source install only   |
|`mlx`         |Apple Silicon via MLX                   |source install, macOS |

OpenRouter and Ollama use native tool calls by default, as do the OpenAI and
OpenAI-compatible backends. For a text-only OpenRouter or Ollama model that does
not support tool schemas, set `WRENCODE_NATIVE_TOOLS=0` to use the legacy XML
protocol. Native tool support is preferred for structured results and cooperating
agents.

For direct Tinker inference, use its own key and model ID:

```bash
export BACKEND=tinker
export MODEL=thinkingmachines/Inkling-2-Mini
# Set TINKER_API_KEY through your secret manager or shell.
wrencode -p 'Summarize this workspace'
```

This calls Tinker directly, with native tools and streaming. `MAX_TOKENS` maps to
Tinker's `max_completion_tokens`, including one-shot summaries. Optional
`TINKER_REASONING_EFFORT=low` controls model effort. Structured answers use
wrencode's validated `respond` tool; Tinker does not enforce JSON Schema output.
See the [chat API](https://tinker-docs.thinkingmachines.ai/inference/openai/chat-completions/).

The default endpoint is Tinker's sampling service. For approved production access,
set `TINKER_BASE_URL=https://inference.thinkingmachines.dev/prod/oai/api/v1` and
supply the corresponding inference model ID. Checkpoint paths are accepted as
custom model IDs. See [Tinker endpoint and model formats](https://tinker-docs.thinkingmachines.ai/inference/openai/overview/).
Credentials use verified transport; configure endpoint overrides only for trusted
services. The model picker has fallback IDs; authentication is checked on the
first inference request, without a speculative billable verification call.

The standalone binary does not bundle the heavy ML stack, so the local-weights
backends (`mlx`, `transformers`) are only offered when running from source.

The default local models are
[`deburky/gpt-oss-claude-code`](https://huggingface.co/deburky/gpt-oss-claude-code)
(transformers) and
[`deburky/gpt-oss-claude-mlx`](https://huggingface.co/deburky/gpt-oss-claude-mlx)
(MLX) — override either with `MODEL=...`.

### Claude Agent SDK

The `claude-agent-sdk` backend hands each prompt to the
[Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview), which
runs Claude Code's own agent loop, tools and subagents. WrenCode shows the
stream, asks before edits and commands, and prints the cost of each turn.
Install the extra, then pick the backend in `/configure`:

```bash
pip install 'wrencode[agent-sdk]'   # or: pip install claude-agent-sdk
```

It authenticates with `ANTHROPIC_API_KEY` and uses API billing. Subscription
logins are not used by this backend. Multi-workspace keys need
`ANTHROPIC_WORKSPACE_ID`. The conversation resumes per project across restarts;
`/clear` starts a new one. Your `~/.claude` hooks, plugins and MCP servers are
not loaded; project instructions come from `AGENTS.md` / `CLAUDE.md`.

To run several prompts in parallel, each as its own agent with a fresh
context, see [`examples/agent_sdk_swarm.py`](../examples/agent_sdk_swarm.py). It prints every answer and the
total cost.

### OpenAI-compatible servers

`openai-compatible` talks to any server that implements OpenAI chat completions,
using native tool calls. Point it at the server with `OPENAI_COMPATIBLE_BASE_URL`
(default `http://localhost:8000/v1`). If the server serves exactly one model,
WrenCode uses it; otherwise set `MODEL`.

```bash
# vLLM (tool calling needs these flags; pick the parser for your model)
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --enable-auto-tool-choice --tool-call-parser hermes
BACKEND=openai-compatible wrencode

# llama.cpp (--jinja enables tool calling)
llama-server -m qwen2.5-coder-7b-instruct-q4_k_m.gguf --jinja --port 8080
BACKEND=openai-compatible OPENAI_COMPATIBLE_BASE_URL=http://localhost:8080/v1 wrencode

# Hugging Face Inference Providers
BACKEND=openai-compatible OPENAI_COMPATIBLE_BASE_URL=https://router.huggingface.co/v1 \
  OPENAI_COMPATIBLE_API_KEY=$HF_TOKEN MODEL=Qwen/Qwen2.5-Coder-32B-Instruct wrencode
```

## Tools

The CLI offers these built-in tools:

- **read** - read a file with line numbers, or list a directory. `offset` is
  the number of the first line to read, counted from 1 like the numbers shown
- **write** - write content to a file
- **edit** - replace a unique string in a file. If the text only matches with
  its indentation shifted by a consistent amount (a common slip when quoting a
  method), the edit is applied with the replacement shifted to match; otherwise
  the error shows the closest lines in the file
- **glob** - find files by pattern, sorted by modification time
- **grep** - search files for a regex pattern using `rg` when available, falling back to `grep`
- **bash** - run a shell command with timeout and streaming output
- **fetch** - read a web page or URL as text, with approval (see Web access)
- **task** - delegate a self-contained subtask to a fresh subagent (its own context, same tools) that returns only its final result
- **python** - run a snippet of Python in a sandbox, with `pydantic-monty` installed (see below)

Built-in file tools resolve paths within the workspace by default. This is not an OS sandbox for shell commands.

### Subagents

The `task` tool runs a nested agent loop on a fresh message history, so the
parent's context only grows by the returned summary — useful for context-heavy
subtasks.

Task calls made in the same reply run in parallel, up to
`WRENCODE_MAX_PARALLEL_SUBAGENTS` at a time (default 4), on every backend
except the in-process `mlx` and `transformers` ones. Ask for it in the prompt,
for example "analyze each file in docs/ with its own subagent, in parallel".
Each subagent's output is tagged `[1]`, `[2]`, and so on; approval prompts
take turns and pause the other agents' output until you answer. Escape stops
the whole batch. Recursion is capped by `WRENCODE_MAX_SUBAGENT_DEPTH` (default 2), and
each subagent round is bounded. For autonomous subagent runs, enable
`--yes` / `WRENCODE_AUTO_APPROVE` so sub-tool calls don't block on confirmation.

### Python sandbox

With [pydantic-monty](https://github.com/pydantic/monty) installed, the agent gets
the optional `python` tool. It runs a snippet of model-written code in Monty, a
Python interpreter built as a sandbox: each call is a fresh interpreter with no
network, no shell, no environment variables, and a read-only view of the
workspace at `/workspace`, which is also the working directory, so
`open("foo.py")` works. wrencode's `read(path)`, `glob(pat)` and `grep(pat)` are
callable inside the snippet. Printed output and the value of a trailing
expression come back to the model; an exception comes back as its traceback.
Since the snippet can't change anything, it runs without an approval prompt;
changes still go through `write` and `edit`.

```bash
pip install 'wrencode[sandbox]'   # or: pip install pydantic-monty
```

Monty runs a subset of Python: no class inheritance, generators or third-party
packages, and a curated standard library (`json`, `re`, `math`, `datetime`,
`pathlib`, ...). `WRENCODE_SANDBOX_TIMEOUT` (default 30 seconds) and
`WRENCODE_SANDBOX_MEMORY_MB` (default 256) bound each run. The standalone binary
doesn't bundle Monty, so the tool is a source-install feature.

## Project instructions (AGENTS.md)

WrenCode reads [`AGENTS.md`](https://agents.md) files and adds them to the
system prompt, so conventions you've written for other agents apply here too.
It looks in `~/.wrencode/`, then in every directory from the git root down to
the workspace (outside a git repo, only the workspace). A directory without an
`AGENTS.md` falls back to `CLAUDE.md`. Files closer to the workspace come later
and take precedence. The total is capped at 32,000 characters, and the files
loaded are listed at startup.

## Headless mode

`-p` / `--print` runs a single prompt without the interactive UI, for scripts,
CI, and evals:

```bash
wrencode -p "Why is test_parse failing?"
git diff | wrencode -p "Review this diff"             # prompt from stdin
wrencode --yes -p "Fix the lint errors" --max-turns 20
wrencode -p "List the TODOs" --output-format json | jq -r .result
wrencode --yes -p "Make the tests pass" --verify "python3 -m unittest -q"
```

- stdout carries only the final answer (or one JSON object with
  `--output-format json`: `result`, `is_error`, `stop_reason`, `num_turns`,
  `backend`, `model`); progress and tool output go to stderr.
- Each run starts from a fresh history and doesn't touch the saved one.
- Without `--yes`, writes and shell commands are declined (the model is told
  why) instead of waiting for approval. Read-only tools always work.
- The exit code is `0` when the agent finishes, `1` if it errors, hits
  `--max-turns`, or stops on repeated tool errors, and `2` for bad arguments.
- `--verify CMD` checks the agent's claim of being done: WrenCode runs `CMD`
  in the workspace when the agent finishes, and if it fails, sends the output
  back and lets the agent continue (up to 3 attempts in all). The result says
  `verified: true/false`, and a final failure exits `1` with
  `stop_reason: "verify_failed"`. The built-in loop shares `--max-turns` across
  attempts. The optional Claude Agent SDK applies its own limit per attempt.

### Require evidence and limit spending

```bash
wrencode -p "Fix the failing tests" --require-tool read --require-tool edit \
  --verify "python3 -m unittest -q" --max-turns 20 --max-cost 0.50
```

Configure [permission rules](#permission-rules) for the intended edits first.
Each required tool must succeed at least once in the top-level run. A denied
call, a delegate's action or a written claim earns no credit. Evidence survives
verification retries. An unavailable tool fails setup. Plain replies get up to
two reminders before `requirements_unmet`. Structured answers use the same
evidence in the `respond` gate. The optional Claude Agent SDK owns its own loop
and does not support these evidence or cost flags.

`--verify` executes the supplied shell command directly, even without `--yes`.
Use a trusted check in a workspace where you can safely execute the project.
The check runs only after the tool requirements pass.

`--max-cost` stops new model requests when estimated USD spend reaches the
threshold. **The final request can overshoot.** It uses reported usage and
[configured rates](#token-usage-and-spend), disables HTTP retries and serializes
delegates. Unknown pricing or an active fallback model fails setup. Missing
usage blocks the next call, except after a prompt the provider rejects as too
long with an HTTP 400, 413 or 422, which is compacted and retried once. The threshold covers model requests including
compaction and delegates within the run. External tool charges are excluded.
A capped run starts only with a price that can be trusted. `WRENCODE_PRICE`,
when set, is that price. Otherwise, for OpenRouter and NanoGPT, the model's
price is read from the provider's public price list at the start of every
capped run, without a key, and held for the whole run; a price saved earlier
or a similar name in the built-in table is not used. Where the list gives
several rates for a model, the highest is used, so the limit stops early and
never late. If the list does not give exactly one usable price for the model,
or the provider is reached at another address, the run does not start: the
error names the model and the reason, and `WRENCODE_PRICE` sets a price.

The text summary goes to stderr. JSON adds a `summary` with elapsed seconds,
top-level tool calls excluding `respond`, distinct successful write/edit targets
and verification attempts. Shell edits are outside the file count.
`completion` lists required and successful tools, while `verified` reports the
command outcome. Check `is_error` or the process exit code for overall success.

Use `--output-format jsonl` for one flushed [event](python-api.md) per line.
The final `run.completed` event carries the ordinary JSON response in `result`.
Progress events omit tool arguments and results. The final response may
contain sensitive data, particularly when `--trace content` is enabled.

### Structured output

`--json-schema` makes the answer a JSON value that matches a schema, given as
a file or inline:

```bash
wrencode -p "Review this repo for bugs" --json-schema bugs.schema.json
wrencode -p "Is the build green?" --json-schema '{"type": "object", "properties": {"green": {"type": "boolean"}}, "required": ["green"]}'
```

The agent gets a `respond` tool whose arguments are your schema, and the run
ends when it calls `respond` with a valid answer. If the answer doesn't match,
the validation errors go back to the model so it can fix them; if it never
calls `respond`, the run fails with `stop_reason: "no_structured_output"`.
stdout is the JSON value (or, with `--output-format json`, the usual object
with a `structured_output` field). Validation is built in and covers the
common keywords: `type`, `enum`, `const`, `properties`, `required`,
`additionalProperties`, `items`, length and numeric bounds, `pattern`, and
`anyOf`/`oneOf`/`allOf`.

## Permission rules

Rules decide what runs without asking and what never runs. A rule is
`tool(pattern)`: the tool is `bash`, `edit`, `write`, `mcp` or `fetch`; the
pattern is matched against the command, the workspace-relative path, the
`server:tool` or the URL's host and path, `*` matches anything and a trailing
`:*` means "starts with" (whole words of a command):

```
bash(npm test)      exactly that command        edit(src/*)     any file under src/
bash(git *)         any git command             write(.env)     that file
bash(pytest:*)      pytest with any arguments   mcp(github:*)   any tool of that server
fetch(docs.python.org/*)   any page on that host
```

A bash rule is held against every command of a command line: `git status &&
curl x | sh` is three commands, so `bash(git *)` does not allow it, while
`bash(git push:*)` denies `git fetch; git push` as a whole. A line that
substitutes a command's output (`$(...)`, backticks) is only allowed by a rule
spelling it out exactly, or by `bash(*)`.

Deny rules win over allow rules, over `a` and over `--yes`. Allow rules are the
way to stop answering prompts for the things you always say yes to, in headless
runs too: a run with `bash(pytest:*)` allowed can test without `--yes` opening
everything else.

Rules live in two files. `~/.wrencode/permissions.json` is yours: its `allow`
and `deny` apply everywhere, and under `projects` it keeps your rules for one
project, which is where `s` at a prompt saves. `.wrencode/permissions.json` in
the project can be committed and shared, and that is also why its allow rules
only take effect after you have seen them: at startup wrencode shows a
project's allow rules once and asks; if the file changes, it asks again; adding
a rule to it yourself does not accept the others. Its deny rules apply
regardless.

Both files are JSON. Your own file holds rules for everywhere at the top level
and rules for one project under `projects`, keyed by the project's resolved
absolute path (what `pwd -P` prints in the directory wrencode runs in):

```json
{
  "allow": ["bash(git status)"],
  "deny": ["write(.env)"],
  "projects": {
    "/home/me/shop": {
      "allow": ["edit(cart.py)", "bash(python3 -m unittest -q)"],
      "deny": []
    }
  }
}
```

The project's shared `.wrencode/permissions.json` has only the top-level
`allow` and `deny` lists. A script or another agent preparing a headless run
can write your file directly; there is no command-line flag for adding a rule.
Set `WRENCODE_CONFIG_DIR` to keep the file somewhere other than `~/.wrencode`.
With the rules above, `wrencode -p "..." --verify "python3 -m unittest -q"` in
`/home/me/shop` can edit `cart.py` and run that one command, and every other
write or command is still declined.

`/permissions` lists the rules in effect; `/permissions allow bash(git *)` and
`/permissions deny write(.env)` add one for this project (`--user` for every
project, `--project` to the shared file); `/permissions forget <rule>` removes
it. Pressing `s` at a prompt saves the rule offered there: the command's first
two words as a prefix (a line of several commands, spelled out), or the edited
file's directory.

## Web access

Two ways to the web, like Claude Code's:

- **`fetch(url)`**, a tool on every backend. It gets the page, reduces HTML to
  its text with headings, lists, code and link targets kept, passes JSON and
  plain text through, and summarizes anything else. Long pages come back in
  pieces through `offset`. Fetching sends the URL to its server, so it asks for
  approval like a command, showing the host, path and query; rules such as
  `fetch(docs.python.org/*)` apply. A redirect is followed on the same host;
  one to another host is reported and fetched as its own, approved, call.
  Addresses inside your network (loopback, private ranges, link-local and the
  cloud metadata service) are refused unless `WRENCODE_FETCH_LOCAL=1`.
  `WRENCODE_FETCH_MAX_CHARS` (40,000) and `WRENCODE_FETCH_MAX_BYTES` (4 MB)
  bound a page, compressed or not.
- **Web search** on the Anthropic backend, through Anthropic's server-side
  search tool. Claude searches and reads results on Anthropic's side; the
  transcript shows each search and its results under it, and each search is
  billed at $10 per 1,000 on top of tokens, counted in the usage line, `/usage`
  and the headless result. `WRENCODE_WEB_SEARCH=0` turns it off. Other backends
  have no search unless an MCP server provides one.

## MCP servers

Tools from [Model Context Protocol](https://modelcontextprotocol.io) servers
join the tool list. Declare them in `.wrencode/mcp.json` in the project (Claude
Code's `.mcp.json` is read too, same format) or `~/.wrencode/mcp.json`:

```json
{"mcpServers": {
  "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
             "env": {"GITHUB_TOKEN": "..."}},
  "docs":   {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
}}
```

A `command` entry runs as a subprocess spoken to over stdio; a `url` entry is
Streamable HTTP. Each server's tools are offered to the model as
`mcp__<server>__<tool>`; permission rules such as `mcp(github:*)` apply to
every call, and a call asks for approval unless the server marks the tool
read-only. `/mcp` lists the servers, their tools and any connection error;
`/mcp reload` re-reads the files and reconnects.

A server's command is looked up on your PATH, it gets your environment without
the backend API keys and `WRENCODE_*` settings (its own `env` can pass
anything), and an HTTP server's headers are sent only to the URL configured,
never across a redirect. A project's servers run on your machine, so, like its
permission rules, they are shown in full once at startup and start only after
you accept them; a change to the file asks again, and their `env` cannot set
loader variables such as `LD_PRELOAD`, `NODE_OPTIONS` or `PYTHONPATH`.
`WRENCODE_MCP_TIMEOUT` (default 120s) bounds a tool call and
`WRENCODE_MCP_CONNECT_TIMEOUT` (default 20s) a connection.

## Context management

Long sessions are compacted automatically. Before each model call WrenCode
estimates the prompt size (about 4 characters per token), and once it passes
`WRENCODE_COMPACT_AT` (default 75%) of `WRENCODE_CONTEXT_TOKENS` (default
128,000) it has the model summarize the older messages: the request, files
touched, commands and results, decisions, and what's left to do. The most recent
messages, about a quarter of the window, are kept verbatim, along with the
user's latest request, so it works mid-task, between tool calls. If a request still
fails with a context-length error, WrenCode compacts and retries once.

Set `WRENCODE_CONTEXT_TOKENS` to your model's window, especially for local
models with small ones. `/compact` summarizes on demand.

## Shared memory and persisted messages

Independent wrencode processes can share bounded SQLite notes with revisions,
writer provenance and optional embedding search. Set `WRENCODE_MEMORY_DB` and
`WRENCODE_MEMORY_NAMESPACE` to enable the `memory_read`, `memory_search` and
`memory_write` tools. Writes require approval; for example, a user permission
rule `memory(example-project:*)` allows notes in that namespace. Stored notes
remain untrusted tool output. Namespaces separate application queries; separate
storage and OS identities are needed for mutually untrusted workloads.

For authenticated encryption of persisted messages and note contents, install
`wrencode[encryption]` and configure `WRENCODE_STORAGE_KEY_FILE` with a separately
stored key. Encrypted mode requires fresh or explicitly migrated storage; existing plaintext
data is not automatically converted. See
[storage configuration](storage.md) for key creation, search behavior and
limits, and [container deployment](container.md) for local or hosted model
services. The Agent SDK backend owns its tool loop and does not expose these
shared-memory tools. Its independently stored transcripts are not covered by
wrencode storage encryption; neither are terminal output or provider retention.

## Token usage and spend

After each turn wrencode prints one dim line with what the backend reported:

```
↑ 1.6k  ↓ 108  42 tok/s ↗  ▰▱▱▱▱▱▱▱▱▱ 1%  $0.0042 · total $0.21
```

Up is the turn's input tokens, down its output, then the speed: output tokens
per second over the turn's requests, with an arrow against the previous turn
(`↗` at least a tenth faster, `↘` a tenth slower, `→` about the same). The rate is measured over the whole request, so the network and the wait
for the first token are in it; a drop usually means the provider is busy. The
meter is the context fill: the size of the latest request against the model's
window, which is what the next turn starts from and what auto-compaction watches.
It turns yellow at the compaction threshold. Then the turn's cost and, after the
first turn, the session total. The terminal tab title shows the context fill, the
session totals, the spend and the speed. `/usage` prints the full numbers:

```
             input  cached written  output calls      cost
this turn     1.6k    1.6k      54     108     1   $0.0042
session       4.7k    3.9k    1.6k     236     3    $0.213
context: 1.6k of 128k (1%); input = uncached + cached (read) + written
price: $2/$10 per MTok (cache read $0.20, write $2.50; built-in)
speed: 42 tok/s this turn (↗ from 36 tok/s last turn); 39 tok/s this session; output tokens over the request's wall time
```

While you type, a dim line under the prompt estimates what sending the message
will cost in input tokens: the context the model already holds (at the cache-read
rate for the part it served from the cache last time), its last reply, and your
text at about four characters per token. Output can't be known ahead, so it isn't
counted.

```
❯ fix the bug in the parser
  ≈ $0.0031 input
```

**Where the prices come from.** Each call is priced at the four rates in effect
for the model: input, output, cache read and cache write, in USD per million
tokens. Anthropic's Models API lists models but not prices, so Claude models (and
the OpenAI, Amazon Nova and Bedrock ids wrencode knows) come from a built-in
table, checked October 2026; `/usage` says `built-in` and the startup line shows
the rate. OpenRouter and NanoGPT list prices in their model catalogs, and
`/configure` saves those to `~/.wrencode/prices.json` when it fetches the model
list, keyed `backend/model id`; you can add your own entries there as
`[input, output, cache_read, cache_write]`. `WRENCODE_PRICE=input,output[,cache_read[,cache_write]]`
overrides everything for the current model (`WRENCODE_PRICE=0,0` marks a local
model free). Without a known price nothing is shown, `/usage` prints `$?` and how
to set one, and no estimate appears while typing. Claude Haiku 5.5's higher rate
card above 100K-token prompts is applied per call. The model picker in
`/configure` and `/model` shows the price beside each model it knows.

Headless runs print the line to stderr and add a `usage` object to the
`--output-format json` result, with `cost_usd` when every call had a known
price and `output_tokens_per_second` for the run. Set `WRENCODE_SHOW_USAGE=0` to turn the line and the typing estimate off.
Backends that report no usage (local models, the local proxy) print nothing.

## Synthesize

`wrencode synthesize` fuses several agent chat transcripts into one document: a
semantic git-merge for conversations. Each transcript is normalized to user and
assistant turns, the model extracts its decisions, problems solved, files touched
and open questions, and those fact sets are then reconciled across chats. Every
claim cites the chat it came from: the first eight characters of the file name,
or more when two names would clash, so ids are unique within a run.

```bash
wrencode synthesize                          # pick from this project's Claude Code history
wrencode synthesize a.jsonl b.jsonl          # fuse these transcripts
wrencode synthesize ~/.claude/projects/-home-me-app --all   # a whole directory, no picker
wrencode synthesize diff a.jsonl b.jsonl     # only where the chats diverge
wrencode synthesize log --out DECISIONS.md   # a decision timeline, written to a file
```

Three modes, chosen only by a word directly after `synthesize` (before options):

- **merge** (default) — `Reinforced decisions` that two or more chats agree on,
  `Unique contributions`, `⚠ Conflicts` where chats contradict each other (a
  later chat that overrode an earlier one is marked resolved), and
  `Open questions`.
- **diff** — only the divergences: conflicts and what appears in just one chat,
  like `git diff`.
- **log** — one chronological timeline of decisions, oldest first, noting where
  a later chat supersedes an earlier one, and ending with the net state.

`wrencode synthesize --all log` treats `log` as an input path, not a mode.
Missing inputs are reported by position (for example, `skip path 1: not found`)
without repeating the supplied path. File errors report the operating-system
reason without filenames.

Inputs can be files, directories (every `*.jsonl` inside, newest first), or
nothing, which lists this project's Claude Code transcripts from
`~/.claude/projects/`. With a directory or no paths, an interactive picker lets
you choose: `↑`/`↓` move, space toggles, `a` selects all, Enter confirms, Esc
cancels. `--all` skips the picker. Transcripts are recognized in three formats:
Claude Code JSONL (tool calls, tool results and thinking are dropped), generic
JSONL message logs (Codex/OpenAI style), and a JSON list of messages or a
`{"messages": [...]}` object. Anything else is read as one block of text.

The synthesis uses the configured backend at temperature 0; local models are
loaded on demand. A transcript longer than the model's context window
(`WRENCODE_CONTEXT_TOKENS`) is sent with its start and, mostly, its end, since the
latest decisions override earlier ones. A chat whose extraction doesn't come back
as JSON is reported and contributes nothing. With a single transcript the result
degrades to a structured summary.

## Slash Commands

|Command       |Description                                   |
|--------------|----------------------------------------------|
|`/help`       |Show available commands                       |
|`/model`      |Switch model, or `/model <id>` to set it directly|
|`/backend`, `/configure`|Switch backend, model and API key   |
|`/new`, `/clear` or `/c`|Start a new conversation; the current one is kept|
|`/sessions`   |List this project's conversations|
|`/resume [id]`|Continue an earlier session: a picker, or by id|
|`/search <text>`|Find past sessions by their words, then `/resume` one|
|`/sync`       |Copy this project's history to the mirror now (Postgres history)|
|`/usage`      |Token usage and spend for this turn and the session, and the price in effect|
|`/permissions`|Rules that allow or deny actions without asking: list, `allow`, `deny`, `forget`|
|`/mcp`        |MCP servers and their tools; `/mcp reload` reconnects|
|`/compact`    |Summarize history to reduce context          |
|`/quit`, `/q` or `/exit`|Quit                                |

Type `/` to see matching commands: ↑↓ pick, Tab completes, Enter runs.

## In the terminal

What a session looks like, and the keys that drive it.

- **Who is speaking.** Your line keeps the `❯` prompt. The model's reply opens
  with a cyan dot; a tool call opens with a green dot, and what it returned
  hangs under it after `⎿`: one line when that says it all (`ok`, `3 lines
  read`, an error), a short excerpt otherwise. Code the model quotes is drawn
  in its own tint with a gutter.
- **Approvals.** Before a write, edit or shell command runs, you see exactly
  what it does: a unified diff of the file with a few lines of context, red
  and green, headed by the file and line; then one question, `Apply to
  app.py?  Enter yes · a always · s allow bash(npm test:*) · n no`. `a`
  stops asking for the rest of the session, `s` saves a rule so this kind of
  action never asks again, `n` asks what to do differently.
- **Waiting.** The spinner says what is happening (`thinking`, `running
  grep`, `running bash`), how long it has been, and that Escape cancels the
  turn; a tool that finishes within half a second shows nothing, and a prompt
  takes the spinner off the line while it waits for you. On the
  Anthropic and OpenAI-style backends the reply then streams in as the model
  writes it, rendered line by line; Escape stops it mid-sentence. The usage
  line still counts the whole request. `WRENCODE_STREAM=0` waits for whole
  replies instead; headless runs and Bedrock always do.
- **The prompt.** `←` `→` move, `Home`/`End` or `Ctrl-A`/`Ctrl-E` jump,
  `Ctrl-W` deletes the word before the cursor, `Ctrl-U` to the start of the
  line, `Ctrl-K` to the end, `↑`/`↓` walk the input history. A message can
  span lines: end a line with `\` and press Enter, press `Alt-Enter`, or
  paste text with line breaks (they are kept). `↑`/`↓` then move between the
  lines, and Enter sends the whole message. While you type, a dim line
  estimates the input cost of sending it.
- **Pickers.** Models and sessions are picked with `↑`/`↓` and Enter; Escape
  cancels, a number jumps. Without a terminal they fall back to a numbered
  prompt.
- **Errors.** A failed request is reported as a sentence and a next step
  (`The API key was rejected. Run /configure to enter a new one.`), with the
  raw message under it; `WRENCODE_DEBUG=1` prints it in full.
- **Colors.** wrencode draws in [Baseline](https://github.com/xRiskLab/vscode-themes),
  dark or light to match the terminal's background: prose in the editor text
  color, code the way the editor colors it (identifiers blue, keywords red,
  strings, calls and attributes orange, constants magenta, comments muted), the
  accent blue on the assistant's dot, the prompt and the banner. The background
  is read from `COLORFGBG` or asked of the terminal itself (most answer); when
  neither says, wrencode uses dark without asking, and `/theme light|dark|auto`
  changes and saves it. Colors are 24-bit where the terminal takes them (`COLORTERM`, or iTerm2,
  WezTerm, Ghostty and VS Code's terminal) and the nearest of 256 elsewhere;
  `WRENCODE_TRUECOLOR=1|0` overrides. `WRENCODE_THEME=light` or `dark` forces one, `ansi` draws with the terminal's
  own colors instead, and a [Zed](https://zed.dev) theme file
  (`~/.config/zed/themes/mine.json#Mine Light`) replaces the palette with its
  own.
## History

Conversations are kept per project. Starting wrencode in a folder continues
that folder's latest conversation and never another folder's. A named
connection, and each ChatGPT registration, has its own conversations within
the project as well.

`/new` starts a conversation and keeps the previous one; a conversation is
written with its first message, so starting wrencode and leaving saves nothing. `/sessions` lists
this project's conversations, `/resume <id>` continues one, and
`/search <text>` finds the ones that contain every word given. None of this
needs an extra: each conversation is one file under
`~/.wrencode/sessions/<project>/`, where `<project>` is a hash of the folder
and connection and `workspace.json` beside the files names it. Session numbers
count per project.

Two wrencode sessions can be open in one project. If both would write the same
conversation, the second to save says so and continues as a new session, so
neither one's messages are replaced.

Earlier versions kept one conversation for every project in
`~/.wrencode/history.json` (and one per named connection under
`~/.wrencode/history/`). Those files are left where they are and are no longer
loaded on their own, because doing so would carry one project's conversation
into another. When one exists, wrencode says so at startup and in `/sessions`,
and `/resume legacy` copies it into a new session of the current project.

`WRENCODE_HISTORY_FILE=path` keeps the earlier behaviour for a run: one
conversation in that file, whatever the folder, with no sessions or search.

### Postgres history

With `pip install 'wrencode[history]'` conversations go to Postgres instead,
which adds full-text search and mirroring. The commands are the same.

- **Embedded PGlite** (the default): Postgres compiled to WebAssembly, run by Node.js
  with a persistent data directory under `~/.wrencode/pglite`. The first launch runs
  `npm install` there for the pinned `@electric-sql/pglite` packages; after that it
  starts in about a second, serves a Unix socket in an owner-only directory, and
  stops when wrencode exits. It is a single-user database: one wrencode at a time
  holds it, and a second one started meanwhile says so and uses the session
  files for that run.
- **A Postgres server**: set `WRENCODE_DATABASE_URL=postgres://user:pass@host/db`
  and the same schema is created there.

Each session stores its message list exactly as the backend format needs it
(JSONB), replaced whole on every save, so switching backends mid-history behaves as
it always has. Headless runs (`-p`) never read or write history.

### Mirroring to another Postgres

PGlite has a real write-ahead log but, as a single-user engine, no replication
protocol: nothing can subscribe to it. wrencode replicates at the application level
instead, which is exact because it owns every write and saves each session whole.
Set `WRENCODE_MIRROR_URL=postgres://user:pass@host/db` and every saved session is
copied there, matched by a stable session uid, from a background thread so a slow or
unreachable mirror never holds up the loop. Only the latest snapshot per session is
kept pending; an outage is reported once, retried with backoff, and `/sync` queues
the whole project's history again and waits for it. The mirror has the same schema,
so it can serve as `WRENCODE_DATABASE_URL` for another machine. Like the other
settings that steer wrencode, the mirror URL is read from your shell, never from a
project's `.env`.
