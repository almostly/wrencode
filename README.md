<p align="center">
  <img src="assets/wrencode.png" width="440" alt="wrencode" />
</p>

<p align="center">
  <a href="https://github.com/almostly/wrencode/actions/workflows/test.yml"><img src="https://github.com/almostly/wrencode/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <a href="https://github.com/almostly/wrencode/releases"><img src="https://img.shields.io/github/v/release/almostly/wrencode?include_prereleases" alt="GitHub release" /></a>
  <img src="https://img.shields.io/badge/core-Python%203.9%2B-blue" alt="Python 3.9 or later" />
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license" />
</p>

**An agent harness you can read and run yourself.** Connect a local or hosted
model, give it tools, and control what it can execute. Use wrencode in your
terminal or embed independent agents in a Python application. The core uses
only the Python standard library; optional integrations install separately.

```bash
wrencode                              # choose a provider and model on first run
wrencode -p "Explain this project's entry points" --max-turns 8
git diff | wrencode -p "Review this diff" --output-format json --max-turns 8
```

## The idea

A model proposes a tool call. The harness checks permissions, runs the tool,
and returns its result to the model. That loop continues until the task ends
or a configured limit is reached.

```text
request → model → permission check → tool → result → model
                    ↓ denied                         ↓ done
                 feedback                    completion checks
```

You choose the model and the execution policy. Add your own Python tools,
require a structured answer, or make completion depend on a test or an
application-owned validator. A model saying “done” does not prove its work is
correct; the checks you configure define what must be verified.

- **Local or hosted models.** Anthropic, OpenAI, OpenRouter, Tinker, Ollama,
  and OpenAI-compatible servers such as vLLM and llama.cpp.
- **Tools you control.** Files, shell commands, MCP, plain Python functions,
  Strands tools, and optional Monty execution for restricted Python snippets.
- **Agents you can compose.** Separate provider configurations, explicit tool
  policies, shared notes, bounded swarms, and completion gates.

## Get started

For the terminal, the installer downloads a standalone binary and checks its
release checksum. No Python installation is needed:

```bash
curl -fsSL https://raw.githubusercontent.com/almostly/wrencode/main/install.sh | sh
wrencode
```

The installer selects the latest **stable** GitHub release, currently `v0.4.1`.
To pin a release, set `WRENCODE_VERSION`, for example `WRENCODE_VERSION=v0.4.1`.
Windows binaries and manual downloads are on the
[releases page](https://github.com/almostly/wrencode/releases).

For the Python API and optional integrations, install from a checkout:

```bash
git clone https://github.com/almostly/wrencode.git
cd wrencode
python3 -m pip install -e .
```

Then run `wrencode --configure`, or set `BACKEND`, `MODEL`, and the matching
provider key through your environment. Keep keys out of prompts and source
files. See [installation](docs/installation.md) and
[provider configuration](docs/cli.md#backends).

## Use it in Python

Each `Agent` has its own model, credentials, workspace, and tool policy. This
example uses the default read-only file tools:

```python
import os
from pathlib import Path
from wrencode.api import Agent

reader = Agent(
    backend="openai",
    model=os.environ["MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    workspace=Path("."),
)
result = reader.run(
    "Explain the entry points and cite the files you read.",
    max_turns=8,
    max_model_calls=8,
    timeout=120,
)
if result.is_error:
    raise RuntimeError(result.stop_reason)
print(result.result)
```

Give another `Agent` a different backend to use OpenRouter or Anthropic beside
it. [Python workers](docs/python-api.md) covers structured results, cancellation,
sampling, traces, and provider-specific settings.

## Use it from Claude Code

The [wrencode skill](skills/wrencode/SKILL.md) teaches Claude how to run bounded
tasks and check the returned evidence. From this checkout:

```bash
mkdir -p ~/.claude/skills
cp -R skills/wrencode ~/.claude/skills/
```

Invoke `/wrencode` in Claude Code, or copy the folder to a project's
`.claude/skills/` for project-local discovery. This installs instructions;
wrencode itself still needs to be installed and configured.

## Go further

| Task | Guide |
| --- | --- |
| Configure models, permissions, headless runs, and MCP | [CLI reference](docs/cli.md) |
| Embed workers with separate APIs and keys | [Python workers](docs/python-api.md) |
| Write a small tool or use a Strands decorator | [Custom tools](docs/custom-tools.md) |
| Require evidence and verify the target runtime | [Completion gates](docs/completion-gates.md) |
| Coordinate workers with explicit budgets | [Strands swarms](docs/swarm.md) |
| Let named workers message each other | [Named sessions](docs/peers.md) |
| Share notes, search embeddings, or encrypt stored messages | [Storage](docs/storage.md) |
| Run a container beside a local or hosted model | [Containers](docs/container.md) |
| Understand execution boundaries | [Security](docs/security.md) |
| Find your way through the source | [Code map](docs/architecture.md) |
| Run checks or prepare a release | [Development](docs/development.md) |

The CLI loop lives in [`app.py`](src/wrencode/app.py); applications start with
[`api.py`](src/wrencode/api.py). Supporting modules separate provider transport,
permissions, tools, storage, and verification. Process-backed workers isolate
Python configuration; use a container or separate OS identity when execution
needs a security boundary.

## License

MIT · Almostly

<p align="center">
  <img src="assets/almostly-badge.svg" alt="Almostly" />
</p>
