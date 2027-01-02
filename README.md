<p align="center">
  <img src="assets/wrencode.png" width="440" alt="wrencode" />
</p>

<p align="center">
  <a href="https://github.com/almostly/wrencode/actions/workflows/test.yml"><img src="https://github.com/almostly/wrencode/actions/workflows/test.yml/badge.svg" alt="Tests" /></a>
  <a href="https://github.com/almostly/wrencode/releases"><img src="https://img.shields.io/github/v/release/almostly/wrencode?include_prereleases" alt="GitHub release" /></a>
  <img src="https://img.shields.io/badge/core-Python%203.9%2B-blue" alt="Python 3.9 or later" />
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license" />
</p>

**Run coding agents with local or hosted models. Define what counts as done. Verify the result.**

Wrencode is a terminal coding assistant and an embeddable Python runtime.
Its core uses only the Python standard library. Choose the tools a model can
use, set a budget and require evidence before accepting its answer.

## Choose a connection

Use your ChatGPT plan for eligible requests through OpenAI's sign-in preview.
From a checkout, install the optional sign-in support and authorize Wrencode
in your browser.

```bash
python3 -m pip install -e '.[chatgpt]'
wrencode login chatgpt
wrencode -c chatgpt
```

Already signed in to Claude Code? Run `wrencode -c claude doctor` to check
your account, then `wrencode -c claude` to open the installed client.
[Claude Code](docs/connections.md#claude-code-and-claude-subscriptions)
manages subscription access and permissions in its own session.

[Named connections](docs/connections.md) let you switch between ChatGPT,
API keys, Bedrock and remote Ollama. Check [ChatGPT usage](https://chatgpt.com/settings/usage)
to manage your plan and credit limits.

## Try a verified run

From a source checkout, run `python3 examples/verified_run.py` without a model
or API key. The scripted model says “Done.” before reading the file. Wrencode
rejects that answer, waits for a successful read and runs a real shell check.

[Terminal replay](assets/verified-run.cast) · Play locally with
`asciinema play assets/verified-run.cast`. Playback is slowed for readability.

```text
● Done.
Waiting for successful tool calls: read
● read answer.txt
● The value is 42.
verify `grep -qx 42 answer.txt`: passed
```

With a model configured, try this from the checkout. The command checks the
docstring tests independently of the model's answer.

```bash
wrencode doctor
wrencode -p "Read tests/test_docstrings.py and explain what it checks" \
  --require-tool read --verify "python3 -m unittest tests.test_docstrings" \
  --max-turns 8 --output-format json
```

A successful `read` proves that a read occurred. To require a particular
file or validate the answer itself, use an [application validator](docs/completion-gates.md).
Only pass trusted commands to `--verify`. They run in your workspace.

```text
request → model → permission check → tool → result → model
            ↓ final answer                           ↑
       required steps → verification ── failure ─────┘
                             ↓ pass
                         result + evidence
```

## Embed a worker

After [installing from source](#get-started), stream progress from a worker
with read-only file tools. Each run has its own process and configuration.

```python
import os
from pathlib import Path
from wrencode.api import Agent

reader = Agent(
    "openai", os.environ["MODEL"], Path("."), api_key=os.environ["OPENAI_API_KEY"]
)
for event in reader.stream("Explain the entry points", max_turns=8, max_model_calls=8):
    if event.type == "tool.completed":
        print(event.name, event.status)
    elif event.type == "run.completed":
        result = event.result
        if result.is_error:
            raise RuntimeError(result.stop_reason)
        print(result.result)
```

See [Python workers](docs/python-api.md) for cancellation, structured
answers, telemetry and custom tools.

## Evaluate a local model

Run `python3 -m evals.runner --ollama "$MODEL"` with an installed model.
Compare the same tasks with a [small-model profile](docs/model-profiles.md)
by adding [`--profile evals/small.json`](evals/small.json). Profiles control prompt size, tool exposure,
retry limits and optional fallback.

The [offline baseline](evals/baseline.json) uses scripted replies to check
the runtime. It covers coding, tool calls, recovery, verification and context.
Live runs measure model performance separately.

| Scripted tasks passed | False successes | Recovery | Tool calls per success |
| --- | --- | --- | --- |
| 5 of 5 | 0 of 5 | 1 of 1 | 1.4 |

Run `python3 -m evals.runner` to reproduce the baseline. The
[evaluation guide](evals/README.md) explains how to compare models, token
usage and cost.

## Get started

The new profile, evidence and streaming examples use the source checkout.
For the released terminal client, the installer downloads a standalone binary and checks its
release checksum. No Python installation is needed:

```bash
curl -fsSL https://raw.githubusercontent.com/almostly/wrencode/main/install.sh | sh
wrencode
```

The installer selects the latest **stable** GitHub release, currently `v0.5.0`.
To pin a release, set `WRENCODE_VERSION`, for example `WRENCODE_VERSION=v0.5.0`.
Windows binaries and manual downloads are on the
[releases page](https://github.com/almostly/wrencode/releases).

For the Python API and optional integrations, install from a checkout:

```bash
git clone https://github.com/almostly/wrencode.git
cd wrencode
python3 -m pip install -e .
```

Then run `wrencode` in a terminal: the first run opens a
[short menu](docs/cli.md#first-run) that says what is ready on your computer,
such as installed Ollama models. Or set `BACKEND`, `MODEL`, and the matching
provider key through your environment. Keep keys out of prompts and source
files. See [installation](docs/installation.md) and
[provider configuration](docs/cli.md#backends).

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

The turn loop lives in [`runtime/loop.py`](src/wrencode/runtime/loop.py); applications start with
[`api.py`](src/wrencode/api.py). Supporting modules separate provider transport,
permissions, tools, storage, and verification. Process-backed workers isolate
Python configuration; use a container or separate OS identity when execution
needs a security boundary.

## License

MIT · Almostly

<p align="center">
  <img src="assets/almostly-badge.svg" alt="Almostly" />
</p>
