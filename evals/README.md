# Runtime evaluations

From the checkout, run the five scripted tasks and compare their JSON report with
[the recorded baseline](baseline.json).

```bash
python3 -m evals.runner
python3 -m unittest tests.test_evals
```

The offline run replaces model discovery and HTTP responses in each worker.
The worker still parses native calls, enforces permissions, runs tools and
checks the completion gate. The replay has known answers. Its five passes,
zero false successes and seven tool calls measure runtime behavior only.

## Live runs

Use an installed Ollama model. The default server is localhost port 11434. Set `MODEL` to
the installed tag. Keep the model tag and server settings fixed when comparing
a profile with the default configuration.

```bash
python3 -m evals.runner --ollama "$MODEL" > default.json
python3 -m evals.runner --ollama "$MODEL" --profile evals/small.json > tuned.json
```

For Ollama on another machine, set `OLLAMA_HOST` to its HTTPS server root
or supply `--ollama-host URL` alongside `--ollama MODEL`. The flag wins.
An SSH forward also works when Ollama listens only on the remote loopback
interface. For example, with an SSH alias named `mini`, leave
`ssh -N -L 127.0.0.1:11435:127.0.0.1:11434 mini` running in another terminal.

```bash
export OLLAMA_HOST=http://127.0.0.1:11435
BACKEND=ollama python3 -m wrencode models
python3 -m evals.runner --ollama "$MODEL" --profile evals/small.json
```

The runner passes the full chat endpoint explicitly to isolated Ollama workers.
Offline replays and OpenAI runs ignore `OLLAMA_HOST`.

For a paid run, set `OPENAI_API_KEY` and use
`python3 -m evals.runner --openai "$MODEL"` with a supported model.
The provider receives synthetic prompts and tool results. Each task gets a
temporary workspace, a fresh worker, eight turns, eight model calls, 512
output tokens per call, temperature zero and a 120-second timeout. Only
`read` is enabled except for the coding task, which also allows `edit(add.py)`.
The runner never executes generated source. Live results can vary. Save the
checkout revision alongside each report. A supplied profile is identified by
its SHA-256 digest.

## Scoring

Every task requires the exact structured answer and independent evidence.

| Task | Evidence |
| --- | --- |
| Coding | The file matches the expected single-line correction |
| Tool calling | A successful read of the requested ticket |
| Recovery | A failed read of the stale path followed by a successful read of the replacement |
| Verification | A successful read and a passing gate receipt. The replay first attempts to answer prematurely |
| Context | A successful table read and the values from two specified rows |

The success and false success rates divide by all tasks. A false success means
the worker returned `done` without error but failed independent scoring.
Recovery rate considers only the recovery task, so one run provides just one
observation. These small fixtures are smoke checks for comparing configurations.

Efficiency metrics divide total work, including failed tasks, by the number
of passes. Tools exclude the final-answer protocol (`respond`). Tokens include
input and output. USD estimates use Wrencode's model prices. Missing usage,
unknown prices or zero successes yield `null` for the affected metric.
The runner exits 0 when all tasks pass, 1 for failed cases and 2 for invalid
arguments or interrupted worker execution such as a timeout.

## Mac mini smoke test

On 2026-12-27, two runs used the same Ollama `qwen3:4b` model (Q4_K_M,
digest prefix `359d7dd4bcda`) with the task budgets above. Each run passed
the verification task. Coding, tool calling, recovery and context stopped at
the output-token limit. Neither run produced a false success.

| Profile and report | Passed | Total tokens |
| --- | --- | --- |
| [small.json](results/qwen3-4b-small.json) | 1/5 | 16,385 |
| [qwen3.json](results/qwen3-4b-mode-hint.json) | 1/5 | 14,040 |

The second profile adds Qwen3's `/no_think` system hint. The server may
ignore it. One run per configuration cannot establish a consistent difference.
