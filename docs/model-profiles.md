# Model profiles

A profile tunes a model's tool protocol, prompt size and recovery limits.
Start with a small read-only tool set. Save this as `small.json`.

```json
{
  "model": {
    "context_window": 32768,
    "tool_protocol": "native",
    "compact_prompt": true,
    "parallel_tools": false,
    "tools": ["read", "glob", "grep"]
  },
  "recovery": {
    "malformed_calls": 2,
    "repeated_calls": 3,
    "empty_responses": 2
  }
}
```

With a backend and model configured, inspect the effective tools before running.

```sh
wrencode tools --profile small.json
wrencode --profile small.json -p "Find the package entry point" --max-turns 6
```

The CLI also accepts `WRENCODE_PROFILE`. An explicit `--profile` takes precedence.
JSON works on all supported Python versions. Python 3.11+ also reads files
ending in `.toml`. A TOML example for an OpenAI-compatible server with a chat
template that supports `enable_thinking` follows.

```toml
[model]
name = "qwen3-coder"
context_window = 32768
tool_protocol = "native"
parallel_tools = false
reasoning = false
tools = ["read", "glob", "grep"]

[recovery]
malformed_calls = 2
empty_responses = 2
repeated_calls = 3
```

Python workers accept a profile path explicitly. They ignore the ambient
`WRENCODE_PROFILE` and require native tool calling.

```python
from pathlib import Path
from wrencode.api import Agent

reader = Agent(
    backend="ollama",
    model="qwen3-coder",
    workspace=Path("."),
    profile="small.json",
)
result = reader.run("Find the package entry point", max_turns=6)
```

## Model settings

All fields are optional. The profile applies to the agent and its delegated
tasks. The Claude Agent SDK owns its own loop and cannot use profiles.

| Field | Behavior |
| --- | --- |
| `name` | Selects the model when no explicit or saved model is set. A conflicting selection fails configuration. |
| `context_window` | At least 1,024 tokens. Overrides `WRENCODE_CONTEXT_TOKENS` for context estimates and compaction. Caps requested output at a quarter of the window, subject to tighter existing limits. Estimates can differ from provider tokenization. |
| `tool_protocol` | `auto` keeps backend defaults. Ollama, OpenRouter and OpenAI-compatible servers support explicit `native` or `xml`. Other providers must support the requested protocol. |
| `tools` | Intersects the available tools with this list at both advertisement and dispatch. An empty list disables optional tools. The structured answer tool remains available when required. Include `web_search` to retain enabled Anthropic server search. Existing permission checks still apply. |
| `compact_prompt` | Uses concise CLI instructions while retaining workspace policy, Git status and project instructions. Also enabled by a tool list or disabled parallelism. Python workers retain application instructions. |
| `parallel_tools` | `false` serializes delegated tasks. OpenAI-format native requests with tools send the explicit value as `parallel_tool_calls`. Omit this option if the server rejects the field. |
| `reasoning` | For `openai-compatible`, sends `chat_template_kwargs.enable_thinking`. For a single Ollama `qwen3` model, appends [the Qwen3 mode hint](https://qwen.readthedocs.io/en/latest/inference/transformers.html) to the system prompt. Omit to use server defaults. |
| `fallback_model` | Optional second model on the same endpoint. See the limits below. |

## Recovery and fallback

* `malformed_calls` allows 0–20 resend attempts per turn, default 2.
* `empty_responses` enables 0–20 retries per turn. Zero fails the first empty
  reply with `empty_response`. Omit to retain the original completion behavior.
* `repeated_calls` sets a threshold of 2–20 for repeated failures, identical
  results or calls to unavailable tools in answer-only mode. On identical
  successful results, an agent that can finish a structured answer switches
  to `respond`. Otherwise the turn stops with `tool_errors`. Omit to keep
  the built-in loop heuristics.

After two malformed or retryable empty replies in one turn, the next request
and subsequent agent requests in that turn use `fallback_model`, if configured.
All existing retry, turn and model-call limits still apply. A lower retry
allowance can end the turn before fallback. The next turn, delegated tasks
and compaction helpers start on the primary model.

Fallback requires native calls on `openai`, `openai-compatible`, `openrouter`
or `ollama`. Both models must accept the same tools, context settings and
sampling options. Choose a trusted profile and a fallback authorized to receive
the same conversation and tool outputs. A routing provider can send different
models to different hosts. Charges can differ. The CLI rejects fallback with
`--max-cost` or a single `WRENCODE_PRICE`. The top-level model field identifies
the configured primary. Model events record the model requested on each call.
