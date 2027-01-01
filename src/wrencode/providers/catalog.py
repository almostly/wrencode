"""Provider catalog and built-in model defaults."""

# Per-backend defaults. "kind" controls how a backend is treated:
#   api         - hosted HTTP API, needs an API key
#   local-proxy - Anthropic-compatible server already running on localhost
#   local-ml    - in-process model weights (mlx / transformers); source install only,
#                 since the standalone binary can't bundle the ML stack
#   agent-sdk   - Claude Agent SDK: Claude Code's own agent loop and tools, billed
#                 to an Anthropic API key; source install with claude-agent-sdk
BACKEND_SPECS: dict[str, dict[str, str]] = {
    "anthropic": {
        "kind": "api",
        "model": "claude-opus-5-5",
        "key_env": "ANTHROPIC_API_KEY",
        "api_base": "https://api.anthropic.com/v1/messages",
        "label": "Anthropic Claude (API key)",
    },
    "claude-agent-sdk": {
        "kind": "agent-sdk",
        "model": "claude-opus-5-5",
        "key_env": "ANTHROPIC_API_KEY",
        # One-shot helpers (/compact summaries, synthesize) use the Messages API.
        "api_base": "https://api.anthropic.com/v1/messages",
        "label": "Claude Agent SDK — Claude Code's agent loop (API key, source install)",
    },
    "chatgpt": {
        "kind": "subscription",
        "model": "",
        "label": "ChatGPT plan (sign in with wrencode login chatgpt)",
    },
    "openai": {
        "kind": "api",
        "model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
        "api_base": "https://api.openai.com/v1/chat/completions",
        "label": "OpenAI GPT (API key)",
    },
    "openrouter": {
        "kind": "api",
        "model": "anthropic/claude-haiku-4.5",
        "key_env": "OPENROUTER_API_KEY",
        "api_base": "https://openrouter.ai/api/v1/chat/completions",
        "label": "OpenRouter — any model (API key)",
    },
    "tinker": {
        "kind": "api",
        "model": "thinkingmachines/Inkling-2-Mini",
        "key_env": "TINKER_API_KEY",
        "api_base": "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions",
        "label": "Tinker — direct model and checkpoint inference (API key)",
    },
    "nanogpt": {
        "kind": "api",
        "model": "z-ai/glm-5.3-flash",
        "key_env": "NANOGPT_API_KEY",
        "api_base": "https://nano-gpt.com/api/v1/chat/completions",
        "label": "NanoGPT — any model (API key)",
    },
    "bedrock": {
        # AWS Bedrock via the model-agnostic Converse API — works across Claude,
        # Llama, Nova, Mistral, OpenAI GPT-OSS, etc. through one request/parse
        # path. Auth is AWS SigV4 (not a bearer key), so credentials come from
        # the AWS environment, not saved config.
        "kind": "aws",
        "model": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "label": "AWS Bedrock — any model via Converse (AWS credentials)",
    },
    "local": {
        "kind": "local-proxy",
        "model": "gpt-oss-20b",
        "key_env": "LOCAL_API_KEY",
        "label": "Local proxy (Anthropic-compatible server on localhost)",
    },
    "ollama": {
        "kind": "local-proxy",
        "model": "llama3.2",
        "label": "Ollama (local models via `ollama serve`)",
    },
    "openai-compatible": {
        # Any server speaking OpenAI chat completions: vLLM, llama.cpp's
        # llama-server, Hugging Face Inference Providers, LM Studio, etc.
        # URL from OPENAI_COMPATIBLE_BASE_URL; an empty model means "use the
        # server's only model" (resolved in load_model).
        "kind": "local-proxy",
        "model": "",
        "key_env": "OPENAI_COMPATIBLE_API_KEY",
        "label": "OpenAI-compatible server (vLLM, llama.cpp, Hugging Face, ...)",
    },
    "transformers": {
        "kind": "local-ml",
        "model": "deburky/gpt-oss-claude-code",
        "label": "HuggingFace Transformers (CPU/GPU, source install)",
    },
    "mlx": {
        "kind": "local-ml",
        "model": "deburky/gpt-oss-claude-mlx",
        "label": "Apple Silicon via MLX (source install)",
    },
}

# Offline/fallback model lists used only when a live /models fetch fails.
# Anthropic, OpenAI, OpenRouter, NanoGPT, and Ollama are fetched from the
# provider when a key (or local server) is available.
BACKEND_MODELS: dict[str, list[str]] = {
    "anthropic": [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ],
    "openai": [
        "gpt-4o-mini",
    ],
    "openrouter": [
        "anthropic/claude-haiku-4.5",
        "anthropic/claude-sonnet-4.5",
        "openai/gpt-5-mini",
        "google/gemini-2.5-flash",
        "meta-llama/llama-3.3-70b-instruct",
    ],
    "tinker": [
        "thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/Inkling-2-Small",
    ],
    "nanogpt": [
        "z-ai/glm-5.3-flash",
        "z-ai/glm-5.3",
        "z-ai/glm-5.3-flash-uncensored",
        "z-ai/glm-5.3-uncensored",
    ],
    "local": ["gpt-oss-20b"],
    "transformers": ["deburky/gpt-oss-claude-code"],
    "mlx": ["deburky/gpt-oss-claude-mlx"],
    "bedrock": [
        # Converse is model-agnostic, but wrencode is a TOOL-USING agent and
        # tool-call support varies by family. Verified end-to-end on AWS (text +
        # tool use): Claude and Amazon Nova — the recommended choices. The "us."
        # prefix is a cross-region inference profile; match it to your AWS_REGION's
        # geo, or type any custom Converse model id at the prompt.
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",  # verified (default)
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",  # verified
        "us.amazon.nova-pro-v1:0",  # verified
        # Experimental — chat works but tool use is unreliable, so the agent loop
        # may stall: Llama emits no tool_use; GPT-OSS is flaky on tools.
        "openai.gpt-oss-20b-1:0",
        "us.meta.llama3-3-70b-instruct-v1:0",
        # TODO: no verified tool-using non-Claude/Nova family yet. Mistral Large
        # 2407 was dropped (invalid Bedrock model id); revisit if a Converse
        # tool-capable Mistral/other id is confirmed.
    ],
}
API_BACKENDS: frozenset[str] = frozenset(
    name for name, spec in BACKEND_SPECS.items() if spec["kind"] == "api"
)
LOCAL_ML_BACKENDS: frozenset[str] = frozenset(
    name for name, spec in BACKEND_SPECS.items() if spec["kind"] == "local-ml"
)
# Backends whose responses use the Anthropic Messages format (content blocks,
# tool_use, usage). Bedrock speaks the model-agnostic Converse API instead, so
# it has its own format/parse path (see _bedrock_converse_call).
ANTHROPIC_FORMAT_BACKENDS: frozenset[str] = frozenset({"anthropic", "claude-agent-sdk"})
AGENT_SDK_BACKEND = "claude-agent-sdk"
# Backends authenticated with an Anthropic API key (and optional workspace id).
ANTHROPIC_KEY_BACKENDS: frozenset[str] = frozenset({"anthropic", AGENT_SDK_BACKEND})
# Backend kinds that need an API key prompted, saved, and verified.
KEYED_KINDS: frozenset[str] = frozenset({"api", "agent-sdk"})
