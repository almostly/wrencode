# Installation

[Back to the README](../README.md)

[Installation](#installation) · [Usage](#usage)

## Installation

### Option 1: Standalone binary (recommended)

Run the guided installer:

```bash
curl -fsSL https://raw.githubusercontent.com/almostly/wrencode/main/install.sh | sh
```

It detects your OS/arch, downloads the matching binary from the latest stable
GitHub release, and installs it to `~/.local/bin` (no sudo). Override the location with
`WRENCODE_INSTALL_DIR`, or pin a release with `WRENCODE_VERSION`:

```bash
curl -fsSL https://raw.githubusercontent.com/almostly/wrencode/main/install.sh \
  | WRENCODE_VERSION=v0.4.1 sh
```

Or download and run it locally:

```bash
curl -fsSL https://raw.githubusercontent.com/almostly/wrencode/main/install.sh -o install.sh
chmod +x install.sh
./install.sh
```

Manual install (fallback): download the right binary from GitHub Releases, make it executable, and move it into your `PATH`.

Windows: download `wrencode-windows-x64.exe` from GitHub Releases and put it on your `PATH`.

macOS Apple Silicon:

```bash
curl -L https://github.com/almostly/wrencode/releases/latest/download/wrencode-macos-arm64 -o wrencode
chmod +x wrencode
sudo mv wrencode /usr/local/bin/wrencode
```

macOS Intel:

```bash
curl -L https://github.com/almostly/wrencode/releases/latest/download/wrencode-macos-x64 -o wrencode
chmod +x wrencode
sudo mv wrencode /usr/local/bin/wrencode
```

Linux x64:

```bash
curl -L https://github.com/almostly/wrencode/releases/latest/download/wrencode-linux-x64 -o wrencode
chmod +x wrencode
sudo mv wrencode /usr/local/bin/wrencode
```

### Option 2: Run from source

Standard library only (except the backend you choose). An editable install puts
the `wrencode` command on your PATH and pulls in nothing else; `python3 -m
wrencode` with `PYTHONPATH=src` works without installing.

```bash
git clone https://github.com/almostly/wrencode
cd wrencode
pip install -e .
```

For MLX (Mac Silicon):

```bash
pip install mlx-lm
```

For Anthropic:

```bash
export ANTHROPIC_API_KEY=your_key
```

For OpenAI:

```bash
export OPENAI_API_KEY=your_key
```

For OpenRouter:

```bash
export OPENROUTER_API_KEY=your_key
```

For NanoGPT:

```bash
export NANOGPT_API_KEY=your_key
```

For HuggingFace Transformers:

```bash
pip install transformers torch
```

For the `python` sandbox tool:

```bash
pip install pydantic-monty
```

## Usage

```bash
# Standalone binary — opens a short setup menu on first run
wrencode

# Re-pick the backend at any time: type /configure at the wrencode prompt

# Or from a source checkout (after pip install -e .) — the same menu on first run
python3 -m wrencode

# Anthropic Claude (model list is fetched live from the API during /configure)
BACKEND=anthropic python3 -m wrencode
# Multi-workspace Anthropic keys also need a workspace id:
# ANTHROPIC_WORKSPACE_ID=wrkspc_... BACKEND=anthropic python3 -m wrencode

# OpenAI (model list fetched live from the API during /configure)
BACKEND=openai MODEL=gpt-4o python3 -m wrencode

# OpenRouter
BACKEND=openrouter MODEL=anthropic/claude-haiku-4.5 python3 -m wrencode

# NanoGPT
BACKEND=nanogpt MODEL=z-ai/glm-5.3-flash-uncensored python3 -m wrencode

# Ollama (needs `ollama serve` running and the model pulled)
BACKEND=ollama MODEL=llama3.2 python3 -m wrencode

# HuggingFace model
BACKEND=transformers MODEL=deburky/gpt-oss-claude-code python3 -m wrencode

# Local proxy
BACKEND=local LOCAL_PORT=8082 python3 -m wrencode
```
