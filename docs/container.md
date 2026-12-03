# Running in a container

The default `core` image contains wrencode's core, the optional storage-encryption dependency,
and Python 3.12. Model
inference runs in a separate process or service: switch the endpoint to move
between a local model and a hosted one. The image does not include model
weights, Node.js, the optional SDK/sandbox/Postgres extras, Git, or a Docker
socket. Python and the image's shell tools are available to approved commands.

## Build and run

```bash
docker build -t wrencode:local .
docker run --rm --network none wrencode:local --version
mkdir -p workspace
```

The optional `agents` target adds registered tool contracts, Strands coordination
and the Monty Python sandbox. Both targets use the same runtime restrictions:

```bash
docker build --target agents -t wrencode:agents .
# Compose builds the lean core target unless explicitly overridden.
WRENCODE_IMAGE_TARGET=agents docker compose build wrencode
```

Application code can import `Agent`, `CustomTool`, and `SwarmTool` from the
installed package. Mount application-owned tool modules read-only outside the
agent workspace. Native registered tools run with the worker's OS identity;
Monty's restricted Python environment applies to the `python` tool only.
Container-based completion checks require an explicitly configured verification
service on the trusted host; the worker container has no Docker socket. This
layout does not establish isolation between mutually untrusted tenants.

To validate the installed `agents` image using local provider fixtures:

```bash
python3 scripts/check_container.py wrencode:agents
```

The check mounts only the test fixtures and packaging script, runs without an
external network, and exercises encrypted memory, retrieval, registered tools,
Strands handoffs, Monty, permission denials, cancellation and process cleanup.
It does not contact a live model provider.

`compose.yaml` runs as UID/GID 10001 with a read-only root filesystem and, by
default, a read-only workspace. It drops Linux capabilities, prevents privilege
gains, limits processes/CPU/memory, and uses temporary storage for `/tmp`.
Configuration and optional memory live in the project's `state` volume.

For an existing hosted OpenAI-compatible endpoint, export its URL, model and
key in your shell, then run:

```bash
export BACKEND=openai-compatible
export OPENAI_COMPATIBLE_BASE_URL=https://your-endpoint.example/v1
export MODEL=your-served-model
# Set OPENAI_COMPATIBLE_API_KEY through your secret manager or shell.
docker compose run --rm wrencode -p 'Summarize the files in the workspace'
```

Set `BACKEND=anthropic`, `openai`, `openrouter`, or `tinker` with the matching API key to
use those native backends instead. Organization-scoped Anthropic keys can also
require `ANTHROPIC_WORKSPACE_ID`. Compose forwards only the credentials named
in its environment section; it never copies a host `.env` into the image.
Container environment variables are visible to the container runtime operator.
Approved shell commands run with the harness user identity and can inspect the
parent process through `/proc` on Linux. Removing credentials from a child
process's environment prevents accidental inheritance, but does not isolate
those credentials from arbitrary code. For hosted workers, keep upstream vendor
keys in a separate broker and give each worker only a short-lived, scoped broker
token. Keep proprietary orchestration and service credentials outside worker
images. A customer who controls the runtime can inspect the image and its files.
Use a separate configuration/state volume for mutually untrusted workloads.

Provider, model-list and embedding requests require HTTPS with certificate and
hostname verification. HTTP is accepted for explicit loopback addresses and
`localhost`. To use a trusted private HTTP service such as the Compose Ollama
service or `host.docker.internal`, explicitly set
`WRENCODE_ALLOW_INSECURE_HTTP=1`; Compose defaults this switch to `0`. It permits
plaintext HTTP for configured API endpoints, so use it only in a deployment
where that transport is acceptable. It never disables HTTPS verification. API
redirects are rejected; configure the final endpoint URL directly.

To permit edits in a disposable workspace, set
`WRENCODE_WORKSPACE_READ_ONLY=false`. On Linux, grant UID 10001 access to that
specific directory, or override `user` with your own UID/GID; ensure it can also
write the state volume. The application's write and shell approvals still apply.
Headless runs decline actions needing approval unless an explicit permission
rule or `--yes` authorizes them. `--yes` permits every otherwise-allowed tool
operation inside the container; it is not needed for read-only inspection.

The Compose network permits outbound traffic so hosted providers can be used.
The filesystem restrictions do not impose an outbound network policy. Use
network controls appropriate to the deployment, and mount only the workspace
and state the process needs. The default container does not provide access to
host files outside those mounts or to the host container runtime.

## Local inference

An optional `local` profile starts Ollama without publishing a host port. Create
the model directory and make it writable by UID 10001 before starting it:

```bash
mkdir -p models
# Linux: arrange ownership or ACLs for UID 10001 on ./models.
docker compose --profile local up -d ollama
docker compose --profile local exec ollama ollama pull inkling-2-mini
WRENCODE_ALLOW_INSECURE_HTTP=1 MODEL=inkling-2-mini docker compose run --rm wrencode -p 'Summarize the workspace'
```

Model downloads are explicit and stored outside the harness image. Choose a
model that fits the machine: Inkling 2 Mini is roughly 26B total parameters and
the Ollama distribution is about 19–20 GB. Its publisher documents local Mac
support with at least 32 GB RAM. See the [model release](https://thinkingmachines.ai/news/inkling-2-mini/)
and [Ollama tags](https://ollama.com/library/inkling-2-mini/tags).

The local profile caps Ollama at 32 GB RAM, four CPUs, two loaded models and
one parallel request per model; override `OLLAMA_MEMORY_LIMIT`, `OLLAMA_CPUS` and
`OLLAMA_CONTEXT_LENGTH` for the deployment. Ensure the container runtime itself
has enough memory for the chosen model and context. This example is CPU-only.
On macOS, use native Ollama to retain Metal
acceleration and point the harness at
`http://host.docker.internal:11434/v1`; the service must be reachable from Docker.
On Linux, GPU acceleration needs the runtime-specific device configuration in
[Ollama's container guide](https://docs.ollama.com/docker). No GPU devices are
granted by the default Compose file.

vLLM and llama.cpp can be deployed independently and expose the same
OpenAI-compatible endpoint. Configure `OPENAI_COMPATIBLE_BASE_URL` and `MODEL`
to match that server; enable its model-specific tool-calling support. Model and
server compatibility must be checked together, especially for new architectures.

## Shared memory and embeddings

Shared SQLite memory is opt-in. Point cooperating processes at the same state
volume and namespace; use different names to retain each writer's provenance:

```bash
export WRENCODE_MEMORY_DB=/state/memory.sqlite3
export WRENCODE_MEMORY_NAMESPACE=example-project
WRENCODE_AGENT_NAME=reviewer docker compose run --rm wrencode -p 'Review the workspace and save useful findings to memory'
WRENCODE_AGENT_NAME=editor docker compose run --rm wrencode -p 'Read shared findings and propose a change'
```

Memory writes follow the tool approval rules too. A namespace separates queries
within the application; it is not an access boundary against a process that can
read the whole SQLite file. Use distinct volumes for mutually untrusted agents.

To encrypt supported stored payloads, set `WRENCODE_STORAGE_KEY_FILE` to a
read-only keyfile inside the container. The image includes the `encryption`
extra. Supply the key through a secret manager or an explicit mount separate
from the state volume; never bake it into the image. For example, a Compose
override can add:

```yaml
services:
  wrencode:
    environment:
      WRENCODE_STORAGE_KEY_FILE: /run/secrets/storage-key
    volumes:
      - type: bind
        source: /absolute/private/path/storage-key
        target: /run/secrets/storage-key
        read_only: true
        bind:
          create_host_path: false
```

The file contains a URL-safe base64-encoded 32-byte random key and must be
readable by UID 10001. See [storage configuration](storage.md) for generation,
covered fields, migration and key retention. At-rest encryption does not hide
data from an approved command that can read the key or from the runtime owner.

Embedding search is optional and its model is independent of the generation
model. For the Ollama profile, pull a supported embedding model explicitly:

```bash
docker compose --profile local exec ollama ollama pull mxbai-embed-large
export WRENCODE_ALLOW_INSECURE_HTTP=1
export WRENCODE_EMBEDDING_URL=http://ollama:11434/v1/embeddings
export WRENCODE_EMBEDDING_MODEL=mxbai-embed-large:latest
```

A hosted compatible embedding service uses an HTTPS URL with the same model settings and,
when required, `WRENCODE_EMBEDDING_API_KEY`. Enabling it sends the text being
embedded to that configured service. Without these settings, memory uses text
search and makes no embedding requests.

Stop the local service with `docker compose --profile local down`. State and
model data persist; remove them explicitly only when their contents are no
longer needed.
