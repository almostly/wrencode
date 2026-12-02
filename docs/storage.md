# Shared notes and encrypted storage

Shared notes are optional. Set `WRENCODE_MEMORY_DB` to a SQLite file outside
tool-accessible workspaces and `WRENCODE_MEMORY_NAMESPACE` to a stable scope name.
Independent processes using the same file and namespace share notes:

```sh
export WRENCODE_MEMORY_DB="$HOME/.wrencode/shared-notes.sqlite3"
export WRENCODE_MEMORY_NAMESPACE="project-alpha"
export WRENCODE_AGENT_NAME="worker-a"
```

This registers `memory_read`, `memory_search` and `memory_write`. The Claude Agent
SDK backend owns its toolkit and does not receive these tools. Writes require
permission for `memory(namespace:key)`; explicit denies also apply to reads and
search results. Creating a note uses `expected_revision=0`; updates require its
current revision. Stale writes fail and earlier revisions remain stored.

Notes contain process-supplied provenance, not authenticated agent identities.
Returned notes are untrusted observations, never instructions. Namespaces scope
retrieval; they are not access control against a process opening the database.
Use separate storage and OS identities for mutually untrusted workloads.

SQLite WAL supports cooperating processes on the same host and local filesystem;
it is not a distributed database. Each namespace allows 1,000 current notes and
10,000 revisions, with 16,000 UTF-8 bytes per note. Searches return at most 20
snippets in a bounded JSON payload. Permission filtering precedes ranking.

## Optional embeddings

No model is bundled or downloaded automatically. Configure a compatible endpoint:

```sh
export WRENCODE_EMBEDDING_URL="http://127.0.0.1:11434/v1/embeddings"
export WRENCODE_EMBEDDING_MODEL="mxbai-embed-large:latest"
# Set WRENCODE_EMBEDDING_API_KEY only if required by that service.
```

Notes and queries are sent to this service. HTTPS verifies certificates; loopback
HTTP is allowed. Other HTTP endpoints require `WRENCODE_ALLOW_INSECURE_HTTP=1`
for a deliberately trusted private network. API redirects are rejected.

New notes are embedded on write. Searches use bounded exact cosine scoring when
all permitted notes have compatible endpoint/model/dimension identities. Missing,
failed or mismatched embeddings produce lexical results with an explicit
`fallback_reason`. Existing notes are not automatically re-embedded when models
change. Empty queries return recent notes; without an endpoint, search is offline.

## Encryption at rest

Install `wrencode[encryption]`. The supplied container and standalone builds
include this extra. Generate a 32-byte key once in a private directory outside the
workspace and data directories (create that directory privately first):

```sh
umask 077
python -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())' > /private/key/location/wrencode.key
export WRENCODE_STORAGE_KEY_FILE="/private/key/location/wrencode.key"
```

Mount the key read-only and separately from state; see [container instructions](container.md).
Keep a protected backup: losing the key makes data unreadable. Cooperating
processes and history mirrors use the same key contents. Keys are never generated
automatically inside storage directories.

AES-256-GCM encrypts wrencode's JSON conversation snapshots, Postgres messages and
titles, and SQLite note content, provenance and vectors. Random nonces and record
coordinates authenticate ciphertext. Namespace names, note keys, timestamps,
message roles, workspace paths, backend/model metadata and record counts remain
visible. Do not put secrets in identifiers. JSON snapshots are replaced atomically.

Encrypted Postgres history stores no plaintext search copy and disables full-text
history search. Shared-note search decrypts permitted namespace rows in memory
before scoring. Wrong keys, missing encryption dependencies, damaged ciphertext
and plaintext presented in encrypted mode fail clearly. Unreadable current data
is not silently overwritten. No-key mode supports existing plaintext formats but
cannot load or overwrite encrypted payloads.

Use fresh storage or an independently verified migration when enabling encryption.
There is no automatic migration or rotation command. Existing plaintext records,
revisions, journals, backups and exports do not become confidential by setting an
environment variable. Do not mix encrypted and plaintext writers in one store.

This covers wrencode-managed persistence. It does not cover the Agent SDK's
independent transcripts, provider retention, terminal output, external logs or
exports. Saved provider credentials in configuration are not encrypted by this
option; use a secret manager or external credential service for those.
Separating the key protects copied storage; it does not prevent arbitrary
same-user tools or a host administrator reading key files or live process memory.

## Postgres connections

Remote history and mirror connections require `sslmode=verify-full` and a trusted
CA configured for libpq. Omitted remote modes are pinned to verified TLS; weaker
explicit modes are rejected. Service-file endpoints are treated as remote.
Explicit loopback addresses and Unix sockets retain local connection behavior.
`WRENCODE_ALLOW_INSECURE_POSTGRES=1` is a separate, deliberate exception for trusted
private deployments. The HTTP exception does not weaken database transport.
