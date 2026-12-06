# Execution and security boundaries

[Back to the README](../README.md)

wrencode constrains file tools, checks permission rules and validates configured
completion requirements. Shell commands and trusted application tools still run
with the operating-system identity of their worker. Use an OS or container boundary
when code or tenants must be isolated.

- **Approvals show what will run.** Writes, edits, shell commands, fetches and MCP
  calls require approval unless an allow rule or auto-approve setting covers them.
  Headless runs decline actions that would need a prompt. Control characters,
  escape sequences and Unicode direction
  overrides in a command, a file, a URL or a model reply are displayed as `^[`,
  `^M`, `\u202e` and so on, never interpreted, so nothing can redraw the screen or
  hide part of a command. Writes under a hidden path (`.git/hooks`,
  `.github/workflows`, dotfiles) are flagged, after resolving the path. `--yes`
  turns the prompts off; use it only in a sandbox you can throw away. Permission
  rules narrow that: deny rules hold even under `--yes` and for read-only MCP
  tools, a bash rule must cover every command of a command line, and a project's
  allow rules apply only after you accept them, so a repository cannot grant
  itself anything.
- **The web stays at arm's length.** `fetch` reaches public addresses only, follows
  redirects on the same host only, and shows the full URL for approval. MCP servers
  do not get the backend keys, a project's cannot preload code through the
  environment, and an HTTP server's credentials never follow a redirect.
- **Peer messages are data.** Named sessions talk over Unix sockets and mailboxes
  that only your OS user can open. Incoming text is marked as from another session,
  never approves a prompt and never runs a command; sending needs a
  `message(<name>)` rule. Sender names are not authenticated between processes of
  one user. See [named sessions](peers.md).
- **File tools stay in the workspace.** Paths are resolved (symlinks followed) and
  must land inside the workspace root unless `WRENCODE_UNRESTRICTED_PATHS=1`;
  `glob` drops matches that lead outside. `grep` passes the pattern and path as
  arguments, never as flags, disables inherited ripgrep configuration and does not
  follow directory symlinks.
- **A project's `.env` can't reconfigure the agent.** It may set `*_API_KEY` and
  `ANTHROPIC_WORKSPACE_ID` only. The backend, any server URL, auto-approve, and the
  config, history and workspace locations come from your shell or the `.env` at the
  root of a source checkout; the names a project `.env` set, and the ones it tried
  to, are reported at startup.
- **`AGENTS.md` / `CLAUDE.md` are prompt input.** A repository's instructions go into
  the system prompt by design, which means a repository can steer the agent. The
  approval prompts are the control; the files loaded are listed at startup.
- **Keys go only to their backend.** Fixed hosts for Anthropic, OpenAI, OpenRouter,
  NanoGPT and Bedrock; the URL you configured for openai-compatible, Ollama and the
  local proxy. Saved keys, the conversation history and model caches are owner-only
  files (`0600`) under `~/.wrencode`; the embedded Postgres data and socket
  directories are owner-only (`0700`). The Agent SDK backend runs with the API key
  for authentication, with subscription credentials blanked; that dedicated key
  remains accessible to Claude Code and any tools it spawns.
- **The `python` tool is sandboxed** in pydantic-monty: no network, shell or
  environment, a read-only workspace, and time and memory limits.
- **Releases are verifiable.** Each binary is published with a SHA-256 checksum that
  `install.sh` checks. Hosted backends are reached over TLS with certificate
  verification. The default installation needs only the standard library; optional
  encryption uses the maintained `cryptography` package.

Approved shell commands and MCP subprocesses receive a filtered environment;
`WRENCODE_TOOL_ENV_ALLOW` explicitly passes named variables when required.
Shell commands start in the configured workspace, and timed-out shell process
groups are terminated. Prefix allow rules do not approve redirections or shell
expansions: those require approval of the literal command or `bash(*)`.

These controls are not isolation from other files or processes owned by the same
OS user. An approved command may read that user's credential files or inspect
processes. Run untrusted execution in a separate worker without provider keys;
keep credentials in a separate service when that boundary is required. Keep
credential files outside the workspace: read tools may inspect any file inside it.

Provider requests require verified HTTPS, except literal loopback addresses and
localhost. `WRENCODE_ALLOW_INSECURE_HTTP=1` explicitly permits HTTP on a trusted
private network. API redirects are rejected; configure the final endpoint URL. Remote Postgres
history and mirrors require `sslmode=verify-full`, with a separate explicit
`WRENCODE_ALLOW_INSECURE_POSTGRES=1` exception for trusted private deployments.
The public `fetch` tool separately checks the actual destination addresses and
does not use ambient proxy settings.

Please report security issues privately through the repository's GitHub security
advisories rather than in a public issue.
