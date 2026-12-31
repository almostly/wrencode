# Sign-in and named connections

[Back to the README](../README.md) · [CLI reference](cli.md)

A connection chooses a provider, model and optional account for the CLI.
The Python `Agent` API continues to use its explicit credentials in an isolated
worker. It does not import interactive sign-ins.

## Continue with ChatGPT

From the checkout, install the optional dependencies into your Python
environment. The release build configuration includes them in the standalone
client. Use the source checkout for these commands until a new binary ships.

```bash
python3 -m pip install -e '.[chatgpt]'
wrencode login chatgpt
wrencode auth status
wrencode -c chatgpt models
wrencode -c chatgpt -p "Explain the entry points" --max-turns 6
```

Sign in on a machine with a browser. Wrencode opens the OpenAI approval page
and waits up to three minutes on a random loopback port. Choose your account
and workspace and review the permission to use your ChatGPT plan. Eligible
requests consume plan usage or credits. [Manage usage in ChatGPT](https://chatgpt.com/settings/usage).

This uses [OpenAI's public client registration](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)
and the [Responses API](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference).
Wrencode keeps control of local tools, permissions and verification. It
doesn't read Codex credentials or ChatGPT conversations. It submits the
needed local conversation on each request with streaming enabled and
server-side response storage disabled. Tool calls run only after a completed
response. A usage error never switches billing to an API key.

Without a model selection the CLI uses the first visible model returned
by the account catalog. Use `/model` for the current session or bind a slug
from `wrencode -c chatgpt models` with `connect --model`.
The [preview limits](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)
exclude temperature and output token overrides. Dollar estimates and
`--max-cost` are unavailable for plan usage. Use `--max-turns` to bound the loop.

### Separate accounts and workspaces

```bash
wrencode login chatgpt --account team
wrencode connect work --backend chatgpt --account team
wrencode -c work doctor
wrencode -c work
wrencode logout chatgpt --account team
```

Use a new account name for another workspace. Reauthorization reuses the
issued client ID and verifies that the account identity still matches.
The session refreshes automatically. Sign-out attempts revocation and clears
local tokens while retaining the registration for the next sign-in.
If remote revocation cannot be confirmed, disconnect the app in ChatGPT
settings. Stop active runs before changing accounts or signing out.

### Storage

Wrencode stores the encryption key in macOS Keychain, Windows Credential
Manager or Linux Secret Service. Encrypted session records live under
`~/.wrencode/auth`. Keep your config directory private and outside repositories.
On Unix hosts without a credential store, `wrencode login chatgpt --file-store`
explicitly opts into **plaintext tokens** in an owner-only file on first
registration. Do not copy that file into a project, logs or support requests.
A later login retains the original storage choice.

A session record that cannot be read stays in place: sign-in, sign-out and
requests fail with the reason and the record's path. This happens when the
keyring entry was removed or the config directory was copied to another
machine. Wrencode does not replace the record itself, because that would skip
the account and storage checks.

If the keyring is only locked, unlock it and retry. If the session cannot be
recovered, start over deliberately:

```bash
wrencode auth reset chatgpt --account team
wrencode login chatgpt --account team
```

`auth reset` needs a terminal and asks you to type the account name. It removes
that account's registration, so the next sign-in is not checked against the
earlier account or storage choice. Other accounts and the keyring entry are
left alone.

Revocation is best effort, and the command says which case applied. A session
that can still be read is revoked first; if the provider cannot be reached, or
the record cannot be read at all, the grant may still be live, so disconnect
Wrencode in ChatGPT settings to end it.

Each registration has its own conversation history. A reset, or a first
sign-in for an account name, starts a new one, so a different ChatGPT account
signed in under the same name never receives the earlier conversation. The
earlier conversations stay on disk under `~/.wrencode/sessions`.

A wrencode session that was already open when its account was reset keeps
saving to its own history and stops sending requests. Restart it, or reopen
the connection with `/connection NAME`, to continue as the new registration.
If the marker file `~/.wrencode/auth/<account>.epoch` is damaged or missing
for a registered account, requests stop with the reset command to run.

## Claude Code and Claude subscriptions

Use the [official Claude Code client](https://code.claude.com/docs/en/setup)
installed on your machine. It owns the terminal, account, model access and
tool permissions for this connection. The `claude` shortcut requires no
Python extras. If you already signed in to Claude Code, skip the login step.

```bash
wrencode -c claude doctor
wrencode login claude
wrencode -c claude
```

The login command launches `claude auth login`. Choose your Claude account
in the native flow. `wrencode auth status` and `wrencode -c claude doctor`
summarize the [native status command](https://code.claude.com/docs/en/cli-reference)
without showing the email or organization. Check the reported method if your
shell has an API key or a cloud provider configured. Claude Code chooses its
own authentication and billing. Wrencode does not import the subscription
tokens or copy credentials from its own provider configuration.

`wrencode logout claude` runs `claude auth logout`. This signs out the
current Claude Code profile, including when you use Claude Code directly.
Manage profiles in Claude Code. The Wrencode `--account` and `--file-store`
options do not apply here.

To open Claude Code with a preferred model, create a named shortcut.

```bash
wrencode connect review --backend claude --model sonnet
wrencode -c review
```

In a Wrencode conversation, use `/connection claude` or `/connection review`.
Exiting Claude Code returns you to the same Wrencode conversation. The two
sessions share the working directory. Wrencode does not send its chat,
approval state or tool results to the other client. Claude Code can read
the same files and load its own project settings.

This handoff is interactive. For Wrencode's headless prompts, verification
gates, streaming events and budgets, use the separately billed `anthropic`
API connection described below. The existing `claude-agent-sdk` backend also
continues to require an API key.

## Provider API keys

```bash
wrencode login anthropic
wrencode -c anthropic
wrencode login openai --account dev
wrencode connect dev --backend openai --account dev
wrencode -c dev
wrencode logout openai --account dev
```

`openai`, `anthropic` and `openrouter` use a hidden API key prompt and the
system credential store. These are separately billed API requests. The
Anthropic provider requires a Claude API key. [Anthropic's authentication
rules](https://code.claude.com/docs/en/legal-and-compliance) reserve consumer
subscription authentication for supported Anthropic clients.

The provider shortcuts select the default keyring account. Passing
`--account` to `connect` selects that exact keyring account and fails if
the key is missing. Omitting `--account` on an API-key connection keeps
the existing provider environment and saved-config lookup. Existing keys
are never migrated automatically. Keyring logout removes the local entry.
Revoke the underlying API key at the provider if necessary.

## Ollama on another machine

Use the server's HTTPS root or a loopback SSH tunnel. If your SSH alias is
`mini`, leave the following command running in another terminal.

```bash
ssh -N -L 127.0.0.1:11435:127.0.0.1:11434 mini
```

Then choose an installed model.

```bash
wrencode connect mini --backend ollama --host http://127.0.0.1:11435 --model qwen3:4b
wrencode -c mini doctor
wrencode -c mini models
wrencode -c mini
```

Wrencode saves the address and model. It does not start or manage the tunnel.
Host overrides are restricted to Ollama. Userinfo, query parameters and
fragments are rejected.

## Switch or remove a connection

`wrencode connections` lists saved choices. Use `-c NAME` or
`--connection NAME` to override the default backend and model without
modifying them. You can combine this with `--profile PATH`. Named connections
use separate conversation history. In a running terminal, `/connection`
lists choices. For Wrencode backends, `/connection NAME` leaves the current
conversation behind and clears session auto-approval. It resumes that
connection's latest saved conversation in this project, as `-c NAME` does;
use `/new` to start another. The workspace, project instructions, MCP configuration
and any enabled shared memory remain available.

Names use lowercase letters, digits, hyphens and underscores and start with
a letter or digit. The five sign-in shortcuts are reserved. Remove an alias
with `wrencode disconnect NAME`. This preserves provider credentials.
`wrencode auth status` reports local configuration and checks the installed Claude Code client. Use `doctor` for an
active provider check.
