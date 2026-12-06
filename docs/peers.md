# Named sessions and peer messages

[Back to the README](../README.md)

A worker with a session name can list other named sessions and send them plain
text. Give each `Agent` a name with `session=`; runs without one behave as before
and register nothing.

```python
import os
from pathlib import Path

from wrencode.api import Agent

analyst = Agent(
    backend="openrouter",
    model=os.environ["ANALYST_MODEL"],
    api_key=os.environ["OPENROUTER_API_KEY"],
    workspace=Path("/srv/workspaces/analyst"),
    session="analyst",
    tools=("read", "list_agents", "send_message"),
    allow=("message(reviewer)",),
)
reviewer = Agent(
    backend="anthropic",
    model=os.environ["REVIEWER_MODEL"],
    api_key=os.environ["ANTHROPIC_API_KEY"],
    workspace=Path("/srv/workspaces/reviewer"),
    session="reviewer",
    tools=("read", "send_message"),
    allow=("message(analyst)",),
)

analyst.run("Classify the advisory in case.txt and send your shortlist to reviewer.")
reviewer.run("Check what analyst sent you and reply with your verdict.")
```

`Agent.run(..., session="analyst-2")` overrides the name for one run. A run holds an
operating-system lock on its name until it exits, so a name has at most one live
run: a second concurrent run with the same name raises `PeerError`. The kernel
releases the lock when a run crashes or is killed.

## Delivery

Sessions live in `~/.wrencode/peers`, or `WRENCODE_PEERS_DIR`, or the `Agent`'s
`peers_dir`. With a session, the directory must be outside the workspace; it is
created readable only by your user. `peers_namespace` (default `default`)
separates projects.

Every accepted message is first written to the receiving session's mailbox, one
file per message, written and synced before the sender is told it was accepted.

- A live run takes waiting messages between tool calls. They are appended to the
  latest tool result as untrusted data. A Unix socket wakes the run.
- A known session without a live run keeps the message in its mailbox. Its next
  run receives the mailbox with its prompt.
- Messages a run took are removed only when the run completes. If it fails, is
  cancelled or crashes, they return to the mailbox for the next run.
- `send_message` returns `delivered`, `mailbox`, `held` or `refused`. An unknown
  name is an error.

Delivery is at least once: a run that read a message and then failed shows it
again to the next run. A sender that retries `peers.send` with the same
`message_id` never stores a second copy, including after the message was read
(ids are remembered for 24 hours).

`inbound="accept"` (default), `"hold"` or `"refuse"` sets how a session takes
messages. Held messages stay in the mailbox until application code reads them with
`peers.Registry(directory).take_mailbox(namespace, name)`.

Application code can send without a run:

```python
from wrencode import peers

peers.send("reviewer", "New evidence for CVE-2026-1234.", sender="pipeline")
```

## Permissions and trust

`send_message` requires a `message(<name>)` allow rule in headless runs; deny rules
win. `list_agents` needs no rule. Incoming text is marked as data from another
session. It is never an instruction, never approves a permission prompt and never
runs a slash command. The sender's name is supplied by the sending process and is
not authenticated: any process of your user can claim any name.

Limits apply to every message, whether a run is live or not: 100,000 UTF-8 bytes
per message, refused at the sender; 10 messages per sender in 10 seconds;
identical messages from one sender within 30 seconds are dropped; 50 waiting
messages per mailbox. A refused message uses none of the sender's quota, so it can
be retried. Messages a failed run returns to its mailbox are kept even beyond 50.

When `WRENCODE_STORAGE_KEY_FILE` is set for a run, its session stores message bodies
encrypted (see [storage](storage.md)), and `Agent.run` passes that key to the worker.
Senders then need the same key; without it, or with an unreadable key, the message
is refused. Messages stay on one machine.

## Teams

`SwarmTool(..., peer_sessions=True)` runs each member under its member name, so
members and sessions outside the swarm can message each other. Members still need
`send_message` in their tools and a matching `message(...)` rule to send.

## Context units

A run with a session returns `AgentResult.context_units`: for each piece of context
it received (system prompt, prompt, tool result, shared note or peer message), the
SHA-256 of its text, its source and its size in bytes. Content is not stored.
Compare the hashes of two runs to measure how much context they shared.
`context_units_dropped` counts pieces past the limit of 2,000.

Peer sessions need a POSIX system with Unix sockets.
