"""The menu a new user meets: a few plain choices, each saying whether it is ready.

It runs once, when nothing is configured and a person is at the terminal. Every
step can be left with Escape, which goes back one step; at the top it says how
to start later. Nothing is saved until a choice is complete and, where there is
a key, the key has been checked. Looking at what is ready sends no key
anywhere: it asks the local Ollama server for its models, looks for the claude
command, and looks at which variables and files exist.
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Callable, NamedTuple

from . import backends, configure, ui
from .auth import chatgpt, claude
from .transport import validate_endpoint
from .ui import DIM, RED, RESET, YELLOW

# Providers offered under "Use an API key". The rest are under "More providers".
KEY_PROVIDERS = ("anthropic", "openai", "openrouter")
_KEY_NAMES = {
    "anthropic": "Anthropic (Claude)",
    "openai": "OpenAI (GPT)",
    "openrouter": "OpenRouter (many models, one key)",
}
_BACK = "goes back"


class Entry(NamedTuple):
    """One line of the menu: what it does, what is ready, and how to do it."""

    label: str
    note: str
    ready: bool
    action: Callable[[], bool]


def _table(rows: list[tuple[str, str]]) -> list[str]:
    """Line up each label with the dim note beside it."""
    width = max(len(label) for label, _ in rows)
    return [
        f"{label:<{width}}  {DIM}{note}{RESET}" if note else label
        for label, note in rows
    ]


def _count(number: int, noun: str) -> str:
    """Say a number of things in words a person would use."""
    return f"{number} {noun}" + ("" if number == 1 else "s")


# -----------------------------------------------------------------------------------------------
# What is ready on this machine
# -----------------------------------------------------------------------------------------------
def _chat_models(models: list[str]) -> list[str]:
    """Leave out embedding models, which cannot hold a conversation."""
    return [m for m in models if "embed" not in m.lower()]


def _memory() -> int:
    """Return this computer's memory in bytes, or 0 where that cannot be read."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return 0


def _preferred(models: list[str], sizes: dict[str, int]) -> int:
    """Choose which installed model to preselect: the most capable that fits.

    Size on disk stands in for capability. The largest model is preferred,
    unless it is more than about half this computer's memory, where it would
    run slowly or not at all. With no sizes known, the first in the list.
    """
    known = [m for m in models if sizes.get(m)]
    if not known:
        return 0
    limit = _memory() * 0.6
    fits = [m for m in known if not limit or sizes[m] <= limit]
    best = (
        max(fits, key=lambda m: sizes[m])
        if fits
        else min(known, key=lambda m: sizes[m])
    )
    return models.index(best)


def _sized(models: list[str], sizes: dict[str, int]) -> list[tuple[str, str]]:
    """Pair each model with its size on disk, where the server told it."""
    return [(m, f"{sizes[m] / 1e9:.1f} GB" if sizes.get(m) else "") for m in models]


def _ollama_entry() -> Entry:
    """Ask the local Ollama server, briefly, which models it has."""
    found = configure.discover_ollama_models(timeout=1.5)
    found.models[:] = _chat_models(found.models)
    if found.models:
        note = f"ready: {_count(len(found.models), 'model')} installed"
    elif found.reachable:
        note = "running, no models yet"
    else:
        note = "free, runs on this computer; not running yet"
    return Entry("Use a local model (Ollama)", note, bool(found.models), _ollama)


def _chatgpt_entry() -> Entry:
    """Look for a stored sign-in, without reading or sending it."""
    if configure.missing_packages("chatgpt"):
        note = "needs an optional package"
        ready = False
    elif (backends.CONFIG_DIR / "auth" / "default.json").exists():
        note, ready = "ready: signed in", True
    else:
        note, ready = "uses your ChatGPT plan; signs in with your browser", False
    return Entry("Connect ChatGPT", note, ready, _chatgpt)


def _claude_entry() -> Entry:
    """Look for the claude command on the shell path."""
    try:
        claude._executable()
        note, ready = "ready: claude command found", True
    except (FileNotFoundError, OSError):
        note, ready = "claude command not found", False
    return Entry("Open Claude Code", note, ready, _claude)


def _key_entry() -> Entry:
    """Name the keys already in the environment; their values are not read."""
    names = [
        backends.BACKEND_SPECS[b]["key_env"]
        for b in KEY_PROVIDERS
        if os.environ.get(backends.BACKEND_SPECS[b]["key_env"])
    ]
    note = (
        f"ready: {', '.join(names)} is set"
        if names
        else "Anthropic, OpenAI or OpenRouter"
    )
    return Entry("Use an API key", note, bool(names), _api_key)


def entries() -> list[Entry]:
    """Build the menu, each entry with what was found for it."""
    return [
        _ollama_entry(),
        _chatgpt_entry(),
        _claude_entry(),
        _key_entry(),
        Entry(
            "More providers",
            "Bedrock, local servers, MLX and the rest",
            False,
            _more,
        ),
    ]


# -----------------------------------------------------------------------------------------------
# What each entry does. True means a backend is set up and saved.
# -----------------------------------------------------------------------------------------------
def _ask_host() -> str:
    """Ask for another Ollama address; "" for none, or one that is not usable."""
    raw = ui.ask_line("Ollama address, or Enter to go back: ", cancel=True)
    raw = (raw or "").strip()  # Escape goes back as Enter does
    if not raw:
        return ""
    host = raw if "://" in raw else "http://" + raw
    try:
        validate_endpoint(host)
        parts = urllib.parse.urlsplit(host)
        if parts.path.strip("/") or parts.query or parts.fragment:
            raise ValueError(
                "Give the server's address only, such as http://host:11434"
            )
    except ValueError as err:
        print(f"{RED}{ui.visible(str(err))}{RESET}")
        return ""
    return host.rstrip("/")


def _ollama() -> bool:
    """Pick one of the models Ollama really has, or say how to get one.

    The address is OLLAMA_HOST when that is set, since the environment comes
    before anything saved: another address is then not offered, because the
    one chosen here would be listed and saved but not the one chatted with.
    """
    host = ""  # "" is the usual address, or OLLAMA_HOST
    fixed = bool(os.environ.get("OLLAMA_HOST"))
    other = [] if fixed else ["Use another address"]
    while True:
        address = configure.catalog_endpoint(host or backends.ollama_host())
        found = configure.discover_ollama_models(host, timeout=5)
        found.models[:] = _chat_models(found.models)
        if fixed:
            print(
                f"{DIM}The address comes from OLLAMA_HOST. Unset or change it to "
                f"use another server.{RESET}"
            )
        if found.models:
            idx = ui.pick_from_list(
                f"Choose a model (Ollama at {address})",
                [*found.models, *other],
                labels=_table(
                    [*_sized(found.models, found.sizes), *((o, "") for o in other)]
                ),
                initial_index=_preferred(found.models, found.sizes),
                escape=_BACK,
            )
            if idx is None:
                return False
            if idx == len(found.models):
                host = _ask_host() or host
                continue
            cfg = {"backend": "ollama", "model": found.models[idx]}
            if host:
                cfg["ollama_host"] = host
            try:
                written = configure.persist_backend_choice(cfg)
            except ValueError as err:
                print(f"{RED}{ui.visible(str(err))}{RESET}")
                return False
            if written:
                ui.print_system(
                    f"✓ Saved to {backends.CONFIG_FILE}: ollama:{cfg['model']}"
                )
            return True
        if found.reachable:
            ui.print_system(f"Ollama is running at {address} but has no models yet.")
            print(
                f"  In another terminal, get one with:  {ui.BOLD}ollama pull "
                f"{backends.BACKEND_SPECS['ollama']['model']}{RESET}"
            )
        else:
            ui.print_system(f"Ollama is not answering at {address}.")
            print(
                f"  Install it from https://ollama.com, start it with  "
                f"{ui.BOLD}ollama serve{RESET}"
            )
            print(
                f"  and get a model with  {ui.BOLD}ollama pull "
                f"{backends.BACKEND_SPECS['ollama']['model']}{RESET}"
            )
        choices = ["Check again", *other, "Back"]
        idx = ui.pick_from_list("Then", choices, escape=_BACK)
        if idx is None or choices[idx] == "Back":
            return False
        if choices[idx] in other:
            host = _ask_host() or host


def _chatgpt() -> bool:
    """Sign in to ChatGPT if needed, then make it the saved choice."""
    if need := configure.missing_packages("chatgpt"):
        ui.print_system(need)
        return False
    if not (backends.CONFIG_DIR / "auth" / "default.json").exists():
        ui.print_system(
            "This opens your browser to sign in to ChatGPT. Wrencode then uses "
            "your ChatGPT plan; no API key is involved."
        )
        idx = ui.pick_from_list("Sign in", ["Sign in now", "Back"], escape=_BACK)
        if idx != 0:
            return False
        try:
            chatgpt.login("default")
        except KeyboardInterrupt:
            print()
            ui.print_system("Sign-in cancelled. Nothing was saved.")
            return False
        except (ValueError, OSError) as err:
            print(f"{RED}Sign-in did not complete: {ui.visible(str(err))}{RESET}")
            return False
    try:
        written = configure.persist_backend_choice({"backend": "chatgpt", "model": ""})
    except ValueError as err:
        print(f"{RED}{ui.visible(str(err))}{RESET}")
        return False
    if written:  # otherwise it has said that this is for the session only
        ui.print_system(f"✓ Saved to {backends.CONFIG_FILE}: ChatGPT plan")
    return True


def _claude() -> bool:
    """Open Claude Code, then come back to the menu when it exits."""
    try:
        claude._executable()
    except (FileNotFoundError, OSError):
        ui.print_system(claude.INSTALL)
        return False
    try:
        code = claude.launch([])
    except (ValueError, OSError) as err:
        print(f"{RED}{ui.visible(str(err))}{RESET}")
        return False
    ui.print_system(
        f"Back in Wrencode setup (Claude Code exited with status {code}). "
        "wrencode -c claude opens it directly."
    )
    return False


def _api_key() -> bool:
    """Choose a provider, then enter and check its key."""
    rows = []
    for name in KEY_PROVIDERS:
        key_env = backends.BACKEND_SPECS[name]["key_env"]
        found = f"{key_env} is set" if os.environ.get(key_env) else ""
        rows.append((_KEY_NAMES[name], found))
    ready = [i for i, (_, found) in enumerate(rows) if found]
    idx = ui.pick_from_list(
        "Whose key do you have?",
        list(KEY_PROVIDERS),
        labels=_table(rows),
        initial_index=ready[0] if ready else 0,
        escape=_BACK,
    )
    if idx is None:
        return False
    ui.print_system("The key is checked before it is saved. Esc goes back.")
    return configure.setup_backend(KEY_PROVIDERS[idx])


def _more() -> bool:
    """Offer every backend this install can run."""
    names = configure.available_backends()
    idx = ui.pick_from_list(
        "All providers", names, labels=configure.backend_labels(names), escape=_BACK
    )
    if idx is None:
        return False
    return configure.setup_backend(names[idx])


# -----------------------------------------------------------------------------------------------
# The menu
# -----------------------------------------------------------------------------------------------
def _later() -> None:
    """Say how to start another time, for someone leaving without choosing."""
    ui.print_system("Nothing was set up or saved.")
    print(
        f"  Run {ui.BOLD}wrencode{RESET} again to see this menu.\n"
        f"  Or skip it:  {ui.BOLD}BACKEND=ollama wrencode{RESET}  ·  "
        f"{ui.BOLD}wrencode -c chatgpt{RESET}  ·  {ui.BOLD}wrencode -c claude{RESET}\n"
        f"  {ui.BOLD}wrencode doctor{RESET} shows what this computer has ready."
    )


def run() -> None:
    """Show the menu until one choice is set up and saved, or the user leaves."""
    print(
        f"{DIM}Colours are set for a {ui.THEME or 'dark'} terminal; "
        f"/theme light or /theme dark changes that.{RESET}"
    )
    while True:
        menu = entries()
        ready = [i for i, entry in enumerate(menu) if entry.ready]
        if not any(entry.ready for entry in menu):
            print(
                f"{YELLOW}Nothing is ready yet; each choice says what it needs.{RESET}"
            )
        idx = ui.pick_from_list(
            "Welcome to Wrencode. How do you want to start?",
            [entry.label for entry in menu],
            labels=_table([(entry.label, entry.note) for entry in menu]),
            initial_index=ready[0] if ready else 0,
            escape="leaves",
        )
        if idx is None:
            _later()
            raise SystemExit(0)
        if menu[idx].action():
            return
        print()
