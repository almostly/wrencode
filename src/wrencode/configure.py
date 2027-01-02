"""Select backends and models and manage saved configuration.

Backend and model selection for wrencode: the first-run chooser, /configure, /model,
API-key prompts and verification, model lists, and the saved config in ~/.wrencode.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import backends, ui
from .auth import manager
from .providers import responses
from .transport import open_url
from .ui import BLUE, DIM, RED, RESET, YELLOW

CUSTOM_MODEL_OPTION = "— type a custom model id —"
_MLX_UNCHANGED = object()


@dataclass
class ModelDiscovery:
    """Models reported by a server, separate from suggested picker defaults."""

    models: list[str]
    reachable: bool
    error: str = ""
    sizes: dict[str, int] = field(default_factory=dict)  # bytes on disk, if told


def catalog_endpoint(address: str) -> str:
    """Display only a valid endpoint's scheme, hostname and validated port."""
    try:
        parsed = urllib.parse.urlsplit(address)
        authority = parsed.netloc.rsplit("@", 1)[-1]
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or "%" in authority
            or any(char.isspace() or not char.isprintable() for char in address)
        ):
            return "(invalid endpoint)"
        # Accessing port validates it, including out-of-range values.
        port = parsed.port
        host = parsed.hostname
        if ":" in host:
            host = f"[{host}]"
        authority = f"{host}:{port}" if port is not None else host
        return urllib.parse.urlunsplit((parsed.scheme, authority, "", "", ""))
    except ValueError:
        return "(invalid endpoint)"


def catalog_error(error: str) -> str:
    """Summarize known failures without echoing possibly credential-bearing text."""
    if status := re.search(r"\bHTTP [1-5]\d{2}\b", error):
        code = status.group()
        if code in {"HTTP 401", "HTTP 403"}:
            return f"server refused the request: rejected the key ({code})"
        return f"server returned {code}"
    if error == "malformed model catalog":
        return error
    lowered = error.lower()
    for phrase, summary in (
        ("connection refused", "connection refused"),
        ("timed out", "connection timed out"),
        ("timeout", "connection timed out"),
        ("name or service not known", "hostname could not be resolved"),
        ("nodename nor servname", "hostname could not be resolved"),
        ("name resolution", "hostname could not be resolved"),
        ("certificate verify failed", "TLS certificate verification failed"),
        ("invalid ipv6", "invalid endpoint URL"),
        ("invalid url", "invalid endpoint URL"),
        ("port could not be cast", "invalid endpoint port"),
        ("port out of range", "invalid endpoint port"),
    ):
        if phrase in lowered:
            return summary
    return "catalog request failed" if error else ""


def catalog_response_next_step(error: str) -> str:
    """Give recovery advice for a server response, or leave transport advice open."""
    summary = catalog_error(error)
    if summary.startswith("server refused"):
        return "Next step: check the configured API key."
    if summary.startswith("server returned"):
        return "Next step: check the server configuration and HTTP status."
    if summary == "malformed model catalog":
        return "Next step: check the server's model catalog response format."
    return ""


# -----------------------------------------------------------------------------------------------
# Backend selection & config persistence
# -----------------------------------------------------------------------------------------------
def is_frozen() -> bool:
    """Set true when running as a PyInstaller standalone binary."""
    return bool(getattr(sys, "frozen", False))


def available_backends() -> list[str]:
    """Backends offerable in the current runtime.

    The standalone binary can't bundle the ML stack, so local-ml backends
    (mlx/transformers) are only offered from a source install. MLX is further
    limited to Apple Silicon.
    """
    return [
        name
        for name, spec in backends.BACKEND_SPECS.items()
        if name != "chatgpt"
        and not (spec["kind"] == "agent-sdk" and is_frozen())
        and not (
            spec["kind"] == "local-ml"
            and (
                is_frozen()
                or (
                    name == "mlx"
                    and not (
                        platform.system() == "Darwin" and platform.machine() == "arm64"
                    )
                )
            )
        )
    ]


# Optional packages a choice needs before it can work: the modules to look for
# and the extra that brings them.
_NEEDS: dict[str, tuple[tuple[str, ...], str]] = {
    "chatgpt": (("jwt", "keyring", "filelock"), "chatgpt"),
    "mlx": (("mlx_lm",), "mlx"),
    "transformers": (("transformers", "torch"), "transformers"),
    backends.AGENT_SDK_BACKEND: (("claude_agent_sdk",), "agent-sdk"),
}


def missing_packages(backend: str) -> str:
    """Return how to install what a backend needs, or "" when it is all there.

    Looks for the modules without importing them, so it is quick and loads
    nothing heavy.
    """
    import importlib.util

    modules, extra = _NEEDS.get(backend, ((), ""))
    try:
        missing = [m for m in modules if importlib.util.find_spec(m) is None]
    except (ImportError, ValueError):
        missing = list(modules)
    if not missing:
        return ""
    command = f"pip install 'wrencode[{extra}]'"
    if is_frozen():
        return (
            "This needs Python packages the standalone program does not carry. "
            f"Install Wrencode with Python to use it: {command}"
        )
    return f"This needs an optional package. Install it with: {command}"


# Backends whose model list, this run, came from the provider and not from the
# built-in fallback. Only then is it known which names the provider still has.
_LIVE: set[str] = set()

# What to offer first from a long live list, by backend: one pattern per family,
# most useful first. The newest plain model of each family is suggested. A
# pattern names a family and never a version, so nothing here goes stale when
# a model is retired; it can only stop matching, and then it is left out.
_FAMILIES: dict[str, tuple[str, ...]] = {
    "openrouter": (
        r"anthropic/claude-haiku-",
        r"anthropic/claude-sonnet-",
        r"openai/gpt-\d[\d.]*-mini$",
        r"openai/gpt-\d[\d.]*$",
        r"google/gemini-[\d.]+-flash$",
        r"google/gemini-[\d.]+-pro$",
        r"deepseek/deepseek-",
        r"qwen/qwen",
        r"meta-llama/llama-",
    ),
    "openai": (r"gpt-\d[\d.]*-mini$", r"gpt-\d[\d.]*$", r"gpt-\d[\d.]*-nano$"),
    "anthropic": (r"claude-sonnet-", r"claude-opus-", r"claude-haiku-"),
}
_FAMILIES[backends.AGENT_SDK_BACKEND] = _FAMILIES["anthropic"]
_VARIANT = re.compile(r":|preview|beta|exp\b|latest|free", re.IGNORECASE)
# Models that are not for holding a conversation with tools, whatever family
# they belong to: safety classifiers, embedders and the like. Never suggested.
_NOT_AN_AGENT = re.compile(
    r"guard|moderation|safety|classif|embed|rerank", re.IGNORECASE
)
# Models each provider's own list says cannot call tools. Never suggested.
_NO_TOOLS: dict[str, set[str]] = {}
LONG_LIST = 12  # more models than this are offered as a short list first


def _without_tools(entries: list[Any]) -> list[str] | None:
    """Name the models a catalog says cannot call tools; None if it does not say.

    OpenRouter, and catalogs in its format, give each model a
    `supported_parameters` list; one without "tools" cannot run an agent.
    """
    told = [
        m
        for m in entries
        if isinstance(m, dict) and isinstance(m.get("supported_parameters"), list)
    ]
    if not told:
        return None
    return sorted(
        str(m["id"])
        for m in told
        if m.get("id") and "tools" not in m["supported_parameters"]
    )


def suggested_models(backend: str, models: list[str]) -> list[str]:
    """Pick the few models worth offering first, all taken from `models`.

    For each family the backend lists, the newest plain one: highest version
    numbers, then the shortest name, with previews and priced variants used
    only when a family has nothing else. Safety classifiers and other models
    that are not agents, and models the provider says cannot call tools, are
    never suggested; they stay in the full list.
    """
    unfit = _NO_TOOLS.get(backend, set())
    models = [m for m in models if m not in unfit and not _NOT_AN_AGENT.search(m)]

    def newest(ids: list[str]) -> str:
        """Return the id with the highest version, shortest name on a tie."""
        return max(
            ids,
            key=lambda m: ([int(n) for n in re.findall(r"\d+", m)], -len(m)),
        )

    picked: list[str] = []
    for pattern in _FAMILIES.get(backend, ()):
        family = [m for m in models if re.match(pattern, m)]
        plain = [m for m in family if not _VARIANT.search(m)]
        if family and (choice := newest(plain or family)) not in picked:
            picked.append(choice)
    return picked


def _read_models_cache(cache: pathlib.Path) -> list[str] | None:
    """Return cached model ids if the cache file is fresh (<24h), else None."""
    if not cache.exists():
        return None
    with contextlib.suppress(Exception):
        age = time.time() - cache.stat().st_mtime
        if age < 86400:
            cached = json.loads(cache.read_text())
            if (
                isinstance(cached, list)
                and cached
                and all(isinstance(m, str) for m in cached)
            ):
                return cached
    return None


def _tools_cache(cache: pathlib.Path) -> pathlib.Path:
    """Name the file, beside a model cache, listing models that cannot call tools."""
    return cache.with_name(cache.stem + "-no-tools.json")


def _write_models_cache(cache: pathlib.Path, ids: list[str]) -> None:
    """Persist model ids for the next configure session."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(ids, indent=2))
    os.chmod(cache, 0o600)


def _catalog_price(entry: dict[str, Any]) -> list[float] | None:
    """[input, output, cache_read, cache_write] per million tokens from a catalog entry.

    OpenRouter (and catalogs in its format) list `pricing` in USD per token as
    strings: prompt, completion, and optionally input_cache_read and
    input_cache_write. Missing cache rates count as the input rate.
    """
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        return None
    try:
        inp = float(pricing.get("prompt")) * 1e6
        out = float(pricing.get("completion")) * 1e6
        read = pricing.get("input_cache_read")
        write = pricing.get("input_cache_write")
        rates = [
            inp,
            out,
            float(read) * 1e6 if read is not None else inp,
            float(write) * 1e6 if write is not None else inp,
        ]
    except (TypeError, ValueError):
        return None
    if any(r < 0 for r in rates):
        return None
    return [round(r, 6) for r in rates]


def _save_catalog_prices(backend: str, entries: list[Any]) -> int:
    """Merge the prices a /models catalog lists into prices.json; returns how many."""
    found = {
        f"{backend}/{m['id']}": rates
        for m in entries
        if isinstance(m, dict) and m.get("id") and (rates := _catalog_price(m))
    }
    if not found:
        return 0
    path = backends.PRICES_FILE
    saved: dict[str, Any] = {}
    with contextlib.suppress(OSError, ValueError):
        loaded = json.loads(path.read_text())
        if isinstance(loaded, dict):
            saved = loaded
    saved.update(found)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2, sort_keys=True))
    os.chmod(path, 0o600)
    return len(found)


# Providers whose public model list gives a price for each model, in
# OpenRouter's format. The list is read without a key.
_PRICED_CATALOGS = {
    "openrouter": "https://openrouter.ai/api/v1/models",
    "nanogpt": "https://nano-gpt.com/api/v1/models",
}
_TOKEN_RATES = ("prompt", "completion", "input_cache_read", "input_cache_write")
# Charged only for something wrencode never asks these providers for: a web
# search by the provider, images, audio, or a cache kept for an hour.
_NOT_ASKED_FOR = frozenset(
    {
        "web_search",
        "image",
        "image_token",
        "image_output",
        "audio",
        "audio_output",
        "input_audio_cache",
        "input_cache_write_1h",
    }
)
_OVERRIDE_CONDITIONS = frozenset(
    {"min_prompt_tokens", "utc_days", "utc_start", "utc_end"}
)


def _rate(value: Any) -> float | None:
    """Return a listed price as a plain non-negative number, or None if it is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if (
        number == 0
        and isinstance(value, str)
        and re.search(r"[1-9]", value.lower().split("e")[0])
    ):
        return None  # a positive price too small to hold must not become free
    return number if 0 <= number < float("inf") else None


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing one that gives the same field twice."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("a field is given twice")
    return fields


def _trusted_rates(pricing: Any) -> list[float] | str:
    """Read one model's listed prices, or say why they cannot be trusted.

    Returns [input, output, cache_read, cache_write] in USD per million
    tokens, each the highest the list allows, so a limit stops early and
    never late. Anything that could be charged and is not understood here
    refuses: a limit resting on a guess is worse than none.
    """
    if not isinstance(pricing, dict):
        return "no prices are listed for it"
    cards = [pricing]
    overrides = pricing.get("overrides", [])
    if not isinstance(overrides, list):
        return "its other rates are not in a form that can be read"
    for card in overrides:
        # Another rate card, by time of day or above a prompt size.
        if not isinstance(card, dict) or not set(card) <= (
            _OVERRIDE_CONDITIONS | set(_TOKEN_RATES)
        ):
            return "it has rates under conditions that are not understood here"
        cards.append(card)
    highest: dict[str, float] = {}
    for card in cards:
        for name in _TOKEN_RATES:
            if name in card:
                if (rate := _rate(card[name])) is None:
                    return f"its {name} price is not a plain number"
                highest[name] = max(highest.get(name, 0.0), rate)
    if "prompt" not in pricing or "completion" not in pricing:
        return "its input or output price is missing"
    for name, value in pricing.items():
        if name in _TOKEN_RATES or name == "overrides":
            continue
        rate = _rate(value)
        if rate is None:
            return f"its {name} price is not a plain number"
        if name == "internal_reasoning":
            # Reasoning is costed here as output, so it may not cost more.
            if rate > highest["completion"]:
                return "reasoning is charged above the output price"
        elif rate and name not in _NOT_ASKED_FOR:
            return f"it also charges for {name}, which is not counted here"
    inp = highest["prompt"]
    # A cache rate the model's own card leaves out is the input rate.
    cached = [
        highest[name] if name in pricing else max(highest.get(name, 0.0), inp)
        for name in ("input_cache_read", "input_cache_write")
    ]
    # Per token to per million, never rounded down to nothing.
    rates = [rate * 1e6 for rate in (inp, highest["completion"], *cached)]
    return rates if max(rates) < float("inf") else "a price is too large to count"


def capped_run_price() -> tuple[backends.Price | None, str]:
    """Return the price a run with a spending limit can rest on, or why there is none.

    One rule: the run starts only with a price that can be trusted.
    WRENCODE_PRICE, when set, is that price. Otherwise, for a provider with a
    public price list, the model's price is read from the list now, without a
    key: not from an earlier save, and not from the built-in table by a
    partial name. Other providers keep their saved or built-in price.
    """
    backend, model = backends.BACKEND, backends.MODEL
    name = ui.visible(f"{backend}/{model}")
    fix = 'Set WRENCODE_PRICE="input,output" (USD per million tokens) to give one.'
    if os.environ.get("WRENCODE_PRICE", "").strip():
        price = backends.price_for()
        return price, "" if price else f"WRENCODE_PRICE is not a valid price. {fix}"
    url = _PRICED_CATALOGS.get(backend)
    if url is None:
        price = backends.price_for()
        return price, "" if price else f"no price is known for {name}. {fix}"
    if backends.BACKEND_SPECS[backend]["api_base"] != backends.API_BASE:
        return None, (
            f"{name} is reached at another address, so the provider's public "
            f"price list does not apply. {fix}"
        )
    try:
        with open_url(urllib.request.Request(url), timeout=15) as resp:
            # Numbers stay as written, so one too small to hold is seen as such.
            entries = json.load(resp, object_pairs_hook=_no_repeats, parse_float=str)[
                "data"
            ]
        found = [e for e in entries if isinstance(e, dict) and e.get("id") == model]
    except Exception:  # whatever went wrong, there is no price to trust
        return None, f"the provider's price list could not be read for {name}. {fix}"
    if len(found) != 1:
        why = "lists it more than once" if found else "does not list it"
        return None, f"the provider's price list {why}: {name}. {fix}"
    rates = _trusted_rates(found[0].get("pricing"))
    if isinstance(rates, str):
        return None, f"the listed price of {name} cannot be used: {rates}. {fix}"
    return backends._price_from_rates(rates, f"{backend} price list"), ""


def _api_key_for_backend(backend: str) -> str:
    """Resolve an API key for model fetches without requiring BACKEND == backend."""
    # The session's key first: it is the one that was chosen and checked.
    if backend == backends.BACKEND and backends.API_KEY:
        return backends.API_KEY
    if env_key := backends._env_api_key(backend):
        return env_key
    cfg = backends.load_config()
    if cfg.get("backend") == backend:
        return backends.saved_key(cfg, backend)
    return ""


def _workspace_id_for_anthropic() -> str:
    """Resolve Anthropic workspace id: the session's, else env > saved config.

    A session on an Anthropic backend has already settled its workspace, for a
    named connection included, and the model list must ask with that one: not
    with the default account's saved workspace.
    """
    if backends.BACKEND in backends.ANTHROPIC_KEY_BACKENDS:
        return backends.ANTHROPIC_WORKSPACE_ID
    if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        return os.environ["ANTHROPIC_WORKSPACE_ID"]
    if backends.ANTHROPIC_WORKSPACE_ID:
        return backends.ANTHROPIC_WORKSPACE_ID
    return backends.load_config().get("anthropic_workspace_id", "")


def _fetch_hosted_models(
    backend: str, url: str, cache: pathlib.Path, label: str
) -> list[str]:
    """Fetch an OpenAI-style /models list for a hosted backend, with a 24h local cache."""
    fallback = list(backends.BACKEND_MODELS.get(backend, []))
    cached = _read_models_cache(cache)
    if cached is not None:
        _LIVE.add(backend)
        # Kept beside the ids: what the same answer said about tool support.
        # Missing, damaged or older than a day, it says nothing.
        unfit = _read_models_cache(_tools_cache(cache))
        _NO_TOOLS[backend] = set(unfit or ())
        return cached

    key = _api_key_for_backend(backend)
    if not key:
        return fallback

    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
        with open_url(req, timeout=15) as resp:
            data = json.load(resp)
        entries = data.get("data", [])
        ids = sorted(m.get("id", "") for m in entries if m.get("id"))
        if ids:
            _LIVE.add(backend)
            _write_models_cache(cache, ids)
            _save_catalog_prices(backend, entries)
            if (unfit := _without_tools(entries)) is not None:
                _NO_TOOLS[backend] = set(unfit)
                _write_models_cache(_tools_cache(cache), unfit)
        return ids or fallback
    except Exception as err:  # any failure falls back to the built-in list
        print(f"{YELLOW}Could not fetch {label} models: {err}{RESET}")
        return fallback


def fetch_anthropic_models() -> list[str]:
    """Fetch Anthropic model ids from GET /v1/models (newest first), with a 24h cache."""
    fallback = list(backends.BACKEND_MODELS.get("anthropic", []))
    cached = _read_models_cache(backends.ANTHROPIC_MODELS_CACHE)
    if cached is not None:
        _LIVE.update(backends.ANTHROPIC_KEY_BACKENDS)
        return cached

    key = _api_key_for_backend(
        backends.BACKEND
        if backends.BACKEND in backends.ANTHROPIC_KEY_BACKENDS
        else "anthropic"
    )
    if not key:
        return fallback

    headers = backends._anthropic_headers(
        api_key=key, workspace_id=_workspace_id_for_anthropic()
    )
    try:
        ids: list[str] = []
        after: str | None = None
        while True:
            query = urllib.parse.urlencode(
                {"limit": "1000", **({"after_id": after} if after else {})}
            )
            req = urllib.request.Request(
                f"https://api.anthropic.com/v1/models?{query}", headers=headers
            )
            with open_url(req, timeout=15) as resp:
                data = json.load(resp)
            page = [m["id"] for m in data.get("data", []) if m.get("id")]
            ids.extend(page)
            if not data.get("has_more") or not data.get("last_id"):
                break
            after = data["last_id"]
        if ids:
            _LIVE.update(backends.ANTHROPIC_KEY_BACKENDS)
            _write_models_cache(backends.ANTHROPIC_MODELS_CACHE, ids)
        return ids or fallback
    except Exception as err:  # any failure falls back to the built-in list
        print(f"{YELLOW}Could not fetch Anthropic models: {err}{RESET}")
        return fallback


def fetch_openai_models() -> list[str]:
    """Fetch OpenAI chat-oriented model ids from GET /v1/models, with a 24h cache."""
    fallback = list(backends.BACKEND_MODELS.get("openai", []))
    cached = _read_models_cache(backends.OPENAI_MODELS_CACHE)
    if cached is not None:
        _LIVE.add("openai")
        return cached

    key = _api_key_for_backend("openai")
    if not key:
        return fallback

    # /v1/models also lists embeddings, audio, images, etc. — keep chat-ish ids.
    skip_substrings = (
        "embedding",
        "whisper",
        "tts",
        "dall-e",
        "moderation",
        "transcribe",
        "realtime",
        "audio",
        "image",
        "search",
        "babbage",
        "davinci",
        "curie",
        "ada",
    )
    try:
        req = urllib.request.Request(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        with open_url(req, timeout=15) as resp:
            data = json.load(resp)
        ids = sorted(
            m["id"]
            for m in data.get("data", [])
            if m.get("id") and not any(s in m["id"].lower() for s in skip_substrings)
        )
        if ids:
            _LIVE.add("openai")
            _write_models_cache(backends.OPENAI_MODELS_CACHE, ids)
        return ids or fallback
    except Exception as err:  # any failure falls back to the built-in list
        print(f"{YELLOW}Could not fetch OpenAI models: {err}{RESET}")
        return fallback


def fetch_openrouter_models() -> list[str]:
    """Fetch OpenRouter model ids, with a 24h local cache."""
    return _fetch_hosted_models(
        "openrouter",
        "https://openrouter.ai/api/v1/models",
        backends.OPENROUTER_MODELS_CACHE,
        "OpenRouter",
    )


def fetch_nanogpt_models() -> list[str]:
    """Fetch NanoGPT model ids, with a 24h local cache."""
    return _fetch_hosted_models(
        "nanogpt",
        "https://nano-gpt.com/api/v1/models",
        backends.NANOGPT_MODELS_CACHE,
        "NanoGPT",
    )


def discover_ollama_models(host: str = "", timeout: float = 5) -> ModelDiscovery:
    """Probe Ollama's catalog without substituting defaults or printing warnings."""
    base = host.rstrip("/") or backends.ollama_host()
    try:
        with open_url(f"{base}/api/tags", timeout=timeout) as resp:
            data = json.load(resp)
        names = backends._catalog_model_ids(data, "models", "name")
        sizes = {
            entry["name"]: entry["size"]
            for entry in data["models"]
            if isinstance(entry.get("size"), int)
        }
        return ModelDiscovery(names, True, sizes=sizes)
    except urllib.error.HTTPError as err:
        err.close()
        return ModelDiscovery([], False, f"HTTP {err.code}")
    except (json.JSONDecodeError, UnicodeError):
        return ModelDiscovery([], False, "malformed model catalog")
    except Exception as err:  # discovery must not substitute suggested models
        return ModelDiscovery([], False, str(err) or "catalog request failed")


def fetch_ollama_models() -> list[str]:
    """Return reported Ollama models or the suggested default for the picker."""
    discovery = discover_ollama_models()
    if not discovery.reachable:
        address = catalog_endpoint(backends.ollama_host())
        print(
            f"{YELLOW}Could not fetch Ollama models at "
            f"{address}: "
            f"{catalog_error(discovery.error)}{RESET}"
        )
        step = catalog_response_next_step(discovery.error) or (
            f"Next step: check the Ollama server at {address} and the connection."
        )
        print(f"{DIM}{step}{RESET}")
    return discovery.models or [backends.BACKEND_SPECS["ollama"]["model"]]


def discover_openai_compatible_models() -> ModelDiscovery:
    """Adapt the server catalog probe without changing backend model loading."""
    models, error = backends._list_openai_compatible_models()
    return ModelDiscovery(models, not bool(error), error)


def fetch_openai_compatible_models() -> list[str]:
    """Return the model ids an openai-compatible server serves, or [] if unavailable."""
    return discover_openai_compatible_models().models


def list_models_for_backend(backend: str) -> list[str]:
    """Return selectable models for a backend (includes a custom-id option)."""
    spec = backends.BACKEND_SPECS[backend]
    _LIVE.discard(backend)  # set again below if the provider answers
    if backend == "chatgpt":
        return responses.models()
    if backend in backends.ANTHROPIC_KEY_BACKENDS:
        models = fetch_anthropic_models()
    elif backend == "openai":
        models = fetch_openai_models()
    elif backend == "openrouter":
        models = fetch_openrouter_models()
    elif backend == "nanogpt":
        models = fetch_nanogpt_models()
    elif backend == "ollama":
        models = fetch_ollama_models()
    elif backend == "openai-compatible":
        models = fetch_openai_compatible_models()
    else:
        models = list(backends.BACKEND_MODELS.get(backend, [spec["model"]]))

    if not models:
        models = [spec["model"]] if spec["model"] else []
    models = list(dict.fromkeys(models))
    current = backends.MODEL if backend == backends.BACKEND else spec["model"]
    # A model the user chose is always offered. The built-in default is not
    # added to a list the provider just sent without it: it has been retired
    # there, and choosing it would only fail at the first message.
    retired = backend in _LIVE and current == spec["model"]
    if current and current not in models and not retired:
        models.insert(0, current)
    if CUSTOM_MODEL_OPTION not in models:
        models.append(CUSTOM_MODEL_OPTION)
    return models


def _prompt_api_key_if_needed(
    backend: str, existing: dict[str, str], cfg: dict[str, str]
) -> None:
    """Prompt for an API key when switching to a hosted backend."""
    spec = backends.BACKEND_SPECS[backend]
    if spec["kind"] == "aws":
        # Bedrock uses AWS environment credentials, not a saved key.
        ak, sk, _ = backends._aws_credentials()
        if ak and sk:
            ui.print_system(
                f"✓ Using AWS credentials from environment @ {backends._aws_region()}"
            )
        else:
            print(
                f"{YELLOW}Bedrock uses your AWS credentials — set AWS_ACCESS_KEY_ID, "
                f"AWS_SECRET_ACCESS_KEY, and AWS_REGION.{RESET}"
            )
        return
    if spec["kind"] not in backends.KEYED_KINDS:
        return
    key_env = spec["key_env"]
    if os.environ.get(key_env):
        _warn_saved_key_goes(backend, existing)
        key = _ask_key(
            f"{BLUE}❯{RESET} {key_env} found in environment. "
            "Enter to use it, or paste a new key (input hidden): "
        )
        _use_entered_key(key_env, key, cfg)
        return
    saved_key = (
        backends.saved_key(existing, backend)
        if existing.get("backend") == backend
        else ""
    )
    keep_hint = " (leave blank to keep saved key)" if saved_key else ""
    key = _ask_key(f"{BLUE}❯{RESET} {key_env}{keep_hint} (input hidden): ")
    if key:
        _use_entered_key(key_env, key, cfg)
    elif saved_key:
        cfg["api_key"] = saved_key
        ui.print_system(f"✓ Keeping saved {key_env}")


def _warn_saved_key_goes(backend: str, existing: dict[str, str]) -> None:
    """Say, before a key is asked for, what choosing the environment's key removes."""
    key_env = backends.BACKEND_SPECS[backend].get("key_env", "")
    env_key = os.environ.get(key_env, "") if key_env else ""
    saved = existing.get("api_key", "")
    if (
        env_key
        and saved
        and saved != env_key
        and _same_provider(existing.get("backend", ""), backend)
    ):
        print(
            f"{YELLOW}A different key is saved in {backends.CONFIG_FILE}. "
            f"Using the one from {key_env} removes it from that file.{RESET}"
        )


def _ask_key(prompt: str) -> str:
    """Read a key unseen. Escape leaves the whole step, as Ctrl+C does."""
    key = ui.ask_secret(prompt)
    if key is None:
        raise EOFError
    return key


def _use_entered_key(key_env: str, key: str, cfg: dict[str, str]) -> None:
    """Record the key given at any key prompt, the first or a retry.

    Nothing, or the environment's own key pasted, means the environment's key:
    it is used from there and never written to the file, and a key saved
    earlier to stand in for it is dropped. Any other key is saved, and beats a
    different one in the environment or .env.
    """
    env_key = os.environ.get(key_env, "")
    if env_key and key in ("", env_key):
        cfg["api_key"] = cfg["api_key_overrides_env"] = ""
        ui.print_system(f"✓ Using {key_env} from environment")
        return
    cfg["api_key"] = key
    cfg["api_key_overrides_env"] = ""
    if env_key:
        cfg["api_key_overrides_env"] = "1"
        ui.print_system(
            f"✓ Saved key will be used instead of {key_env} from the environment"
        )


def _prompt_anthropic_workspace_if_needed(
    existing: dict[str, str], cfg: dict[str, str]
) -> None:
    """Prompt for anthropic-workspace-id when using a multi-workspace API key."""
    if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        ui.print_system("✓ Using ANTHROPIC_WORKSPACE_ID from environment")
        return
    saved = (
        existing.get("anthropic_workspace_id", "")
        if existing.get("backend") in backends.ANTHROPIC_KEY_BACKENDS
        else ""
    )
    keep_hint = (
        " (leave blank to keep saved)"
        if saved
        else " (optional; required for multi-workspace keys)"
    )
    raw = ui.ask_text(f"{BLUE}❯{RESET} Anthropic workspace id{keep_hint}: ")
    if raw is None:
        raise EOFError  # Escape leaves the whole step, as at the key prompt
    if raw:
        cfg["anthropic_workspace_id"] = raw
    elif saved:
        cfg["anthropic_workspace_id"] = saved
        ui.print_system("✓ Keeping saved Anthropic workspace id")
    else:
        # Clear a stale value if the user left it blank on a fresh anthropic setup.
        cfg.pop("anthropic_workspace_id", None)


# Saved settings that belong to one provider: its key, whether that key comes
# before the environment's, its workspace, its server, its model.
_PROVIDER_SETTINGS = (
    "api_key",
    "api_key_for",
    "api_key_overrides_env",
    "anthropic_workspace_id",
    "ollama_host",
    "model",
)


def _same_provider(one: str, other: str) -> bool:
    """Whether two backends use the same account and key."""
    shared = backends.ANTHROPIC_KEY_BACKENDS
    return one == other or (one in shared and other in shared)


_KEY_SETTINGS = ("api_key", "api_key_for", "api_key_overrides_env")


def _session_snapshot(backend: str) -> Callable[[], None]:
    """Note the whole session state now; the result puts it back.

    The one restore used around a provider switch: every backend setting of
    the session, and the environment's key for the backend being tried, which
    a key prompt may have been answered into.
    """
    state = {k: v for k, v in vars(backends).items() if k.isupper()}
    key_env = backends.BACKEND_SPECS.get(backend, {}).get("key_env", "") or ""
    env_key = os.environ.get(key_env) if key_env else None

    def restore() -> None:
        """Put the session back exactly as it was noted.

        The caller keeps interrupts away meanwhile, with _interrupt_guard().
        """
        if key_env:
            if env_key is None:
                os.environ.pop(key_env, None)
            else:
                os.environ[key_env] = env_key
        vars(backends).update(state)

    return restore


def _interrupt_guard() -> Any:
    """Return the guard that keeps Ctrl-C from splitting a change of several things.

    The one used for changing the open conversation. It starts out holding an
    interrupt back and delivers it when its block ends. While it is in place
    it lets one interrupt through at most, which is what a restore relies on:
    once one has been caught, or interrupts are held, nothing can stop it.
    """
    from .app import _Transition  # app imports this module

    return _Transition()


def _merged(cfg: dict[str, str], saved: dict[str, str]) -> dict[str, str]:
    """Return the config file as it will be once `cfg` is saved over `saved`.

    This is the one place a choice is resolved. The key check, the model list,
    the running session and the file all come from its result, so the key that
    was checked is the key a later start uses.
    """
    if not _same_provider(saved.get("backend", ""), cfg.get("backend", "")):
        saved = {k: v for k, v in saved.items() if k not in _PROVIDER_SETTINGS}
    elif saved.get("api_key") and not backends.saved_key(saved, cfg.get("backend", "")):
        # A key the file holds for another provider is not this choice's key:
        # it is not carried along, so it cannot be checked, used or re-marked.
        saved = {k: v for k, v in saved.items() if k not in _KEY_SETTINGS}
    merged = {**saved, **cfg}
    # An empty answer clears what was saved: a blank workspace id, and a key or
    # its override when the environment's key was chosen instead.
    for name in ("anthropic_workspace_id", "api_key", "api_key_overrides_env"):
        if name in cfg and not cfg[name]:
            merged.pop(name, None)
    # Every write of the file passes here, so this holds whatever prompt or
    # caller a key came from: the environment's key stays in the environment.
    # Only a key that is part of this choice is judged. A change that is not
    # about the key, such as /model, leaves a saved key and its override alone.
    spec = backends.BACKEND_SPECS.get(merged.get("backend", ""), {})
    env_key = os.environ.get(spec.get("key_env", "") or "", "")
    if env_key and cfg.get("api_key") == env_key:
        del merged["api_key"]
        merged.pop("api_key_overrides_env", None)
    # A key is saved with the provider it is for, so that it can never be read
    # as another provider's, whatever happens to the rest of the file later.
    # The mark is set when a key is part of the choice, which is when it has
    # been entered or confirmed for this provider. A key from an older version
    # that merely stays in the file stays unmarked: nothing here vouches for it.
    if not merged.get("api_key"):
        merged.pop("api_key_for", None)
    elif cfg.get("api_key"):
        merged["api_key_for"] = backends.key_owner(merged["backend"])
    return merged


NOT_THIS_SESSIONS = (
    "The saved default is not for this session's provider, key, server or "
    "workspace, so it was left as it is."
)


def _file_describes_session(saved: dict[str, str]) -> bool:
    """Whether a start from the saved file would give exactly this session.

    The same provider, key, server and workspace. It would not when the
    session was started another way (BACKEND, a connection, something only in
    this shell) or when another session has saved something else since. Then
    a change made here is not a change to that saved default.
    """
    if saved.get("backend") != backends.BACKEND:
        return False
    mine = {k: v for k, v in vars(backends).items() if k.isupper()}
    try:
        backends.apply_backend(
            saved["backend"],
            saved.get("model", ""),
            backends.saved_key(saved, saved["backend"]),
            anthropic_workspace_id=saved.get("anthropic_workspace_id", ""),
            saved_host=saved.get("ollama_host", ""),
            saved=saved,
        )
        theirs = {k: v for k, v in vars(backends).items() if k.isupper()}
    except ValueError:
        return False
    finally:
        vars(backends).update(mine)
    same = ("API_KEY", "API_BASE", "ANTHROPIC_WORKSPACE_ID", "AWS_REGION")
    return all(theirs.get(k) == mine.get(k) for k in same)


def persist_backend_choice(
    cfg: dict[str, str], existing: dict[str, str] | None = None
) -> bool:
    """Merge cfg into saved config and apply module-level backend globals.

    Settings saved for another provider are dropped first, so one provider's
    key is never applied, sent or saved for another. What stays is what this
    choice brings, and anything not tied to a provider.

    `existing` is the saved config the choice was made and checked against.
    Its provider settings are the ones merged, so another session saving in
    the meantime cannot put a key here that was not the one checked; settings
    that are not about a provider are taken from the file as it is now.

    Returns whether the file was written. When it could not be, the choice is
    in use for this session and the user is told it was not saved.
    """
    # Waiting for the settings lock can be interrupted. From the moment the
    # lock is had, the file and the session change together: an interrupt in
    # between waits, and is raised once they agree.
    guard = _interrupt_guard()
    with guard:
        guard.release()
        return _persist_guarded(cfg, existing, guard)


def _persist_guarded(
    cfg: dict[str, str], existing: dict[str, str] | None, guard: Any
) -> bool:
    """Do persist_backend_choice's work; `guard` holds interrupts once it starts."""
    restore = _session_snapshot(cfg.get("backend", ""))
    applied = False
    # The profile file is read here, where Ctrl-C still works, and not again
    # below: nothing that can wait on a file happens while interrupts are held.
    profile = backends.load_profile(os.environ.get("WRENCODE_PROFILE", ""))

    def change(saved: dict[str, str]) -> dict[str, str]:
        """Merge into the file as it is now, and apply.

        A choice the profile rejects is neither kept nor saved.
        """
        nonlocal applied
        guard.hold()
        if existing is not None:
            ours = ("backend", *_PROVIDER_SETTINGS)
            saved = {
                **{k: v for k, v in saved.items() if k not in ours},
                **{k: v for k, v in existing.items() if k in ours},
            }
        merged = _merged(cfg, saved)

        def apply() -> None:
            """Set the backend globals from the merged choice, validating it."""
            backends.apply_backend(
                merged["backend"],
                merged.get("model", ""),
                backends.saved_key(merged, merged["backend"]),
                anthropic_workspace_id=merged.get("anthropic_workspace_id", ""),
                saved_host=merged.get("ollama_host", ""),
                saved=merged,  # judged by what is about to be saved
                profile=profile,
            )

        if override := os.environ.pop("MODEL", ""):
            # MODEL would stand in for the choice and hide it from the profile
            # check, so what is about to be saved is checked on its own first.
            try:
                apply()
            finally:
                os.environ["MODEL"] = override
        apply()
        applied = True
        return merged

    try:
        backends.update_config(change)
    except OSError as err:
        if not applied:  # the lock could not be had: still use the choice
            try:
                change(backends.load_config())
            except BaseException:
                restore()
                raise
        print(
            f"{YELLOW}Could not save to {backends.CONFIG_FILE}: {err}. "
            f"The choice is in use for this session only.{RESET}"
        )
        return False
    except BaseException:
        restore()  # an interrupt while waiting for the lock included
        raise
    return True


def verify_api_key() -> tuple[str, str]:
    """Probe the current backend with API_KEY to see if the key actually works.

    Returns (state, detail): "ok" (accepted), "invalid" (rejected by the
    service), or "unknown" (couldn't reach it — network/timeout). Local
    backends and missing keys short-circuit to "ok"/"invalid" without a call.
    """
    spec = backends.BACKEND_SPECS[backends.BACKEND]
    if spec["kind"] == "aws":
        # Probe Bedrock's control plane (ListFoundationModels) with a signed
        # GET: confirms the AWS creds + region work without invoking a model.
        ak, sk, _ = backends._aws_credentials()
        if not (ak and sk):
            return ("invalid", "no AWS credentials")
        region = backends._aws_region()
        url = f"https://bedrock.{region}.amazonaws.com/foundation-models"
        try:
            headers = backends._sigv4_signed_headers("GET", url, b"", "bedrock", region)
            req = urllib.request.Request(url, headers=headers, method="GET")
            with open_url(req, timeout=10) as resp:
                resp.read(1)
            return ("ok", "")
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                return ("invalid", f"HTTP {err.code}")
            return ("unknown", f"HTTP {err.code}")
        except Exception as err:  # verification is advisory
            return ("unknown", str(err))
    if spec["kind"] not in backends.KEYED_KINDS:
        return ("ok", "")
    if not backends.API_KEY:
        return ("invalid", "no key")
    anthropic_probe = (
        "https://api.anthropic.com/v1/models",
        backends._anthropic_headers(),
        "GET",
    )
    probes = {
        "anthropic": anthropic_probe,
        backends.AGENT_SDK_BACKEND: anthropic_probe,
        "openai": (
            "https://api.openai.com/v1/models",
            backends._openai_headers(),
            "GET",
        ),
        "openrouter": (
            "https://openrouter.ai/api/v1/key",
            backends._openai_headers(),
            "GET",
        ),
        # NanoGPT's /models is public, so check the key against the balance endpoint.
        "nanogpt": (
            "https://nano-gpt.com/api/check-balance",
            backends._openai_headers(),
            "POST",
        ),
    }
    if backends.BACKEND not in probes:
        return ("unknown", "")
    url, headers, method = probes[backends.BACKEND]
    req = urllib.request.Request(url, headers=headers, method=method)
    try:
        with open_url(req, timeout=10) as resp:
            resp.read(1)
        return ("ok", "")
    except urllib.error.HTTPError as err:
        body = err.read().decode(errors="replace")
        if err.code in (401, 403):
            return ("invalid", f"HTTP {err.code}")
        if err.code == 400 and "workspace" in body.lower():
            return (
                "invalid",
                (
                    "API key needs anthropic-workspace-id "
                    "(set ANTHROPIC_WORKSPACE_ID or enter it in /configure)"
                ),
            )
        return ("unknown", f"HTTP {err.code}")
    except Exception as err:  # verification is advisory
        return ("unknown", str(err))


def _amount(value: Any) -> float | None:
    """Return a provider's figure as a number, or None unless it plainly is one."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _dollars(amount: float) -> str:
    """Write an amount of money, without calling a small one nothing."""
    return "<$0.01" if 0 < amount < 0.005 else f"${amount:.2f}"


def account_balance() -> str:
    """Say what the provider reports as the account's balance, as one line.

    Information, not a verdict: it is what the account page says, not what a
    given model may spend, which limits, budgets and subscriptions also decide.
    Only the providers' own balance pages are read, where reading them is
    free; no model is called. A figure that is missing or is not plainly a
    number is never guessed at, and nothing a provider sent is repeated.
    """
    unreadable = (
        "Account balance  not checked (the provider's answer could not be read)"
    )
    try:
        if backends.BACKEND == "openrouter":
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/credits",
                headers=backends._openai_headers(),
            )
            with open_url(req, timeout=10) as resp:
                data = json.load(resp).get("data")
            data = data if isinstance(data, dict) else {}
            bought = _amount(data.get("total_credits"))
            used = _amount(data.get("total_usage"))
            if bought is None or used is None:
                return unreadable
            line = _balance_line("Account balance", bought - used)
            granted = _amount(data.get("grant_credits"))
            grants_used = _amount(data.get("grant_usage"))
            if granted is not None and grants_used is not None:
                line += (
                    f"; grants {_dollars(max(granted - grants_used, 0.0))} "
                    "(may be limited to some models)"
                )
            return line
        if backends.BACKEND == "nanogpt":
            req = urllib.request.Request(
                "https://api.nano-gpt.com/api/check-balance",
                headers={"x-api-key": backends.API_KEY},
                method="POST",
            )
            with open_url(req, timeout=10) as resp:
                data = json.load(resp)
            data = data if isinstance(data, dict) else {}
            usd = _amount(data.get("usd_balance"))
            if usd is None:
                return unreadable
            line = _balance_line("USD balance", usd)
            # The account's other currency, which can also pay for requests.
            nano = _amount(data.get("nano_balance"))
            return line if nano is None else f"{line}; Nano balance {nano:g}"
    except urllib.error.HTTPError as err:
        why = (
            "this key may not read it"
            if err.code in (401, 403)
            else f"the provider answered HTTP {err.code}"
        )
        return f"Account balance  not checked ({why})"
    except Exception:  # advisory, like the key check
        return "Account balance  not checked (the provider could not be asked)"
    return "Account balance  not checked (the provider offers no free way to check it)"


def _balance_line(label: str, balance: float) -> str:
    """Word a balance: what is left, none, or a debt."""
    if balance > 0:
        return f"{label}  {_dollars(balance)}"
    if balance == 0:
        return f"{label}  none left"
    return f"{label}  in debt by {_dollars(-balance)}; requests may fail"


def pick_model_interactive(backend: str) -> str | None:
    """Arrow-key model picker for a backend; returns model id or None.

    A long list is offered as a few suggestions first, with the whole list one
    step further. What is preselected always comes from the list shown: the
    model in use if it is there, else the first suggestion.
    """
    models = list_models_for_backend(backend)
    spec = backends.BACKEND_SPECS[backend]
    real = [m for m in models if m != CUSTOM_MODEL_OPTION]
    if backend in _LIVE and spec["model"] and spec["model"] not in real:
        ui.print_system(
            f"{backend} no longer lists {spec['model']}, the built-in default, "
            "so it is not offered. Please report this to the wrencode project."
        )
    short = suggested_models(backend, real)
    # The model in use leads the list when the user chose it. The built-in
    # default that setup starts from is only a suggestion like any other.
    saved = backends.load_config()
    chosen = spec["model"] != backends.MODEL or (
        saved.get("backend") == backend and saved.get("model") == backends.MODEL
    )
    current = backends.MODEL if backends.MODEL in real and chosen else ""
    while True:
        if len(real) > LONG_LIST and short:
            more = f"Show all {len(real)} models"
            shown = list(dict.fromkeys(([current] if current else []) + short))
            options = [*shown, more, CUSTOM_MODEL_OPTION]
            initial = 0
        else:
            more = ""
            options = models
            initial = models.index(current or (short or real or models)[0])
        idx = ui.pick_from_list(
            f"Choose model ({backend})",
            options,
            labels=_model_labels(backend, options),
            initial_index=initial,
        )
        if idx is None:
            return None
        choice = options[idx]
        if more and choice == more:
            picked = _pick_from_all(backend, real)
            if picked is None:
                continue  # Escape there comes back to the short list
            return picked
        if choice == CUSTOM_MODEL_OPTION:
            default = spec["model"] if spec["model"] in real or not real else real[0]
            custom = ui.ask_text(f"{BLUE}❯{RESET} model id [{default}]: ")
            if custom is None:
                continue  # Escape: back to the list
            return custom or default
        return choice


def _pick_from_all(backend: str, models: list[str]) -> str | None:
    """Offer every model, narrowed first by part of a name when there are many."""
    while True:
        part = ui.ask_line(
            f"Part of a name to narrow {len(models)} models, or Enter for all: ",
            cancel=True,
        )
        if part is None:
            return None  # Escape: back to the short list
        part = part.strip()
        matches = [m for m in models if part.lower() in m.lower()]
        if matches:
            break
        ui.print_system(f"No model name contains {ui.visible(part)}.")
    idx = ui.pick_from_list(
        f"Choose model ({backend})",
        matches,
        labels=_model_labels(backend, matches),
        escape="goes back",
    )
    return None if idx is None else matches[idx]


def _model_labels(backend: str, models: list[str]) -> list[str]:
    """Model ids with their price alongside, when one is known."""
    width = max((len(m) for m in models), default=0)
    labels = []
    for model in models:
        price = backends.price_for(model, backend)
        if price is None or model == CUSTOM_MODEL_OPTION:
            labels.append(model)
        else:
            labels.append(f"{model:<{width}}  {DIM}{price.label()}{RESET}")
    return labels


def try_reload_model() -> Any:
    """Load weights for local-ml backends; return None for API/proxy backends."""
    if backends.BACKEND in backends.LOCAL_ML_BACKENDS:
        try:
            return backends.load_model()
        except SystemExit:
            return _MLX_UNCHANGED
    if (
        backends.BACKEND in backends.API_BACKENDS | {backends.AGENT_SDK_BACKEND}
        and not backends.API_KEY
    ):
        key_env = backends.BACKEND_SPECS[backends.BACKEND]["key_env"]
        print(f"{RED}{key_env} not set — cannot use {backends.BACKEND}.{RESET}")
        return _MLX_UNCHANGED
    return None


def switch_model_runtime(model_id: str = "") -> Any:
    """Switch model on the current backend; reload local weights if needed."""
    if model_id:
        model = model_id
    else:
        if not sys.stdin.isatty():
            print(f"{RED}/model needs an interactive terminal.{RESET}")
            return _MLX_UNCHANGED
        picked = pick_model_interactive(backends.BACKEND)
        if picked is None:
            ui.print_system("Cancelled.")
            return _MLX_UNCHANGED
        model = picked

    # /model changes the model and nothing else. In the session: never the
    # provider, key, server or workspace. In the file: the "model" field, and
    # only when a start from the file would give exactly this session.
    if backends.PROFILE.name and model != backends.PROFILE.name:
        raise ValueError("This profile is pinned to a different model")
    if os.environ.get("WRENCODE_PROFILE"):
        backends.PROFILE.validate(
            backends.BACKEND, model, backends.BACKEND in backends.NATIVE_TOOL_BACKENDS
        )
    if manager.ACTIVE or backends.BACKEND == "chatgpt":
        # A connection or a plan: MODEL in the shell does not apply to it and
        # nothing in the file is about it, so there is nothing to lock or write.
        backends.MODEL = model
        ui.print_system(f"✓ Model → {backends.MODEL} (this session)")
        return try_reload_model()
    if os.environ.get("MODEL"):
        print(f"{YELLOW}MODEL env var overrides saved choice.{RESET}")
    why = ""
    if os.environ.get("BACKEND"):
        why = "BACKEND is set, so the saved default was left as it is."

    def change(saved: dict[str, str]) -> dict[str, str] | None:
        """Set the saved model, if the file is this session's own right now."""
        if why or not _file_describes_session(saved):
            return None
        return {**saved, "model": model}

    # The live model changes only after the wait for the lock: an interrupt
    # during that wait leaves the session, loaded weights included, as it was.
    try:
        written = backends.update_config(change)
    except OSError as err:
        written, why = None, f"Could not save to {backends.CONFIG_FILE}: {err}."
    if not os.environ.get("MODEL"):
        backends.MODEL = model
    if written is not None:
        ui.print_system(f"✓ Model → {backends.MODEL}")
        return try_reload_model()
    ui.print_system(f"✓ Model → {backends.MODEL} (this session)")
    ui.print_system(why or NOT_THIS_SESSIONS)
    return try_reload_model()


def _apply_credentials_for_model_fetch(
    backend: str, cfg: dict[str, str], existing: dict[str, str]
) -> None:
    """Apply the choice so far, exactly as saving it and restarting would.

    The key this leaves in the session is the one that is then checked and
    used for the model list, and the one the saved file will give later.
    """
    merged = _merged({**cfg, "backend": backend}, existing)
    backends.apply_backend(
        backend,
        merged.get("model", ""),
        backends.saved_key(merged, backend),
        anthropic_workspace_id=merged.get("anthropic_workspace_id", ""),
        saved_host=merged.get("ollama_host", ""),
        saved=merged,
    )


def _credential_accepted(
    backend: str, cfg: dict[str, str], existing: dict[str, str]
) -> bool:
    """Check the credential just entered, before anything is saved.

    A key the service rejects is asked for again, up to three times, and is
    never accepted. When the service cannot be reached the user decides. Where
    there is nothing to check, a local server or a provider with no such
    endpoint, the answer is yes.
    """
    spec = backends.BACKEND_SPECS[backend]
    checked = spec["kind"] in backends.KEYED_KINDS or spec["kind"] == "aws"
    name = spec.get("key_env", "AWS credentials")
    for attempt in range(3):
        state, detail = verify_api_key()
        if state == "ok":
            if checked:
                ui.print_system(f"✓ {name} accepted")
            return True
        if state == "unknown":
            why = f" ({ui.visible(detail)})" if detail else ""
            print(f"{YELLOW}⚠ {name} could not be checked for {backend}{why}.{RESET}")
            if not sys.stdin.isatty():
                ui.print_system("Nothing was saved: there is no one to ask.")
                return False
            # Only a plain yes saves a credential nobody has checked.
            answer = ui.ask_line("Save it without checking? y/n [n] ", cancel=True)
            answer = (answer or "").strip().lower()  # Escape is a no
            if answer not in ("y", "yes"):
                ui.print_system("Nothing was saved.")
                return False
            return True
        if detail == "no key":
            ui.print_system("No key entered. Nothing was saved.")
            return False
        print(
            f"{RED}✗ {name} was rejected ({ui.visible(detail)}). "
            f"Nothing was saved.{RESET}"
        )
        if spec["kind"] == "aws":
            print(
                f"{DIM}Set AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_REGION, "
                f"then choose Bedrock again.{RESET}"
            )
            return False
        if not sys.stdin.isatty() or attempt == 2:
            return False
        if backend in backends.ANTHROPIC_KEY_BACKENDS and "workspace" in detail.lower():
            if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
                # The environment's value is the one sent, so one typed here
                # would change nothing: say so instead of asking.
                print(
                    f"{YELLOW}The workspace comes from ANTHROPIC_WORKSPACE_ID in "
                    f"the environment. Change or unset it, then try again.{RESET}"
                )
                return False
            ws = ui.ask_text(
                f"{BLUE}❯{RESET} Anthropic workspace id (from Settings → Workspaces): "
            )
            if not ws:
                return False
            cfg["anthropic_workspace_id"] = ws
        else:
            _warn_saved_key_goes(backend, existing)
            key = ui.ask_secret(
                f"{BLUE}❯{RESET} {name} again, or Esc to go back (input hidden): "
            )
            if not key:
                return False
            _use_entered_key(spec["key_env"], key, cfg)
        _apply_credentials_for_model_fetch(backend, cfg, existing)
    return False


def gather_backend_choice(
    backend: str, existing: dict[str, str]
) -> dict[str, str] | None:
    """Ask for what a backend needs and return the choice to save, or None.

    Key, then a check of the key, then the model. Nothing is written here,
    and the session, environment key included, is left as it was whether a
    choice comes back or not: the provider tried here is in use only while
    its key is checked and its models are listed. persist_backend_choice()
    is what switches the session, once the choice is saved.
    """
    restore = _session_snapshot(backend)
    cfg: dict[str, str] = {"backend": backend}
    model = None
    # The guard is in place before the provider tried here goes live, and it
    # delivers one interrupt at most. So the restore below cannot be skipped:
    # by the time it runs, either that one interrupt has been caught or
    # interrupts are held. One held during the restore is raised after it.
    guard = _interrupt_guard()
    try:
        with guard:
            try:
                guard.release()  # the prompts and checks can be interrupted
                try:
                    _prompt_api_key_if_needed(backend, existing, cfg)
                    if backend in backends.ANTHROPIC_KEY_BACKENDS:
                        _prompt_anthropic_workspace_if_needed(existing, cfg)
                    # Credentials first, so the picker can fetch live lists.
                    _apply_credentials_for_model_fetch(backend, cfg, existing)
                    if _credential_accepted(backend, cfg, existing):
                        model = pick_model_interactive(backend)
                except (KeyboardInterrupt, EOFError):
                    model = None
                guard.hold()
            except KeyboardInterrupt:  # between the prompts and the hold
                model = None
            restore()
    except KeyboardInterrupt:  # it waited for the restore
        model = None
    if model is None:
        print()
        return None
    cfg["model"] = model
    return cfg


def switch_backend_runtime() -> Any:
    """Switch backend (and model) mid-session; reload local weights if needed."""
    if not sys.stdin.isatty():
        print(f"{RED}/backend needs an interactive terminal.{RESET}")
        return _MLX_UNCHANGED

    existing = backends.load_config()
    names = available_backends()
    labels = [
        f"{backends.BACKEND_SPECS[n]['label']}  [{backends.BACKEND_SPECS[n]['model'] or 'server default'}]"
        for n in names
    ]
    initial = names.index(backends.BACKEND) if backends.BACKEND in names else 0
    idx = ui.pick_from_list(
        "Choose backend", names, labels=labels, initial_index=initial
    )
    if idx is None:
        ui.print_system("Cancelled.")
        return _MLX_UNCHANGED

    if need := missing_packages(names[idx]):
        ui.print_system(need)
        return _MLX_UNCHANGED
    # Leaves the session exactly on the old backend, key included, if cancelled.
    cfg = gather_backend_choice(names[idx], existing)
    if cfg is None:
        ui.print_system("Cancelled.")
        return _MLX_UNCHANGED
    persist_backend_choice(cfg, existing)  # says so itself if it cannot save
    ui.print_system(f"✓ Backend → {backends.BACKEND}:{backends.MODEL}")
    return try_reload_model()


def backend_labels(names: list[str]) -> list[str]:
    """Describe each backend for a picker, with its default model."""
    return [
        f"{backends.BACKEND_SPECS[n]['label']}  "
        f"[{backends.BACKEND_SPECS[n]['model'] or 'server default'}]"
        for n in names
    ]


def setup_backend(backend: str) -> bool:
    """Set one backend up and save it; False, with nothing saved, if that stops."""
    if need := missing_packages(backend):
        ui.print_system(need)
        return False
    existing = backends.load_config()
    cfg = gather_backend_choice(backend, existing)
    if cfg is None:
        return False
    try:
        written = persist_backend_choice(cfg, existing)
    except ValueError as err:
        print(f"{RED}{ui.visible(str(err))}{RESET}")
        return False
    if written:
        ui.print_system(
            f"✓ Saved to {backends.CONFIG_FILE}: {backend}:{backends.MODEL}"
        )
    return True


def choose_backend_interactive() -> None:
    """Pick from every backend, check its credential, then save and apply it.

    For a saved backend that has lost its key. A new user gets the shorter
    menu in wrencode.firstrun instead.
    """
    names = available_backends()
    idx = ui.pick_from_list(
        "Choose backend", names, labels=backend_labels(names), initial_index=0
    )
    if idx is None:
        print(f"{RED}Backend selection required.{RESET}")
        raise SystemExit(1)
    if not setup_backend(names[idx]):
        print(f"{RED}Nothing was saved. Run wrencode again to choose.{RESET}")
        raise SystemExit(1)


def resolve_configuration(*, interactive: bool = True) -> None:
    """Decide which backend to use: env override > saved config > interactive > error.

    A headless run (`-p`) never asks anything, whatever stdin is attached to.
    """
    interactive = interactive and not ui.HEADLESS
    if manager.PENDING:
        manager.select(manager.PENDING)
        return
    # 1. Explicit BACKEND env var — power users / CI. Unchanged from prior behaviour.
    env_backend = os.environ.get("BACKEND")
    if env_backend:
        if env_backend not in backends.BACKEND_SPECS:
            valid = ", ".join(backends.BACKEND_SPECS)
            print(f"{RED}Unknown BACKEND '{env_backend}'.{RESET} Valid: {valid}")
            raise SystemExit(1)
        # BACKEND bypasses the saved file altogether, its key override included.
        backends.apply_backend(env_backend, saved={})
        return

    # 2. A choice saved from a previous run.
    cfg = backends.load_config()
    if cfg.get("backend") in backends.BACKEND_SPECS:
        backend = cfg["backend"]
        spec = backends.BACKEND_SPECS[backend]
        # A hosted backend with no usable key — env var unset and nothing
        # saved (e.g. configured in a dir whose .env supplied the key, so it
        # was never persisted) — would dead-end in load_model() with a
        # SystemExit. In a terminal, re-run the chooser so the user can pick a
        # backend and enter a key instead of the tool exiting immediately.
        key_missing = (
            spec["kind"] in backends.KEYED_KINDS
            and not backends._env_api_key(backend)
            and not backends.saved_key(cfg, backend)
        )
        if key_missing and interactive and sys.stdin.isatty():
            print(
                f"{YELLOW}Saved backend '{backend}' has no API key "
                f"({spec['key_env']} is unset and none was saved).{RESET}"
            )
            choose_backend_interactive()
            return
        backends.apply_backend(
            backend,
            cfg.get("model", ""),
            backends.saved_key(cfg, backend),
            anthropic_workspace_id=cfg.get("anthropic_workspace_id", ""),
            saved_host=cfg.get("ollama_host", ""),
        )
        return

    # 3. First run with a real terminal — ask the user.
    if interactive and sys.stdin.isatty():
        from . import firstrun

        firstrun.run()
        return

    # 4. Non-interactive with nothing configured — fail with guidance.
    print(f"{RED}No backend configured.{RESET}")
    print(
        "Set BACKEND=<name> (plus the matching API key), "
        "or run `wrencode` in a terminal to choose one."
    )
    raise SystemExit(1)


# -----------------------------------------------------------------------------------------------
# Uninstall
# -----------------------------------------------------------------------------------------------
# What the settings folder holds, in the user's words, by the names kept there.
_SAVED_STATE = (
    ("settings and any saved API key", ("config.json",)),
    ("sign-ins and connections", ("auth", "connections", "keyrefs")),
    ("conversations", ("sessions", "history", "history.json")),
    ("references to Agent SDK sessions", ("agent_sdk_sessions.json",)),
    ("permissions and MCP settings", ("permissions.json", "mcp.json")),
)


def _saved_state(folder: pathlib.Path) -> list[str]:
    """Describe what is in the settings folder, one line for each kind of thing."""
    entries = list(folder.iterdir())
    links = sorted(entry.name for entry in entries if entry.is_symlink())
    present = {entry.name for entry in entries} - set(links)
    lines = [what for what, names in _SAVED_STATE if present.intersection(names)]
    known = {name for _, names in _SAVED_STATE for name in names}
    if others := len(present - known):
        lines.append(f"everything else kept there ({others} more)")
    if links:
        lines.append(f"links: {ui.visible(', '.join(links))}")
    return lines


def _same_folder(folder: pathlib.Path, seen: tuple[int, int]) -> bool:
    """Say whether the settings path still leads to the folder that was listed."""
    try:
        now = os.stat(folder)
        return (
            os.path.realpath(backends.CONFIG_DIR) == str(folder)
            and (now.st_dev, now.st_ino) == seen
        )
    except OSError:
        return False


def _is_link(path: pathlib.Path) -> bool:
    """Say whether a path is a link to somewhere else, not a folder of its own.

    A symlink, or on Windows a directory junction or any other reparse point,
    which is_symlink() does not report.
    """
    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return False
    return path.is_symlink() or bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _typed_delete() -> bool:
    """Ask for the word delete on a line of its own; anything else is a no.

    One ordinary line, so that nothing is interpreted on the way: a line with
    any other character in it, Escape included, keeps everything. What was
    typed before the question is dropped first where the terminal allows it.
    """
    try:
        import termios

        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except (ImportError, OSError, ValueError):
        pass
    sys.stdout.write("Type delete to delete all of this, or press Enter to keep it: ")
    sys.stdout.flush()
    try:
        line = sys.stdin.readline()
    except KeyboardInterrupt:
        line = ""
    if not line.endswith("\n"):
        print()
    return line.strip().lower() == "delete"


def uninstall() -> None:
    """Delete saved state, after asking, and print how to remove the program.

    Nothing is deleted unless the word delete is typed at the question,
    nothing when there is no terminal to ask in, nothing when the settings
    folder is a link, and nothing if it is no longer the folder that was listed.
    """
    link = backends.CONFIG_DIR
    if _is_link(link):
        print(
            f"{YELLOW}Nothing was deleted: {link} is a link to "
            f"{ui.visible(os.path.realpath(link))}. Remove the link or what "
            f"it points to yourself.{RESET}"
        )
        raise SystemExit(1)
    if not link.exists():
        ui.print_system(f"No saved config at {link}")
    else:
        # The folder is resolved once; that one is listed, checked and deleted.
        folder = pathlib.Path(os.path.realpath(link))
        try:
            found = os.stat(folder)
            kinds = _saved_state(folder)
        except OSError as err:
            print(f"{YELLOW}Could not read {folder}: {err.strerror or err}{RESET}")
            raise SystemExit(1) from None
        ui.print_system(f"This deletes {folder} and everything in it:")
        for kind in kinds or ["(the folder is empty)"]:
            print(f"  - {kind}")
        if (folder / "keyrefs").exists():
            print(f"{DIM}  Keys kept in the system keyring are not removed.{RESET}")
        print(f"{DIM}  It cannot be undone.{RESET}")
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            ui.print_system(
                "Nothing was deleted: there is no terminal to ask in. "
                "Run it again in a terminal."
            )
            raise SystemExit(1)
        if not _typed_delete():
            ui.print_system("Nothing was deleted.")
        elif not _same_folder(folder, (found.st_dev, found.st_ino)):
            print(
                f"{YELLOW}Nothing was deleted: {link} no longer leads to the "
                f"folder that was listed.{RESET}"
            )
            raise SystemExit(1)
        else:
            try:
                # By the path as given: rmtree refuses a link there itself.
                shutil.rmtree(link)
            except OSError as err:
                print(
                    f"{YELLOW}The deletion did not finish: "
                    f"{err.strerror or err}. Some files may already be gone; "
                    f"look in {folder}.{RESET}"
                )
                raise SystemExit(1) from None
            ui.print_system(f"✓ Removed saved config {folder}")

    ui.print_system("To remove the program itself:")
    if is_frozen():
        # install.sh drops a standalone binary; sys.executable is that file.
        print(f"rm {sys.executable}")
    else:
        print(f"{DIM}uv tool install:{RESET} uv tool uninstall wrencode")
        print(f"{DIM}pip install:{RESET} pip uninstall wrencode")
        print(f"{DIM}uvx cache:{RESET} uv cache clean wrencode")
