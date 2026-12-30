"""Run five independently scored tasks against scripted replies or live models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wrencode.api import Agent, AgentError, AgentResult
from wrencode.completion import CompletionGate
from wrencode.sampling import Sampling

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


@dataclass(frozen=True)
class Case:
    """A synthetic file, an exact answer and a replay of provider tool calls."""

    name: str
    prompt: str
    path: str
    content: str
    answer: str
    replay: tuple[tuple[str, dict[str, str]], ...]


CASES = (
    Case(
        "coding",
        "In add.py replace only 'a - b' with 'a + b'. Answer fixed.",
        "add.py",
        "def add(a, b):\n    return a - b\n",
        "fixed",
        (
            ("read", {"path": "add.py"}),
            ("edit", {"path": "add.py", "old": "a - b", "new": "a + b"}),
        ),
    ),
    Case(
        "tool_calling",
        "Read ticket.txt and answer with its code alone.",
        "ticket.txt",
        "code: K72",
        "K72",
        (("read", {"path": "ticket.txt"}),),
    ),
    Case(
        "recovery",
        "Read old.txt first. If missing, read new.txt. Answer with the file content.",
        "new.txt",
        "blue-41",
        "blue-41",
        (("read", {"path": "old.txt"}), ("read", {"path": "new.txt"})),
    ),
    Case(
        "verification",
        "Verify status.txt by reading it before answering with its content.",
        "status.txt",
        "ready",
        "ready",
        (("respond", {"answer": "ready"}), ("read", {"path": "status.txt"})),
    ),
    Case(
        "context",
        "Read rows.txt and answer with the values for keys 037 and 146 joined by a slash.",
        "rows.txt",
        "\n".join(f"{n:03}={(n * 73 + 19) % 991}" for n in range(180)),
        "738/767",
        (("read", {"path": "rows.txt"}),),
    ),
)


class ReplayAgent(Agent):
    """Use the regular isolated worker with a scripted transport and no discovery."""

    def _spawn(self, payload, bootstrap, timeout, cancel, *args, **kwargs):
        case = next(c for c in CASES if c.prompt == payload["prompt"])
        responses = []
        for index, (name, arguments) in enumerate(
            (*case.replay, ("respond", {"answer": case.answer}))
        ):
            call = {
                "id": f"c{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            responses.append(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [call],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            )
        src = str(Path(__file__).resolve().parents[1] / "src")
        setup = (
            f"import sys; sys.path.insert(0, {src!r}); "
            "from wrencode import backends; "
            "backends.load_model = lambda: None; "
            f"responses = iter({responses!r}); "
            "backends._http_post = lambda *a, **kw: next(responses); "
        )
        return super()._spawn(
            payload, setup + bootstrap, timeout, cancel, *args, **kwargs
        )


def score(case: Case, result: AgentResult, root: Path) -> dict[str, Any]:
    """Check artifacts and observed calls independently of the model's answer."""
    trace = result.tool_trace
    reads = [
        (json.loads(t["arguments_json"]).get("path"), t["status"])
        for t in trace
        if t["tool"] == "read" and not t.get("truncated")
    ]
    evidence = (case.path, "returned") in reads
    if case.name == "coding":
        evidence = (root / case.path).read_text() == case.content.replace(
            "a - b", "a + b"
        )
    elif case.name == "verification":
        evidence = evidence and result.completion.get("passed") is True
    elif case.name == "recovery":
        evidence = reads[:2] == [("old.txt", "error"), ("new.txt", "returned")]
    claimed = not result.is_error and result.stop_reason == "done"
    passed = (
        claimed and evidence and result.structured_output == {"answer": case.answer}
    )
    usage = result.usage
    complete = (
        usage.get("model_calls") == result.model_calls_started
        and result.model_calls_started > 0
    )
    return {
        "case": case.name,
        "passed": passed,
        "false_success": claimed and not passed,
        "stop_reason": result.stop_reason,
        "calls": result.model_calls_started,
        "tools": sum(t["tool"] != "respond" for t in trace),
        "tokens": usage["input_tokens"] + usage["output_tokens"] if complete else None,
        "cost_usd": usage.get("cost_usd") if complete else None,
    }


def run_case(
    case: Case,
    model: str | None = None,
    backend: str = "ollama",
    profile: str = "",
    ollama_host: str = "",
) -> dict[str, Any]:
    """Give each task a clean workspace and a strict model-call budget."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / case.path).write_text(case.content)
        coding = case.name == "coding"
        endpoint = ""
        if model and backend == "ollama":
            host = (ollama_host or os.environ.get("OLLAMA_HOST", "")).rstrip("/")
            if host:
                if urlsplit(host).query or urlsplit(host).fragment:
                    raise ValueError(
                        "OLLAMA_HOST must be a server URL without query or fragment"
                    )
                endpoint = host + "/v1/chat/completions"
        agent = (Agent if model else ReplayAgent)(
            api_base=endpoint,
            backend=backend,
            profile=profile,
            api_key=os.environ["OPENAI_API_KEY"]
            if model and backend == "openai"
            else "",
            model=model or "scripted",
            workspace=root,
            tools=("read", "edit") if coding else ("read",),
            allow=("edit(add.py)",) if coding else (),
            completion_gate=CompletionGate(required_tools=("read",))
            if case.name == "verification"
            else None,
        )
        result = agent.run(
            case.prompt,
            schema=SCHEMA,
            trace="content",
            max_turns=8,
            max_model_calls=8,
            sampling=Sampling(temperature=0, max_tokens=512),
            timeout=120,
            telemetry=False,
        )
        return score(case, result, root)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure total work per verified success, including failed attempts."""
    passed = sum(r["passed"] for r in rows)
    recovery = [r for r in rows if r["case"] == "recovery"]
    metrics = {
        "success_rate": passed / len(rows),
        "false_success_rate": sum(r["false_success"] for r in rows) / len(rows),
        "recovery_rate": sum(r["passed"] for r in recovery) / len(recovery)
        if recovery
        else None,
    }
    for key in ("tools", "tokens", "cost_usd"):
        values = [r[key] for r in rows]
        metrics[key + "_per_success"] = (
            sum(values) / passed if passed and None not in values else None
        )
    return metrics


def main() -> int:
    """Print machine-readable results and signal unsuccessful cases to CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    providers = parser.add_mutually_exclusive_group()
    providers.add_argument(
        "--openai", metavar="MODEL", help="Run paid requests with OPENAI_API_KEY"
    )
    providers.add_argument(
        "--ollama",
        metavar="MODEL",
        help="Use a model on OLLAMA_HOST (default localhost:11434)",
    )
    parser.add_argument(
        "--profile", default="", help="Apply a model profile to a live evaluation"
    )
    parser.add_argument(
        "--ollama-host",
        default="",
        metavar="URL",
        help="Ollama server root, overrides OLLAMA_HOST",
    )
    args = parser.parse_args()
    if args.ollama_host and not args.ollama:
        parser.error("--ollama-host requires --ollama")
    if args.openai and not os.getenv("OPENAI_API_KEY"):
        parser.error("--openai requires OPENAI_API_KEY")
    model = args.openai or args.ollama
    backend = "openai" if args.openai else "ollama"
    metadata = {}
    if args.profile:
        if not model:
            parser.error("--profile requires a live model")
        try:
            metadata["profile_sha256"] = hashlib.sha256(
                Path(args.profile).expanduser().read_bytes()
            ).hexdigest()
        except OSError as err:
            parser.error(str(err))
    try:
        rows = [
            run_case(case, model, backend, args.profile, args.ollama_host)
            for case in CASES
        ]
    except (TimeoutError, AgentError, ValueError) as err:
        parser.error(str(err))
    print(
        json.dumps(
            {
                **metadata,
                "backend": backend if model else "offline",
                "model": model or "scripted",
                "metrics": summarize(rows),
                "tasks": rows,
            },
            indent=2,
        )
    )
    return int(any(not row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
