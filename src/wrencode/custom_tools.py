"""Explicit, schema-checked application tools and a Strands decorator adapter.

Tool source is trusted application code, never model-provided code. Each import
and call runs in a fresh process. This is not an operating-system sandbox.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

from . import processes

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
MAX_RESULT_CHARS = 32000


def _check_schema(schema: dict[str, Any]) -> None:
    """Check a Draft 2020-12 schema and disallow external reference resolution."""
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        raise ImportError(
            "custom tools require pip install 'wrencode[custom-tools]'"
        ) from None
    Draft202012Validator.check_schema(schema)
    pending: list[Any] = [schema]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                if key in {"$ref", "$dynamicRef"} and not value.startswith("#"):
                    raise ValueError("tool schemas may only use local references")
                if key == "$id":
                    raise ValueError(
                        "tool schemas must not change the reference base with $id"
                    )
                pending.append(value)
        elif isinstance(item, list):
            pending.extend(item)


def validate(value: Any, schema: dict[str, Any]) -> None:
    """Validate JSON without coercion or network schema retrieval."""
    from jsonschema import Draft202012Validator

    _check_schema(schema)
    # Reject NaN, infinity and non-JSON values before schema validation.
    json.dumps(value, allow_nan=False)
    Draft202012Validator(schema).validate(value)


def _request(
    payload: dict[str, Any], timeout: float, cwd: pathlib.Path
) -> dict[str, Any]:
    """Run the private tool protocol with no provider credentials or loader hooks."""
    if getattr(sys, "frozen", False):
        raise RuntimeError("custom tools require a Python installation of wrencode")
    root = str(pathlib.Path(__file__).resolve().parent.parent)
    command = [
        sys.executable,
        "-I",
        "-c",
        (
            f"import sys; sys.path.insert(0, {root!r}); "
            "from wrencode._tool_worker import main; main()"
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="wrencode-tool-") as temp:
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            in {
                "PATH",
                "SystemRoot",
                "SYSTEMROOT",
                "WINDIR",
                "LANG",
                "LC_ALL",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
            }
        }
        env.update({"HOME": temp, "USERPROFILE": temp, "APPDATA": temp})
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            start_new_session=True,
        )
        try:
            output, _ = proc.communicate(
                json.dumps(payload, allow_nan=False), timeout=timeout
            )
        except BaseException as exc:
            processes.kill_process_tree(proc)
            proc.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError("custom tool exceeded its deadline") from None
            raise
    try:
        result = json.loads(output)
        if proc.returncode != 0 or not isinstance(result, dict):
            raise ValueError("invalid protocol")
    except (ValueError, TypeError):
        raise RuntimeError(
            "custom tool worker failed; diagnostics suppressed"
        ) from None
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


@dataclass(frozen=True)
class CustomTool:
    """A pinned trusted Python file, named function, and explicit JSON contract."""

    name: str
    source: str
    function: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    timeout: float = 10
    adapter: str = "python"
    source_sha256: str = ""

    def __post_init__(self) -> None:
        """Freeze a source revision and check the registration before offering it."""
        if not _NAME.fullmatch(self.name) or not _NAME.fullmatch(self.function):
            raise ValueError(
                "tool and function names must be identifiers of at most 64 characters"
            )
        if self.adapter not in {"python", "strands"}:
            raise ValueError("adapter must be python or strands")
        if (
            isinstance(self.timeout, bool)
            or not math.isfinite(self.timeout)
            or not 0 < self.timeout <= 300
        ):
            raise ValueError("tool timeout must be finite and in (0, 300]")
        source = pathlib.Path(self.source).expanduser().resolve(strict=True)
        if not source.is_file() or source.suffix != ".py":
            raise ValueError("tool source must be a Python file")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if self.source_sha256 and self.source_sha256 != digest:
            raise ValueError("registered tool source changed")
        object.__setattr__(self, "source", str(source))
        object.__setattr__(self, "source_sha256", digest)
        for field in ("input_schema", "output_schema"):
            schema = json.loads(json.dumps(getattr(self, field), allow_nan=False))
            if not isinstance(schema, dict):
                raise TypeError("tool schemas must be JSON objects")
            _check_schema(schema)
            object.__setattr__(self, field, schema)
        if self.input_schema.get("type") != "object":
            raise ValueError("tool input schema must have type object")
        if len(json.dumps(asdict(self))) > 32000:
            raise ValueError("tool registration exceeds 32000 characters")

    @classmethod
    def from_strands(
        cls,
        source: str | pathlib.Path,
        function: str,
        *,
        output_schema: dict[str, Any],
        timeout: float = 10,
    ) -> CustomTool:
        """Describe a standalone @tool function in a filtered process, without calling it.

        Only standalone decorated functions are supported. Agent/context-dependent
        vended tools need dedicated adapters and are not accepted here.
        """
        path = pathlib.Path(source).expanduser().resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        # Validate source, schema and timeout before importing any application code.
        provisional = cls(
            function,
            str(path),
            function,
            "",
            {"type": "object"},
            output_schema,
            timeout,
            "strands",
            digest,
        )
        data = _request(
            {"operation": "describe", "tool": asdict(provisional)}, timeout, path.parent
        )
        spec = data["spec"]
        return cls(
            spec["name"],
            str(path),
            function,
            spec["description"],
            spec["inputSchema"]["json"],
            output_schema,
            timeout,
            "strands",
            digest,
        )

    def invoke(self, arguments: dict[str, Any], workspace: pathlib.Path) -> str:
        """Validate arguments, invoke the trusted function, and validate its JSON result.

        The caller must enforce permissions before entering this method.
        """
        try:
            validate(arguments, self.input_schema)
        except Exception:
            return "error: custom tool input does not match its schema"
        try:
            response = _request(
                {"operation": "call", "tool": asdict(self), "arguments": arguments},
                self.timeout,
                workspace,
            )
            value = response["value"]
            validate(value, self.output_schema)
            return json.dumps(value, ensure_ascii=False, allow_nan=False)
        except TimeoutError:
            return "error: custom tool exceeded its deadline"
        except Exception:
            return "error: custom tool failed or returned invalid output; diagnostics suppressed"

    def specification(self) -> tuple[str, str, dict[str, Any]]:
        """Return the provider-neutral schema, including the output contract in its description."""
        description = (
            self.description
            + "\nReturns JSON matching: "
            + json.dumps(self.output_schema)
        )
        return self.name, description, self.input_schema
