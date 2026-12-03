"""Private process protocol for trusted application function tools."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import os
import pathlib
import sys
from typing import Any

from .custom_tools import MAX_RESULT_CHARS, validate


class _PinnedSourceLoader(importlib.abc.SourceLoader):
    """Import exactly the bytes whose digest was checked, without a bytecode cache."""

    def __init__(self, path: str, data: bytes) -> None:
        """Retain an immutable source snapshot and its display path."""
        self.path = path
        self.data = data

    def get_filename(self, fullname: str) -> str:
        """Preserve the application file path in the imported module."""
        return self.path

    def get_data(self, path: str) -> bytes:
        """Serve the checked source snapshot only."""
        if path != self.path:
            raise FileNotFoundError(path)
        return self.data


def _load(config: dict[str, Any]) -> Any:
    """Compile exactly the registered file bytes; never load a workspace module by name."""
    source = pathlib.Path(config["source"])
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != config["source_sha256"]:
        raise ValueError("registered tool source changed")
    loader = _PinnedSourceLoader(str(source), data)
    spec = importlib.util.spec_from_loader("_wrencode_application_tool", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module.__name__] = module
    loader.exec_module(module)
    function = getattr(module, config["function"])
    if config["adapter"] == "strands":
        from strands.tools.decorator import DecoratedFunctionTool

        if not isinstance(function, DecoratedFunctionTool):
            raise TypeError("Strands adapter requires a standalone @tool function")
        # Context injection belongs to the Strands agent loop. Do not fake it.
        exposed = function.tool_spec["inputSchema"]["json"].get("properties", {})
        if set(inspect.signature(function).parameters) - set(exposed):
            raise TypeError("Strands context injection is unsupported")
    elif not inspect.isfunction(function):
        raise TypeError("Python adapter requires a function")
    return function


async def _await_result(value: Any) -> Any:
    """Await one asynchronous application result in this disposable process."""
    return await value


@contextlib.contextmanager
def _discard_output() -> Any:
    """Keep Python prints, native writes and child stdout out of the result protocol."""
    with open(os.devnull, "w") as sink:
        saved = os.dup(1)
        try:
            os.dup2(sink.fileno(), 1)
            with contextlib.redirect_stdout(sink):
                yield
        finally:
            os.dup2(saved, 1)
            os.close(saved)


def main() -> None:
    """Emit one bounded JSON value; tool prints and exception details stay private."""
    payload = json.load(sys.stdin)
    response: dict[str, Any]
    try:
        with _discard_output():
            config = payload["tool"]
            function = _load(config)
            if payload["operation"] == "describe":
                response = {"spec": function.tool_spec}
            else:
                arguments = payload["arguments"]
                validate(arguments, config["input_schema"])
                inspect.signature(function).bind(**arguments)
                value = function(**arguments)
                if inspect.isawaitable(value):
                    value = asyncio.run(_await_result(value))
                validate(value, config["output_schema"])
                response = {"value": value}
        encoded = json.dumps(response, ensure_ascii=False, allow_nan=False)
        if len(encoded) > MAX_RESULT_CHARS:
            raise ValueError("tool output exceeds its protocol limit")
    except Exception:
        encoded = json.dumps(
            {"error": "custom tool import, invocation or output validation failed"}
        )
    print(encoded)


if __name__ == "__main__":
    main()
