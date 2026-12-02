"""wrencode's tests: stdlib unittest, run from the repository root with
`python -m unittest discover -s tests -t .`. The package under src/ is put on
the path here, so no install is needed."""

import importlib
import os
import pathlib
import shutil
import sys

_SRC = str(pathlib.Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Local core-only runs can skip optional features; the extras CI job must run them.
if os.environ.get("WRENCODE_REQUIRE_EXTRAS") == "1":
    for _module in ("pydantic_monty", "psycopg", "claude_agent_sdk", "cryptography"):
        importlib.import_module(_module)
    for _command in ("node", "npm"):
        if shutil.which(_command) is None:
            raise RuntimeError(f"extras tests require {_command}")
