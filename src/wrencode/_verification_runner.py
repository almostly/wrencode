"""Trusted container entry point; checks completion and the actual CPython version."""

import platform
import runpy
import sys


def main() -> None:
    """Run caller-owned checks, emitting completion only after a normal return."""
    expected, nonce = sys.argv[1:]
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    if platform.python_implementation() != "CPython" or actual != expected:
        raise RuntimeError(
            f"target runtime mismatch: expected CPython {expected}, got {platform.python_implementation()} {actual}"
        )
    # Trusted checks can import the candidate; model code is never executed on the host.
    sys.path.insert(0, "/workspace")
    runpy.run_path("/checks/checks.py", run_name="__main__")
    print("WRENCODE_CHECKS_COMPLETE:" + nonce, flush=True)


if __name__ == "__main__":
    main()
