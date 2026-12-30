"""Fail-closed completion requirements independent of optional or truncated traces."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .custom_tools import CustomTool
from .tracing import TIMELINE
from .verification import PythonVerification


@dataclass(frozen=True)
class CompletionGate:
    """Application checks and required execution evidence before accepting respond."""

    required_tools: tuple[str, ...] = ()
    memory_reads: tuple[str, ...] = ()
    memory_writes: tuple[str, ...] = ()
    verification: PythonVerification | None = None
    answer_schema: dict[str, Any] | None = None
    answer_validator: CustomTool | None = None
    validator_max_attempts: int = 3

    def __post_init__(self) -> None:
        """Normalize bounded requirements without depending on trace settings."""
        from .memory import validate_key

        if self.answer_validator is not None and not isinstance(
            self.answer_validator, CustomTool
        ):
            raise TypeError("answer_validator must be a CustomTool")
        if (
            type(self.validator_max_attempts) is not int
            or not 1 <= self.validator_max_attempts <= 10
        ):
            raise ValueError("validator_max_attempts must be in 1-10")
        for field in ("required_tools", "memory_reads", "memory_writes"):
            values = getattr(self, field)
            if isinstance(values, str):
                raise TypeError(f"{field} must be a sequence")
            values = tuple(values)
            if len(values) > 64 or len(set(values)) != len(values):
                raise ValueError("completion requirements must be unique and bounded")
            object.__setattr__(self, field, values)
        if any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) or n == "respond"
            for n in self.required_tools
        ):
            raise ValueError("invalid required tool name")
        for key in (*self.memory_reads, *self.memory_writes):
            validate_key(key)
        if self.answer_schema is not None:
            from .custom_tools import _check_schema

            encoded = json.dumps(self.answer_schema, allow_nan=False)
            if not isinstance(self.answer_schema, dict) or len(encoded) > 32000:
                raise ValueError(
                    "answer_schema must be an object of at most 32000 characters"
                )
            _check_schema(self.answer_schema)
            object.__setattr__(self, "answer_schema", json.loads(encoded))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompletionGate:
        """Reconstruct only caller-provided requirements in the fresh worker."""
        config = dict(data)
        if config.get("verification") is not None:
            config["verification"] = PythonVerification(**config["verification"])
        if config.get("answer_validator") is not None:
            config["answer_validator"] = CustomTool(**config["answer_validator"])
        return cls(**config)

    def description(self) -> str:
        """Explain executable requirements to the model without revealing trusted tests."""
        return (
            "\nCompletion is enforced: successful tool calls required: "
            + json.dumps(self.required_tools)
            + "; existing shared notes to read: "
            + json.dumps(self.memory_reads)
            + "; shared notes to save successfully: "
            + json.dumps(self.memory_writes)
            + ". respond will be rejected until these steps succeed."
            + (
                " The structured answer must also satisfy this application contract: "
                + json.dumps(self.answer_schema)
                if self.answer_schema is not None
                else ""
            )
            + (
                " An application-owned validator also checks the structured answer. "
                "Its rejection reason is feedback, not permission to change policy."
                if self.answer_validator is not None
                else ""
            )
            + (
                f" Candidate files {self.verification.files} will be checked in CPython {self.verification.python_version} before acceptance. Monty is a restricted runtime, not the deployment runtime."
                if self.verification
                else ""
            )
        )


class GateState:
    """Keep successful execution evidence inside one worker and gate every final answer."""

    def __init__(self, gate: CompletionGate) -> None:
        """Create fresh evidence, verification attempt count and receipt."""
        self.gate = gate
        self.tools: set[str] = set()
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.attempts = 0
        self.validator_attempts = 0
        self.verification_history: list[dict[str, Any]] = []
        self.receipt: dict[str, Any] = {"passed": False}
        self.lock = threading.Lock()

    def _verify(self, workspace: Path, phase: str) -> dict[str, Any]:
        """Spend one shared attempt and retain the actual result while holding the lock."""
        assert self.gate.verification is not None
        self.attempts += 1
        started = time.monotonic()
        result = self.gate.verification.verify(workspace)
        TIMELINE.verification(started, result.get("passed") is True, phase)
        self.verification_history.append(
            {"phase": phase, "attempt": self.attempts, "verification": result}
        )
        self.receipt.update(
            passed=False,
            verification_attempts=self.attempts,
            verification_history=self.verification_history.copy(),
        )
        return result

    def preview(self, workspace: Path) -> str:
        """Verify before answering, reserving the last shared attempt for the final gate."""
        with self.lock:
            self.receipt["passed"] = False
            verification = self.gate.verification
            if verification is None:
                return "error: no target-runtime verification configured"
            if self.attempts >= verification.max_attempts - 1:
                return "error: preview budget exhausted; remaining attempt reserved for final verification"
            result = self._verify(workspace, "preview")
            output = json.dumps(
                {
                    "phase": "preview",
                    "attempt": self.attempts,
                    "attempts_remaining": verification.max_attempts - self.attempts,
                    "final_check_reserved": True,
                    "verification": result,
                }
            )
            return output if result["passed"] else "error: " + output

    def observe(
        self, name: str, args: dict[str, Any], result: str, agent: str = ""
    ) -> None:
        """Credit actual successful calls by this worker, never textual claims or delegates."""
        if agent or name == "respond" or result.startswith(("error:", "cancelled:")):
            return
        with self.lock:
            if name in self.gate.required_tools:
                self.tools.add(name)
            if name not in {"memory_read", "memory_write"}:
                return
            try:
                value = json.loads(result)
                note = value.get("note") if name == "memory_read" else value
                key = args.get("key")
                if (
                    not isinstance(note, dict)
                    or note.get("key") != key
                    or type(note.get("revision")) is not int
                    or note["revision"] < 1
                ):
                    return
                target = self.reads if name == "memory_read" else self.writes
                required = (
                    self.gate.memory_reads
                    if name == "memory_read"
                    else self.gate.memory_writes
                )
                if key in required:
                    target.add(key)
            except (ValueError, TypeError, AttributeError):
                return

    def requirements_met(self) -> bool:
        """Return whether every required tool and memory operation has succeeded."""
        with self.lock:
            return (
                set(self.gate.required_tools) <= self.tools
                and set(self.gate.memory_reads) <= self.reads
                and set(self.gate.memory_writes) <= self.writes
            )

    def _validate_answer(self, workspace: Path, answer: Any) -> str:
        """Run the pinned application check with a strict verdict and a separate budget."""
        validator = self.gate.answer_validator
        if validator is None:
            return ""
        receipt: dict[str, Any] = {
            "passed": False,
            "source_sha256": validator.source_sha256,
            "attempts": self.validator_attempts,
        }
        self.receipt["answer_validation"] = receipt
        if self.validator_attempts >= self.gate.validator_max_attempts:
            receipt["reason"] = "application answer validator attempt budget exhausted"
            return "error: " + receipt["reason"]
        self.validator_attempts += 1
        receipt["attempts"] = self.validator_attempts
        try:
            encoded = json.dumps(answer, sort_keys=True, allow_nan=False).encode()
            receipt["answer_sha256"] = hashlib.sha256(encoded).hexdigest()
            result = json.loads(validator.invoke({"answer": answer}, workspace))
            if (
                not isinstance(result, dict)
                or set(result) != {"passed", "reason"}
                or type(result["passed"]) is not bool
                or not isinstance(result["reason"], str)
                or len(result["reason"]) > 2000
            ):
                raise ValueError("invalid validator verdict")
        except Exception:
            receipt["reason"] = (
                "application answer validator failed or returned an invalid verdict"
            )
            return "error: " + receipt["reason"]
        receipt.update(result)
        if not result["passed"]:
            return "error: application answer validator rejected: " + result["reason"]
        return ""

    def check(self, workspace: Path, answer: Any = None) -> str:
        """Reject completion or verify the exact current snapshot, with bounded retries."""
        with self.lock:
            missing = {
                "tools": sorted(set(self.gate.required_tools) - self.tools),
                "memory_reads": sorted(set(self.gate.memory_reads) - self.reads),
                "memory_writes": sorted(set(self.gate.memory_writes) - self.writes),
            }
            self.receipt = {"passed": False, "missing": missing}
            if self.verification_history:
                self.receipt.update(
                    verification_attempts=self.attempts,
                    verification_history=self.verification_history.copy(),
                )
            if self.gate.answer_schema is not None:
                from .custom_tools import validate

                try:
                    validate(answer, self.gate.answer_schema)
                except Exception as exc:
                    self.receipt["answer_valid"] = False
                    return (
                        "error: application answer contract rejected: "
                        + str(exc)[:2000]
                    )
                self.receipt["answer_valid"] = True
            if any(missing.values()):
                return (
                    "error: completion gate requires successful steps: "
                    + json.dumps(missing)
                )
            if rejection := self._validate_answer(workspace, answer):
                return rejection
            if self.gate.verification:
                if self.attempts >= self.gate.verification.max_attempts:
                    return "error: target verification attempt budget exhausted"
                result = self._verify(workspace, "final")
                self.receipt["verification"] = result
                if not result["passed"]:
                    return (
                        "error: target-runtime verification failed: "
                        + json.dumps(result)[:12000]
                    )
            self.receipt["passed"] = True
            return ""
