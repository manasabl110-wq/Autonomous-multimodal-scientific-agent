"""Shared data structures (the "contract" between the four team members).

* Member 2 produces ``Hypothesis`` objects.
* Member 3 (this module) turns them into ``ExperimentRecord`` objects.
* Member 4 reads ``ExperimentRecord.to_dict()`` for evaluation & the dashboard.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

# Every generated script must print ONE final line starting with this marker,
# followed by a JSON object with its results. The sandbox looks for this line.
RESULT_MARKER = "__AUTOSCI_RESULT__"


def _plain(obj: Any) -> dict:
    """Convert a dataclass (and nested ones) into a JSON-friendly dict."""
    return json.loads(json.dumps(asdict(obj), default=str))


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class ExecutionStatus(str, Enum):
    """Outcome of ONE run inside the Docker sandbox."""

    SUCCESS = "success"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    OUT_OF_MEMORY = "out_of_memory"
    NO_RESULT = "no_result"          # ran fine but printed no result line
    SANDBOX_ERROR = "sandbox_error"  # Docker itself failed (not the user code)


class ExperimentStatus(str, Enum):
    """Final outcome of a whole experiment (all attempts together)."""

    SUCCESS = "success"
    VALIDATION_FAILED = "validation_failed"
    EXECUTION_FAILED = "execution_failed"
    ABORTED = "aborted"  # infrastructure problem (Docker down, API error, ...)


# --------------------------------------------------------------------------- #
# Input from Member 2
# --------------------------------------------------------------------------- #
@dataclass
class Hypothesis:
    id: str
    statement: str
    rationale: str = ""
    variables: list[str] = field(default_factory=list)
    expected_outcome: str = ""
    test_plan: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "Hypothesis":
        """Build from a dict, ignoring keys we don't know about."""
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# --------------------------------------------------------------------------- #
# Code generation + validation
# --------------------------------------------------------------------------- #
@dataclass
class GeneratedCode:
    hypothesis_id: str
    code: str
    attempt: int = 1
    source: str = "unknown"  # model name or "offline-template"


@dataclass
class ValidationIssue:
    level: str  # "error" blocks execution, "warning" is only informational
    message: str
    lineno: Optional[int] = None


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(self, level: str, message: str, lineno: Optional[int] = None) -> None:
        self.issues.append(ValidationIssue(level, message, lineno))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        if not self.issues:
            return "OK - no issues found."
        lines = []
        for issue in self.issues:
            where = f"line {issue.lineno}: " if issue.lineno else ""
            lines.append(f"[{issue.level.upper()}] {where}{issue.message}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
@dataclass
class ExecutionResult:
    status: ExecutionStatus
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    results: Optional[dict] = None   # parsed JSON from the result line
    error_message: str = ""

    @property
    def succeeded(self) -> bool:
        return self.status == ExecutionStatus.SUCCESS


# --------------------------------------------------------------------------- #
# Output for Member 4
# --------------------------------------------------------------------------- #
@dataclass
class AttemptRecord:
    attempt: int
    code: str
    validation: ValidationReport
    execution: Optional[ExecutionResult] = None  # None if validation failed


@dataclass
class ExperimentRecord:
    hypothesis: Hypothesis
    status: ExperimentStatus = ExperimentStatus.ABORTED
    attempts: list[AttemptRecord] = field(default_factory=list)
    final_results: Optional[dict] = None
    error: str = ""
    output_dir: str = ""

    def to_dict(self) -> dict:
        """JSON-friendly dict (used for saving to disk and by the dashboard)."""
        data = _plain(self)
        # asdict() skips @property fields, so add is_valid by hand.
        for attempt, plain in zip(self.attempts, data["attempts"]):
            plain["validation"]["is_valid"] = attempt.validation.is_valid
        return data
