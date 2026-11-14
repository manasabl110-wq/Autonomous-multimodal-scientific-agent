"""Error handling for the Code Generation & Execution module.

This file has three jobs:
1. Define our own exception classes (so callers can catch specific problems).
2. Classify what went wrong in a failed experiment run.
3. Turn errors into short feedback text that is sent back to Gemini so it can
   fix its own code (the "self-correction loop").
"""

from __future__ import annotations

from enum import Enum

from autosci.models import ExecutionResult, ExecutionStatus, ValidationReport


# --------------------------------------------------------------------------- #
# 1. Exceptions
# --------------------------------------------------------------------------- #
class AutoSciError(Exception):
    """Base class for every error raised by this project."""


class CodeGenerationError(AutoSciError):
    """The LLM could not produce usable code (no API key, API failure, ...)."""


class SandboxError(AutoSciError):
    """Something is wrong with the Docker sandbox itself."""


class DockerUnavailableError(SandboxError):
    """Docker is not installed or the Docker daemon is not running."""


class SandboxImageError(SandboxError):
    """The sandbox Docker image is missing or could not be built."""


# --------------------------------------------------------------------------- #
# 2. Classification
# --------------------------------------------------------------------------- #
class ErrorCategory(str, Enum):
    SYNTAX = "syntax_error"
    MISSING_MODULE = "missing_module"
    NAME_OR_ATTRIBUTE = "name_or_attribute_error"
    DATA = "data_error"
    NUMERIC = "numeric_error"
    TIMEOUT = "timeout"
    MEMORY = "memory"
    NO_RESULT = "no_result"
    SANDBOX = "sandbox"
    UNKNOWN = "unknown"


# Python exception name  ->  category
_EXCEPTION_TO_CATEGORY = {
    "SyntaxError": ErrorCategory.SYNTAX,
    "IndentationError": ErrorCategory.SYNTAX,
    "ModuleNotFoundError": ErrorCategory.MISSING_MODULE,
    "ImportError": ErrorCategory.MISSING_MODULE,
    "NameError": ErrorCategory.NAME_OR_ATTRIBUTE,
    "UnboundLocalError": ErrorCategory.NAME_OR_ATTRIBUTE,
    "AttributeError": ErrorCategory.NAME_OR_ATTRIBUTE,
    "ValueError": ErrorCategory.DATA,
    "TypeError": ErrorCategory.DATA,
    "KeyError": ErrorCategory.DATA,
    "IndexError": ErrorCategory.DATA,
    "ZeroDivisionError": ErrorCategory.NUMERIC,
    "FloatingPointError": ErrorCategory.NUMERIC,
    "OverflowError": ErrorCategory.NUMERIC,
    "LinAlgError": ErrorCategory.NUMERIC,
    "MemoryError": ErrorCategory.MEMORY,
}

# Advice sent to the LLM for each category.
_HINTS = {
    ErrorCategory.SYNTAX: "Fix the Python syntax error and return the full corrected script.",
    ErrorCategory.MISSING_MODULE: (
        "Only numpy, pandas, scipy, scikit-learn and the standard library are installed. "
        "Remove or replace the unavailable import."
    ),
    ErrorCategory.NAME_OR_ATTRIBUTE: (
        "A variable, function or attribute does not exist. Check spelling, imports and "
        "that everything is defined before use."
    ),
    ErrorCategory.DATA: (
        "Check array shapes, dtypes, column names and indexes. Generate the synthetic data "
        "inside the script so it always has the shape you expect."
    ),
    ErrorCategory.NUMERIC: "Guard against division by zero, singular matrices and overflow.",
    ErrorCategory.TIMEOUT: (
        "The script ran too long. Use much smaller sample sizes, fewer iterations and "
        "no unbounded loops."
    ),
    ErrorCategory.MEMORY: "The script used too much memory. Use far smaller arrays/datasets.",
    ErrorCategory.NO_RESULT: (
        "The script must end by printing one line: "
        '"__AUTOSCI_RESULT__" + json.dumps(results). Convert numpy values to float/int first.'
    ),
    ErrorCategory.SANDBOX: "Infrastructure problem; the code itself may be fine.",
    ErrorCategory.UNKNOWN: "Read the error below and fix the script.",
}


def extract_error_line(stderr: str) -> str:
    """Return the last non-empty line of stderr (usually 'ValueError: ...')."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def classify_execution(result: ExecutionResult) -> ErrorCategory:
    """Decide which kind of problem a failed ExecutionResult represents."""
    if result.status == ExecutionStatus.TIMEOUT:
        return ErrorCategory.TIMEOUT
    if result.status == ExecutionStatus.OUT_OF_MEMORY:
        return ErrorCategory.MEMORY
    if result.status == ExecutionStatus.NO_RESULT:
        return ErrorCategory.NO_RESULT
    if result.status == ExecutionStatus.SANDBOX_ERROR:
        return ErrorCategory.SANDBOX

    # Runtime error: look at the exception name on the last stderr line.
    last_line = extract_error_line(result.stderr)
    exception_name = last_line.split(":")[0].strip().split(".")[-1]
    return _EXCEPTION_TO_CATEGORY.get(exception_name, ErrorCategory.UNKNOWN)


# --------------------------------------------------------------------------- #
# 3. Feedback for the LLM
# --------------------------------------------------------------------------- #
def build_execution_feedback(result: ExecutionResult, max_stderr_lines: int = 15) -> str:
    """Explain a failed run so the LLM can repair its script."""
    category = classify_execution(result)
    lines = [
        "The previous version of the script failed inside the sandbox.",
        f"Status: {result.status.value}",
        f"Problem type: {category.value}",
    ]
    if result.error_message:
        lines.append(f"Error: {result.error_message}")
    lines.append(f"Hint: {_HINTS[category]}")

    stderr_tail = result.stderr.strip().splitlines()[-max_stderr_lines:]
    if stderr_tail:
        lines.append("Last lines of stderr:")
        lines.extend(stderr_tail)
    return "\n".join(lines)


def build_validation_feedback(report: ValidationReport) -> str:
    """Explain why the safety validator rejected the script."""
    lines = ["The script was rejected by the safety validator. Fix every error below:"]
    for issue in report.errors:
        where = f"line {issue.lineno}: " if issue.lineno else ""
        lines.append(f"- {where}{issue.message}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Retry policy
# --------------------------------------------------------------------------- #
# Problems the LLM can plausibly fix by rewriting the code. A SANDBOX_ERROR is
# NOT in this set: retrying will not repair a broken Docker installation.
RETRYABLE_STATUSES = {
    ExecutionStatus.RUNTIME_ERROR,
    ExecutionStatus.TIMEOUT,
    ExecutionStatus.OUT_OF_MEMORY,
    ExecutionStatus.NO_RESULT,
}


def is_retryable(status: ExecutionStatus) -> bool:
    return status in RETRYABLE_STATUSES
