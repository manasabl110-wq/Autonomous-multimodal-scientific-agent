"""Unit tests for error classification and LLM feedback."""

from autosci.code_execution.error_handling import (
    ErrorCategory,
    build_execution_feedback,
    build_validation_feedback,
    classify_execution,
    is_retryable,
)
from autosci.models import ExecutionResult, ExecutionStatus, ValidationReport


def _runtime_error(stderr: str) -> ExecutionResult:
    return ExecutionResult(status=ExecutionStatus.RUNTIME_ERROR, exit_code=1, stderr=stderr)


def test_missing_module_is_classified():
    stderr = "Traceback (most recent call last):\nModuleNotFoundError: No module named 'torch'"
    assert classify_execution(_runtime_error(stderr)) == ErrorCategory.MISSING_MODULE


def test_value_error_is_data_error():
    assert classify_execution(_runtime_error("ValueError: shapes do not match")) == ErrorCategory.DATA


def test_status_based_categories():
    assert classify_execution(ExecutionResult(status=ExecutionStatus.TIMEOUT)) == ErrorCategory.TIMEOUT
    assert classify_execution(ExecutionResult(status=ExecutionStatus.OUT_OF_MEMORY)) == ErrorCategory.MEMORY
    assert classify_execution(ExecutionResult(status=ExecutionStatus.NO_RESULT)) == ErrorCategory.NO_RESULT


def test_feedback_contains_error_line():
    result = _runtime_error("Traceback...\nKeyError: 'score'")
    feedback = build_execution_feedback(result)
    assert "KeyError: 'score'" in feedback
    assert "data_error" in feedback


def test_validation_feedback_lists_each_error():
    report = ValidationReport()
    report.add("error", "Import of 'os' is not allowed in the sandbox.", 3)
    text = build_validation_feedback(report)
    assert "line 3" in text and "'os'" in text


def test_sandbox_errors_are_not_retryable():
    assert not is_retryable(ExecutionStatus.SANDBOX_ERROR)
    assert is_retryable(ExecutionStatus.RUNTIME_ERROR)
    assert is_retryable(ExecutionStatus.TIMEOUT)
