"""Tests for the generate -> validate -> run -> repair loop, using fakes (no Docker, no Gemini)."""

import dataclasses

import pytest

from autosci.code_execution.code_validator import CodeValidator
from autosci.code_execution.experiment_runner import ExperimentRunner
from autosci.config import get_settings
from autosci.models import (
    ExecutionResult,
    ExecutionStatus,
    ExperimentStatus,
    GeneratedCode,
    Hypothesis,
)

GOOD_CODE = (
    "import json\n"
    'print("__AUTOSCI_RESULT__" + json.dumps({"p_value": 0.01}))\n'
)
BAD_CODE = "import os\nprint(os.listdir('/'))\n"


class FakeGenerator:
    """First returns unsafe code, then (when asked to fix) good code."""

    def __init__(self, first_code=BAD_CODE):
        self.first_code = first_code
        self.fix_calls = 0

    def generate(self, hypothesis, dataset_hint=""):
        return GeneratedCode(hypothesis.id, self.first_code, 1, "fake")

    def fix(self, hypothesis, previous_code, feedback, attempt):
        self.fix_calls += 1
        return GeneratedCode(hypothesis.id, GOOD_CODE, attempt, "fake")


class FakeSandbox:
    def __init__(self, result):
        self.result = result
        self.runs = 0

    def run(self, code):
        self.runs += 1
        return self.result


@pytest.fixture
def settings(tmp_path):
    return dataclasses.replace(get_settings(), output_dir=tmp_path, max_code_attempts=3)


def _runner(settings, generator, sandbox):
    return ExperimentRunner(
        generator=generator,
        validator=CodeValidator(settings),
        sandbox=sandbox,
        settings=settings,
    )


HYPOTHESIS = Hypothesis(id="H1", statement="A beats B")


def test_unsafe_code_is_repaired_then_executed(settings):
    ok = ExecutionResult(status=ExecutionStatus.SUCCESS, results={"p_value": 0.01})
    generator, sandbox = FakeGenerator(), FakeSandbox(ok)
    record = _runner(settings, generator, sandbox).run_hypothesis(HYPOTHESIS)

    assert record.status == ExperimentStatus.SUCCESS
    assert len(record.attempts) == 2
    assert not record.attempts[0].validation.is_valid
    assert record.attempts[0].execution is None      # unsafe code was NEVER run
    assert sandbox.runs == 1
    assert record.final_results == {"p_value": 0.01}


def test_runtime_errors_exhaust_attempts(settings):
    failing = ExecutionResult(
        status=ExecutionStatus.RUNTIME_ERROR, exit_code=1, stderr="ValueError: boom",
        error_message="ValueError: boom",
    )
    sandbox = FakeSandbox(failing)
    record = _runner(settings, FakeGenerator(first_code=GOOD_CODE), sandbox).run_hypothesis(HYPOTHESIS)

    assert record.status == ExperimentStatus.EXECUTION_FAILED
    assert len(record.attempts) == 3
    assert sandbox.runs == 3


def test_sandbox_error_aborts_without_retry(settings):
    broken = ExecutionResult(status=ExecutionStatus.SANDBOX_ERROR, error_message="Docker error")
    sandbox = FakeSandbox(broken)
    record = _runner(settings, FakeGenerator(first_code=GOOD_CODE), sandbox).run_hypothesis(HYPOTHESIS)

    assert record.status == ExperimentStatus.ABORTED
    assert len(record.attempts) == 1


def test_artifacts_are_saved(settings, tmp_path):
    ok = ExecutionResult(status=ExecutionStatus.SUCCESS, results={"p_value": 0.5})
    record = _runner(settings, FakeGenerator(first_code=GOOD_CODE), FakeSandbox(ok)).run_hypothesis(HYPOTHESIS)

    folder = tmp_path / "experiments" / "H1"
    assert (folder / "attempt_1.py").exists()
    assert (folder / "record.json").exists()
    assert record.output_dir == str(folder)
