"""Orchestrates the full Member 3 pipeline for each hypothesis:

    generate code -> validate -> run in Docker -> (if it fails) send feedback
    to the LLM and try again, up to MAX_CODE_ATTEMPTS times.

The runner never executes code itself; it only coordinates the generator,
validator and sandbox, which makes each piece easy to test separately.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from autosci.code_execution.code_generator import CodeGenerator
from autosci.code_execution.code_validator import CodeValidator
from autosci.code_execution.docker_sandbox import DockerSandbox
from autosci.code_execution.error_handling import (
    CodeGenerationError,
    SandboxError,
    build_execution_feedback,
    build_validation_feedback,
    is_retryable,
)
from autosci.config import Settings, get_settings
from autosci.logger import get_logger
from autosci.models import (
    AttemptRecord,
    ExecutionStatus,
    ExperimentRecord,
    ExperimentStatus,
    GeneratedCode,
    Hypothesis,
)

logger = get_logger(__name__)


class ExperimentRunner:
    """Run experiments for one or many hypotheses."""

    def __init__(
        self,
        generator: Any = None,
        validator: Optional[CodeValidator] = None,
        sandbox: Optional[DockerSandbox] = None,
        settings: Optional[Settings] = None,
        save_artifacts: bool = True,
    ) -> None:
        """Every part can be replaced (e.g. with fakes in unit tests)."""
        self.settings = settings or get_settings()
        self.generator = generator or CodeGenerator(settings=self.settings)
        self.validator = validator or CodeValidator(settings=self.settings)
        self.sandbox = sandbox or DockerSandbox(settings=self.settings)
        self.save_artifacts = save_artifacts

    # ------------------------------------------------------------------ #
    def run_hypothesis(self, hypothesis: Hypothesis, dataset_hint: str = "") -> ExperimentRecord:
        """Generate, validate and execute an experiment for ONE hypothesis."""
        record = ExperimentRecord(hypothesis=hypothesis)
        code: Optional[GeneratedCode] = None
        feedback = ""

        for attempt in range(1, self.settings.max_code_attempts + 1):
            logger.info("[%s] attempt %d/%d", hypothesis.id, attempt, self.settings.max_code_attempts)

            # --- 1. Generate (first time) or repair (after a failure) ---
            try:
                if code is None:
                    code = self.generator.generate(hypothesis, dataset_hint)
                else:
                    code = self.generator.fix(hypothesis, code.code, feedback, attempt)
            except CodeGenerationError as exc:
                record.status, record.error = ExperimentStatus.ABORTED, str(exc)
                break

            # --- 2. Validate BEFORE anything is executed ---
            report = self.validator.validate(code.code)
            attempt_record = AttemptRecord(attempt=attempt, code=code.code, validation=report)
            record.attempts.append(attempt_record)

            if not report.is_valid:
                logger.warning("[%s] validation failed:\n%s", hypothesis.id, report.summary())
                record.status = ExperimentStatus.VALIDATION_FAILED
                record.error = report.summary()
                feedback = build_validation_feedback(report)
                continue  # ask the LLM to fix it

            # --- 3. Execute inside the Docker sandbox ---
            try:
                execution = self.sandbox.run(code.code)
            except SandboxError as exc:  # Docker not running / image missing
                record.status, record.error = ExperimentStatus.ABORTED, str(exc)
                break
            attempt_record.execution = execution

            if execution.succeeded:
                record.status = ExperimentStatus.SUCCESS
                record.final_results = execution.results
                record.error = ""
                break

            # --- 4. Failed: decide whether another attempt makes sense ---
            record.error = execution.error_message
            if execution.status == ExecutionStatus.SANDBOX_ERROR:
                record.status = ExperimentStatus.ABORTED
                break
            record.status = ExperimentStatus.EXECUTION_FAILED
            if not is_retryable(execution.status):
                break
            feedback = build_execution_feedback(execution)

        if self.save_artifacts:
            self._save(record)
        logger.info("[%s] finished with status: %s", hypothesis.id, record.status.value)
        return record

    def run_many(self, hypotheses: list[Hypothesis], dataset_hint: str = "") -> list[ExperimentRecord]:
        """Run several hypotheses one after another."""
        return [self.run_hypothesis(h, dataset_hint) for h in hypotheses]

    # ------------------------------------------------------------------ #
    def _save(self, record: ExperimentRecord) -> None:
        """Write every attempt's script and a record.json for Member 4."""
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", record.hypothesis.id) or "hypothesis"
        folder: Path = self.settings.output_dir / "experiments" / safe_id
        folder.mkdir(parents=True, exist_ok=True)
        for attempt in record.attempts:
            (folder / f"attempt_{attempt.attempt}.py").write_text(attempt.code, encoding="utf-8")
        (folder / "record.json").write_text(
            json.dumps(record.to_dict(), indent=2), encoding="utf-8"
        )
        record.output_dir = str(folder)
