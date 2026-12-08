"""Independent quality checks for completed scientific experiments."""

from __future__ import annotations

import math
from typing import Any


class CriticAgent:

    def review(self, record: dict[str, Any]) -> dict[str, Any]:
        findings = []

        def add(level: str, message: str) -> None:
            findings.append({"level": level, "message": message})

        hypothesis = record.get("hypothesis", {})
        statement = str(hypothesis.get("statement", "")).lower()

        status = record.get("status")
        if status != "success":
            add("error", f"Experiment status is '{status}', not success.")

        attempts = record.get("attempts", [])
        if not isinstance(attempts, list) or not attempts:
            add("warning", "No experiment attempts are available.")
            attempts = []

        code_parts = []

        for index, attempt in enumerate(attempts, start=1):
            if not isinstance(attempt, dict):
                add("warning", f"Attempt {index} has an invalid structure.")
                continue

            code_parts.append(str(attempt.get("code", "")))

            validation = attempt.get("validation", {})
            if isinstance(validation, dict):
                for issue in validation.get("issues", []):
                    if not isinstance(issue, dict):
                        continue
                    level = issue.get("level", "warning")
                    if level in ("error", "warning"):
                        add(level, f"Attempt {index}: {issue.get('message', 'Validation issue.')}")

        code = "\n".join(code_parts).lower()
        results = record.get("final_results")

        if not isinstance(results, dict):
            add("error", "No final statistical results are available.")
        else:
            p_value = results.get("p_value")

            if isinstance(p_value, bool) or not isinstance(p_value, (int, float)):
                add("warning", "A numeric p-value is not available.")
            elif not math.isfinite(p_value) or not 0 <= p_value <= 1:
                add("error", "The p-value is outside the valid range [0, 1].")

            sample_size = results.get("sample_size")

            if isinstance(sample_size, bool) or not isinstance(sample_size, (int, float)):
                add("warning", "A numeric sample size is not available.")
            elif not math.isfinite(sample_size) or sample_size <= 0:
                add("error", "Sample size must be positive and finite.")

            support = results.get("supports_hypothesis")
            if not isinstance(support, bool):
                add("warning", "Hypothesis support is not explicitly reported.")

            effect = results.get("effect_size")
            if effect is not None:
                if isinstance(effect, bool) or not isinstance(effect, (int, float)):
                    add("warning", "Effect size is not numeric.")
                elif not math.isfinite(effect):
                    add("error", "Effect size is not finite.")

        # Check whether the experiment measures the stated hypothesis.
        if "standard error" in statement or "standard_error" in statement:
            measures_se = any(term in code for term in (
                "standard_error", "standard error", "sem(", "stats.sem("
            ))

            varies_sample_size = any(term in code for term in (
                "sample_sizes", "sample_size_values", "n_values",
                "sample_sizes_to_test"
            ))

            if not measures_se:
                add(
                    "error",
                    "Hypothesis concerns standard error, but the generated code does not calculate standard error."
                )

            if not varies_sample_size:
                add(
                    "error",
                    "Hypothesis concerns increasing sample size, but the generated code does not test multiple sample sizes."
                )

        errors = sum(item["level"] == "error" for item in findings)
        warnings = sum(item["level"] == "warning" for item in findings)

        verdict = (
            "REJECT" if errors
            else "REVIEW_REQUIRED" if warnings
            else "PASS"
        )

        return {
            "verdict": verdict,
            "errors": errors,
            "warnings": warnings,
            "findings": findings,
        }


def critique_record(record: dict[str, Any]) -> dict[str, Any]:
    return CriticAgent().review(record)
