
"""Robust statistical evaluation helpers for Member 4.

Consumes JSON-compatible experiment records.
Does not fabricate statistical values when a field is absent.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def load_experiment_records(output_root: Path | str) -> list[dict[str, Any]]:
    root = Path(output_root)
    if not root.exists():
        return []

    records: list[dict[str, Any]] = []

    for path in sorted(root.glob("*/record.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["_record_path"] = str(path)
                records.append(data)
        except (OSError, json.JSONDecodeError):
            continue

    return records


def _is_valid_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "Not supplied"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def evaluate_record(record: dict[str, Any]) -> dict[str, Any]:
    final = record.get("final_results")

    if not isinstance(final, dict):
        return {
            "available": False,
            "raw": {},
            "interpretation": (
                "No statistical result object is available for this experiment."
            ),
            "quality_checks": [
                {
                    "level": "warning",
                    "message": "No final statistical results are available."
                }
            ],
        }

    p = final.get("p_value")
    effect = final.get("effect_size")
    statistic = final.get("statistic")
    sample_size = final.get("sample_size")
    support = final.get("supports_hypothesis")

    pieces = []
    quality_checks = []

    # P-value validation
    if p is None:
        pieces.append("No numeric p-value was supplied.")
        quality_checks.append({
            "level": "warning",
            "message": "P-value is missing."
        })
    elif not _is_valid_number(p):
        pieces.append("The supplied p-value is not a valid finite number.")
        quality_checks.append({
            "level": "error",
            "message": "P-value must be a finite numeric value."
        })
    elif not 0 <= p <= 1:
        pieces.append(
            "The supplied p-value is outside the usual 0–1 range; "
            "verify the generated analysis."
        )
        quality_checks.append({
            "level": "error",
            "message": "P-value must be between 0 and 1."
        })
    else:
        pieces.append(
            f"The p-value is **{p:.6g}**. "
            + (
                "This is below the conventional 0.05 threshold."
                if p < 0.05
                else "This is not below the conventional 0.05 threshold."
            )
        )

    # Effect-size validation
    if effect is not None:
        if not _is_valid_number(effect):
            quality_checks.append({
                "level": "error",
                "message": "Effect size must be a finite numeric value."
            })
            pieces.append("The supplied effect size is invalid.")
        else:
            pieces.append(
                f"The reported effect size is **{_fmt(effect)}**. "
                "Its practical meaning depends on the statistical test "
                "and effect-size definition."
            )
    else:
        pieces.append("No effect size was supplied.")

    # Test-statistic validation
    if statistic is not None and not _is_valid_number(statistic):
        quality_checks.append({
            "level": "error",
            "message": "Test statistic must be a finite numeric value."
        })

    # Sample-size validation
    if sample_size is None:
        quality_checks.append({
            "level": "warning",
            "message": "Sample size is missing."
        })
    elif not _is_valid_number(sample_size) or sample_size <= 0:
        quality_checks.append({
            "level": "error",
            "message": "Sample size must be a positive finite number."
        })

    # Hypothesis-support field
    if support is True:
        pieces.append(
            "The generated result explicitly marks the hypothesis as supported."
        )
    elif support is False:
        pieces.append(
            "The generated result explicitly marks the hypothesis as not supported."
        )
    else:
        pieces.append(
            "The result does not explicitly state whether the hypothesis is supported."
        )
        quality_checks.append({
            "level": "warning",
            "message": "Hypothesis support is not explicitly reported as a Boolean."
        })

    pieces.append(
        "Statistical significance alone does not prove causation "
        "or practical importance."
    )

    return {
        "available": True,
        "raw": final,
        "p_value_display": _fmt(p),
        "effect_size_display": _fmt(effect),
        "statistic_display": _fmt(statistic),
        "sample_size_display": _fmt(sample_size),
        "supports_hypothesis": support if isinstance(support, bool) else None,
        "interpretation": "\n\n".join(pieces),
        "quality_checks": quality_checks,
    }
