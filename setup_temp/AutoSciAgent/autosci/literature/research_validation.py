"""Validation for literature retrieval evidence."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any


REQUIRED_FIELDS = [
    "chunk_id",
    "paper_id",
    "source_file",
    "chunk_number",
    "distance_score",
    "research_content",
]


def validate_evidence_record(record: Any) -> list[str]:
    if not isinstance(record, dict):
        return ["Evidence record must be a dictionary."]

    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in record:
            errors.append(f"Missing required field: {field}")

    for field in ("chunk_id", "paper_id", "source_file"):
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Invalid {field}.")
        elif value.strip().casefold() == "unknown":
            errors.append(f"Missing metadata: {field}")

    chunk_number = record.get("chunk_number")
    if (
        isinstance(chunk_number, bool)
        or not isinstance(chunk_number, int)
        or chunk_number < 1
    ):
        errors.append("Invalid chunk_number.")

    distance = record.get("distance_score")
    if (
        isinstance(distance, bool)
        or not isinstance(distance, Real)
        or not math.isfinite(float(distance))
        or float(distance) < 0
    ):
        errors.append("Invalid distance_score.")

    content = record.get("research_content")
    if not isinstance(content, str) or not content.strip():
        errors.append("Research content is empty or invalid.")

    return errors


def validate_evidence(evidence: Any) -> dict[str, Any]:
    if not isinstance(evidence, list):
        return {
            "valid": False,
            "total_records": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "errors": ["Evidence must be a list."],
        }

    errors: list[dict[str, Any]] = []
    valid_records = 0
    for index, record in enumerate(evidence):
        record_errors = validate_evidence_record(record)
        if record_errors:
            errors.extend(
                {"record_number": index + 1, "error": error}
                for error in record_errors
            )
        else:
            valid_records += 1

    invalid_records = len(evidence) - valid_records
    return {
        "valid": invalid_records == 0,
        "total_records": len(evidence),
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "errors": errors,
    }
