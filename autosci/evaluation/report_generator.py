
"""Report formatting utilities for experiment records."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from autosci.agents.critic_agent import CriticAgent


def record_to_csv_row(record: dict[str, Any]) -> dict[str, Any]:
    h = record.get("hypothesis") or {}
    result = record.get("final_results") or {}
    attempts = record.get("attempts") or []

    durations = [
        (a.get("execution") or {}).get("duration_seconds")
        for a in attempts
        if isinstance(a, dict)
        and (a.get("execution") or {}).get("duration_seconds") is not None
    ]

    return {
        "hypothesis_id": h.get("id"),
        "hypothesis": h.get("statement"),
        "status": record.get("status"),
        "attempt_count": len(attempts),
        "p_value": result.get("p_value"),
        "statistic": result.get("statistic"),
        "effect_size": result.get("effect_size"),
        "sample_size": result.get("sample_size"),
        "supports_hypothesis": result.get("supports_hypothesis"),
        "total_execution_seconds": sum(durations) if durations else None,
        "error": record.get("error"),
    }


def build_markdown_report(record: dict[str, Any]) -> str:
    h = record.get("hypothesis") or {}
    result = record.get("final_results") or {}
    attempts = record.get("attempts") or []

    # Independent Critic Agent review
    critic = CriticAgent().review(record)

    lines = [
        f"# Experiment report: {h.get('id', 'Unknown')}",
        "",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Status:** {record.get('status', 'unknown')}",
        "",
        "## Hypothesis",
        h.get("statement", "No hypothesis statement recorded."),
        "",
        "## Research context",
        f"**Rationale:** {h.get('rationale') or 'Not supplied'}",
        f"**Expected outcome:** {h.get('expected_outcome') or 'Not supplied'}",
        f"**Variables:** {', '.join(map(str, h.get('variables') or [])) or 'Not supplied'}",
        f"**Test plan:** {h.get('test_plan') or 'Not supplied'}",
        "",
        "## Statistical results",
    ]

    if result:
        for key in (
            "test_name",
            "statistic",
            "p_value",
            "effect_size",
            "sample_size",
            "supports_hypothesis",
            "summary",
        ):
            if key in result:
                label = key.replace("_", " ").title()
                value = result[key]

                if key == "supports_hypothesis":
                    label = "Pipeline-reported hypothesis support"

                lines.append(f"- **{label}:** {value}")

        if result.get("metrics"):
            lines += [
                "",
                "### Additional metrics",
                "```json",
                json.dumps(result["metrics"], indent=2),
                "```",
            ]
    else:
        lines.append("No successful statistical result was recorded.")

    # Independent scientific quality review
    lines += [
        "",
        "## Independent Critic Agent Review",
        f"**Verdict:** {critic['verdict']}",
        f"**Errors:** {critic['errors']}",
        f"**Warnings:** {critic['warnings']}",
        "",
        "### Findings",
    ]

    if critic["findings"]:
        for finding in critic["findings"]:
            lines.append(
                f"- **{finding['level'].upper()}:** {finding['message']}"
            )
    else:
        lines.append("No critic findings were reported.")

    lines += ["", "## Execution attempts"]

    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue

        validation = attempt.get("validation") or {}
        execution = attempt.get("execution") or {}

        execution_status = getattr(
            execution.get("status"),
            "value",
            execution.get("status", "Not run"),
        )

        lines += [
            f"### Attempt {attempt.get('attempt', '?')}",
            f"- Validation valid: {validation.get('is_valid', False)}",
            f"- Execution status: {execution_status}",
            f"- Duration (seconds): {execution.get('duration_seconds', 'Not run')}",
        ]

        if execution.get("error_message"):
            lines.append(
                f"- Execution error: {execution['error_message']}"
            )

        issues = validation.get("issues") or []
        if issues:
            lines.append("- Validation issues:")
            for issue in issues:
                if isinstance(issue, dict):
                    lines.append(
                        f"  - [{issue.get('level', 'info')}] "
                        f"{issue.get('message', '')}"
                    )

    if record.get("error"):
        lines += ["", "## Error / notes", str(record["error"])]

    lines += [
        "",
        "## Limitations",
        "The statistical values and hypothesis-support field above are "
        "reported by the experiment pipeline.",
        "The Critic Agent provides independent rule-based quality checks; "
        "it is not a complete proof of scientific validity.",
        "A valid p-value or successful execution does not by itself establish "
        "that the selected statistical test matches the hypothesis.",
        "Verify the dataset, statistical assumptions, sample selection, "
        "experimental design, and reproducibility before treating the "
        "result as scientific evidence.",
        "",
    ]

    return "\n".join(lines)
