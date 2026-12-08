"""Prompt templates sent to Gemini.

Keeping prompts in their own file makes them easy to tweak without touching
the logic in ``code_generator.py``.
"""

from __future__ import annotations

from autosci.code_execution.code_validator import ALLOWED_MODULES
from autosci.models import Hypothesis, RESULT_MARKER

_ALLOWED = ", ".join(sorted(m for m in ALLOWED_MODULES if m != "__future__"))

SYSTEM_PROMPT = f"""You are an expert research data scientist. You write a SINGLE, \
self-contained Python 3.11 script that statistically tests a scientific hypothesis.

SANDBOX RULES (the script is machine-checked, violations are rejected):
- Allowed imports ONLY: {_ALLOWED}.
- No internet, no files: never read or write files, never use open(), eval(), exec(), \
os, sys, subprocess, socket, requests or pickle.
- There is NO dataset on disk. Generate realistic SYNTHETIC data inside the script with \
numpy (use np.random.seed(42) so results are reproducible), unless the task gives you \
a small inline dataset.
- Keep it fast: it must finish in well under 30 seconds and use little memory \
(for example at most a few thousand rows).
- Do not plot. Do not use input().

OUTPUT CONTRACT (very important):
The LAST thing the script prints must be exactly one line:
    print("{RESULT_MARKER}" + json.dumps(results))
where `results` is a dict with these keys:
  hypothesis_id (str), test_name (str), statistic (float), p_value (float),
  effect_size (float or null), sample_size (int), supports_hypothesis (bool, \
using alpha = 0.05), metrics (dict of extra numeric values), summary (one plain-English sentence).
Convert numpy numbers with float(...) / int(...) / bool(...) before json.dumps.

STYLE: clear variable names and short comments for every step.
Return ONLY the Python code inside one ```python code block. No explanations."""


def build_generate_prompt(hypothesis: Hypothesis, dataset_hint: str = "") -> str:
    """Human message used for the first attempt."""
    variables = ", ".join(hypothesis.variables) if hypothesis.variables else "not specified"
    return (
        f"Hypothesis ID: {hypothesis.id}\n"
        f"Hypothesis: {hypothesis.statement}\n"
        f"Rationale: {hypothesis.rationale or 'not provided'}\n"
        f"Variables: {variables}\n"
        f"Expected outcome: {hypothesis.expected_outcome or 'not provided'}\n"
        f"Suggested test plan: {hypothesis.test_plan or 'choose an appropriate statistical test'}\n"
        f"Dataset hint: {dataset_hint or 'none - simulate suitable synthetic data'}\n\n"
        "Write the experiment script now."
    )


def build_fix_prompt(hypothesis: Hypothesis, previous_code: str, feedback: str) -> str:
    """Human message used when a previous attempt failed."""
    return (
        f"Hypothesis ID: {hypothesis.id}\n"
        f"Hypothesis: {hypothesis.statement}\n\n"
        "Your previous script:\n"
        f"```python\n{previous_code}\n```\n\n"
        f"What went wrong:\n{feedback}\n\n"
        "Return the complete corrected script (not a diff)."
    )
