"""Turns a research hypothesis into runnable Python code using Gemini.

Two generators are provided with the same interface:

* ``CodeGenerator``          - uses Gemini through LangChain (the real thing)
* ``OfflineTemplateGenerator`` - returns a fixed t-test script, handy for testing
                                 Docker without an API key.
"""

from __future__ import annotations

import re
from typing import Any

from autosci.code_execution.error_handling import CodeGenerationError
from autosci.code_execution.prompts import SYSTEM_PROMPT, build_fix_prompt, build_generate_prompt
from autosci.config import Settings, get_settings
from autosci.logger import get_logger
from autosci.models import GeneratedCode, Hypothesis, RESULT_MARKER

logger = get_logger(__name__)

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    """Pull the Python code out of an LLM answer (handles ```python fences)."""
    match = _CODE_BLOCK.search(text)
    return (match.group(1) if match else text).strip()


def _content_to_text(content: Any) -> str:
    """LangChain may return a string or a list of content parts; normalise to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(content)


class CodeGenerator:
    """Generate (and repair) experiment scripts with Gemini."""

    def __init__(self, llm: Any = None, settings: Settings | None = None) -> None:
        """
        Args:
            llm: any LangChain chat model (anything with ``.invoke(messages)``).
                 If omitted, a Gemini model is created on first use.
            settings: configuration override (mainly for tests).
        """
        self.settings = settings or get_settings()
        self._llm = llm

    @property
    def model_name(self) -> str:
        return self.settings.gemini_model

    def _get_llm(self) -> Any:
        """Create the Gemini client lazily so importing this file never needs an API key."""
        if self._llm is not None:
            return self._llm
        if not self.settings.google_api_key:
            raise CodeGenerationError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise CodeGenerationError(
                "langchain-google-genai is not installed. Run: pip install -r requirements.txt"
            ) from exc
        self._llm = ChatGoogleGenerativeAI(
            model=self.settings.gemini_model,
            google_api_key=self.settings.google_api_key,
            temperature=self.settings.gemini_temperature,
        )
        return self._llm

    def _ask(self, human_prompt: str) -> str:
        """Send one request to the model and return the plain-text answer."""
        llm = self._get_llm()
        try:
            response = llm.invoke([("system", SYSTEM_PROMPT), ("human", human_prompt)])
        except Exception as exc:  # network, quota, auth ... all become one clear error
            raise CodeGenerationError(f"Gemini request failed: {exc}") from exc
        return _content_to_text(getattr(response, "content", response))

    def _build(self, hypothesis: Hypothesis, answer: str, attempt: int) -> GeneratedCode:
        code = extract_code(answer)
        if not code:
            raise CodeGenerationError("The model returned an empty answer.")
        return GeneratedCode(hypothesis.id, code, attempt, source=self.model_name)

    def generate(self, hypothesis: Hypothesis, dataset_hint: str = "") -> GeneratedCode:
        """First attempt for a hypothesis."""
        logger.info("Generating code for hypothesis %s", hypothesis.id)
        answer = self._ask(build_generate_prompt(hypothesis, dataset_hint))
        return self._build(hypothesis, answer, attempt=1)

    def fix(
        self, hypothesis: Hypothesis, previous_code: str, feedback: str, attempt: int
    ) -> GeneratedCode:
        """Ask the model to repair a script that failed validation or execution."""
        logger.info("Repairing code for hypothesis %s (attempt %d)", hypothesis.id, attempt)
        answer = self._ask(build_fix_prompt(hypothesis, previous_code, feedback))
        return self._build(hypothesis, answer, attempt=attempt)


# --------------------------------------------------------------------------- #
# Offline fallback (no API key needed)
# --------------------------------------------------------------------------- #
_OFFLINE_TEMPLATE = '''\
import json

import numpy as np
from scipy import stats

# Reproducible synthetic data: a control group and a treatment group.
np.random.seed(42)
control = np.random.normal(loc=50.0, scale=10.0, size=200)
treatment = np.random.normal(loc=53.0, scale=10.0, size=200)

# Welch's t-test (does not assume equal variances).
t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

# Cohen's d as the effect size.
pooled_sd = np.sqrt((control.var(ddof=1) + treatment.var(ddof=1)) / 2)
effect_size = (treatment.mean() - control.mean()) / pooled_sd

results = {
    "hypothesis_id": "__HYPOTHESIS_ID__",
    "test_name": "Welch two-sample t-test",
    "statistic": float(t_stat),
    "p_value": float(p_value),
    "effect_size": float(effect_size),
    "sample_size": int(len(control) + len(treatment)),
    "supports_hypothesis": bool(p_value < 0.05),
    "metrics": {
        "control_mean": float(control.mean()),
        "treatment_mean": float(treatment.mean()),
    },
    "summary": "Offline template: compared two simulated groups with a Welch t-test.",
}
print("__RESULT_MARKER__" + json.dumps(results))
'''


class OfflineTemplateGenerator:
    """Same interface as CodeGenerator, but returns a fixed t-test script."""

    model_name = "offline-template"

    def _template(self, hypothesis: Hypothesis, attempt: int) -> GeneratedCode:
        code = _OFFLINE_TEMPLATE.replace("__HYPOTHESIS_ID__", hypothesis.id)
        code = code.replace("__RESULT_MARKER__", RESULT_MARKER)
        return GeneratedCode(hypothesis.id, code, attempt, source=self.model_name)

    def generate(self, hypothesis: Hypothesis, dataset_hint: str = "") -> GeneratedCode:
        return self._template(hypothesis, attempt=1)

    def fix(self, hypothesis: Hypothesis, previous_code: str, feedback: str, attempt: int) -> GeneratedCode:
        return self._template(hypothesis, attempt=attempt)
