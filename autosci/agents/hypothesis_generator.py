"""Evidence-grounded hypothesis generation and deterministic candidate ranking."""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, Field

from autosci.agents.llm import AgentError, create_gemini, invoke_json
from autosci.agents.prompts import HYPOTHESIS_PROMPT, HYPOTHESIS_SYSTEM
from autosci.agents.schemas import (
    CandidateHypothesis,
    HypothesisEvaluation,
    LiteratureReview,
)
from autosci.config import Settings

MIN_SUPPORTING_PASSAGE_CHARS = 40
MIN_SUPPORTING_PASSAGE_WORDS = 6
NEAR_DUPLICATE_SIMILARITY_THRESHOLD = 0.92


class _CandidateBatch(BaseModel):
    candidates: list[CandidateHypothesis] = Field(default_factory=list)


class HypothesisGenerator:
    """Generate once, validate citations and rank with a transparent heuristic."""

    def __init__(
        self,
        llm: Any = None,
        settings: Settings | None = None,
        max_candidates: int = 5,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self.max_candidates = max(1, max_candidates)

    def generate_candidates(self, review: LiteratureReview) -> list[CandidateHypothesis]:
        if not review.sufficient_evidence or not review.gaps:
            return []
        if self._llm is None:
            self._llm = create_gemini(self._settings)
        prompt = HYPOTHESIS_PROMPT.format(
            max_candidates=self.max_candidates,
            review=json.dumps(review.model_dump(mode="json"), ensure_ascii=False),
        )
        batch = invoke_json(self._llm, HYPOTHESIS_SYSTEM, prompt, _CandidateBatch)
        paper_ids = {analysis.paper_id for analysis in review.paper_analyses}
        source_ids = {
            analysis.paper_id: {
                source_id
                for evidence in (
                    analysis.findings
                    + analysis.reported_limitations
                    + analysis.inferred_limitations
                )
                if (source_id := evidence.source_id)
            }
            for analysis in review.paper_analyses
        }
        gap_ids = {gap.gap_id for gap in review.gaps}
        gaps_by_id = {gap.gap_id: gap for gap in review.gaps}
        seen_candidate_ids: set[str] = set()
        for candidate in batch.candidates:
            if candidate.research_gap_id not in gap_ids:
                raise AgentError(f"Candidate references unknown research gap: {candidate.research_gap_id}.")
            if candidate.candidate_id in seen_candidate_ids:
                raise AgentError(f"Duplicate candidate ID: {candidate.candidate_id}.")
            seen_candidate_ids.add(candidate.candidate_id)
            for evidence in candidate.supporting_evidence:
                if evidence.paper_id not in paper_ids:
                    raise AgentError(f"Candidate cites unknown paper ID: {evidence.paper_id}.")
            gap_paper_ids = {
                evidence.paper_id
                for evidence in gaps_by_id[candidate.research_gap_id].supporting_evidence
            }
            verified_passages: dict[tuple[str, str], list[str]] = {}
            for gap_evidence in gaps_by_id[candidate.research_gap_id].supporting_evidence:
                source_id = gap_evidence.source_id
                passage = _normalize_passage(gap_evidence.supporting_passage)
                if (
                    not isinstance(source_id, str)
                    or not source_id.strip()
                    or not _is_meaningful_passage(passage)
                ):
                    raise AgentError(
                        "Research gap evidence must include a source ID and supporting passage."
                    )
                verified_passages.setdefault(
                    (gap_evidence.paper_id, source_id), []
                ).append(passage)
            for evidence in candidate.supporting_evidence:
                if gap_paper_ids and evidence.paper_id not in gap_paper_ids:
                    raise AgentError(
                        f"Candidate evidence does not support its cited gap: {candidate.research_gap_id}."
                    )
                known_sources = source_ids.get(evidence.paper_id, set())
                source_id = evidence.source_id
                if not isinstance(source_id, str) or not source_id.strip():
                    raise AgentError(
                        "Hypothesis supporting evidence must include a non-empty source ID."
                    )
                if source_id not in known_sources:
                    raise AgentError(f"Candidate cites unknown source ID: {evidence.source_id}.")
                passage = _normalize_passage(evidence.supporting_passage)
                verified = verified_passages.get((evidence.paper_id, source_id), [])
                if (
                    not _is_meaningful_passage(passage)
                    or not any(passage in source for source in verified)
                ):
                    raise AgentError(
                        "Hypothesis supporting passage is empty or does not match "
                        f"verified source {source_id}."
                    )
        _reject_duplicate_statements(batch.candidates)
        return batch.candidates[: self.max_candidates]

    @staticmethod
    def evaluate_candidates(
        candidates: list[CandidateHypothesis],
    ) -> list[HypothesisEvaluation]:
        """Rank on completeness, testability and traceable evidence, not LLM claims."""
        evaluations = []
        for candidate in candidates:
            evidence_score = min(len({e.paper_id for e in candidate.supporting_evidence}) / 2, 1)
            design_score = sum(
                bool(value)
                for value in (
                    candidate.proposed_dataset,
                    candidate.baseline_methodology,
                    candidate.experimental_methodology,
                    candidate.falsification_criteria,
                    candidate.evaluation_metrics,
                    candidate.independent_variables,
                    candidate.dependent_variables,
                )
            ) / 7
            score = round(0.45 * evidence_score + 0.35 * design_score + 0.20 * candidate.confidence, 4)
            evaluations.append(
                HypothesisEvaluation(
                    candidate_id=candidate.candidate_id,
                    score=score,
                    rationale=(
                        f"Deterministic score: evidence coverage={evidence_score:.2f}, "
                        f"experimental completeness={design_score:.2f}, "
                        f"model-reported confidence={candidate.confidence:.2f}."
                    ),
                )
            )
        return sorted(evaluations, key=lambda item: (-item.score, item.candidate_id))


def _reject_duplicate_statements(
    candidates: list[CandidateHypothesis],
) -> None:
    seen: list[tuple[str, str]] = []
    for candidate in candidates:
        normalized = " ".join(candidate.statement.split()).casefold()
        for previous_id, previous_statement in seen:
            similarity = SequenceMatcher(
                None, previous_statement, normalized, autojunk=False
            ).ratio()
            if (
                normalized == previous_statement
                or similarity >= NEAR_DUPLICATE_SIMILARITY_THRESHOLD
            ):
                raise AgentError(
                    "Duplicate or near-duplicate hypothesis statements detected "
                    f"for candidate IDs {previous_id!r} and {candidate.candidate_id!r}."
                )
        seen.append((candidate.candidate_id, normalized))


def _normalize_passage(text: str | None) -> str:
    """Normalize whitespace only, retaining the passage's exact wording."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.split())


def _is_meaningful_passage(passage: str) -> bool:
    """Require a sentence-sized excerpt: 40 chars and at least 6 word tokens."""
    words = [
        word for word in passage.split()
        if any(character.isalnum() for character in word)
    ]
    return (
        len(passage) >= MIN_SUPPORTING_PASSAGE_CHARS
        and len(words) >= MIN_SUPPORTING_PASSAGE_WORDS
    )
