"""Evidence-grounded hypothesis generation and deterministic candidate ranking."""

from __future__ import annotations

import json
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
            gap_paper_ids = {
                evidence.paper_id
                for evidence in gaps_by_id[candidate.research_gap_id].supporting_evidence
            }
            for evidence in candidate.supporting_evidence:
                if evidence.paper_id not in paper_ids:
                    raise AgentError(f"Candidate cites unknown paper ID: {evidence.paper_id}.")
                if gap_paper_ids and evidence.paper_id not in gap_paper_ids:
                    raise AgentError(
                        f"Candidate evidence does not support its cited gap: {candidate.research_gap_id}."
                    )
                known_sources = source_ids.get(evidence.paper_id, set())
                if evidence.source_id and known_sources and evidence.source_id not in known_sources:
                    raise AgentError(f"Candidate cites unknown source ID: {evidence.source_id}.")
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
