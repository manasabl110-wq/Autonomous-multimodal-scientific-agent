"""Validated intermediate contracts for Member 2 research workflows."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from autosci.models import Hypothesis


class AgentSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextChunk(AgentSchema):
    """A passage from a paper, retaining the retrieval/source identifier."""

    source_id: str | None = None
    text: str


class ResearchPaperInput(AgentSchema):
    """Member 1's integration-neutral paper input protocol."""

    paper_id: str
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    publication_status: str | None = None
    url: str | None = None
    abstract: str = ""
    text_chunks: list[str | TextChunk] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def accept_common_member_one_names(cls, value: Any) -> Any:
        if isinstance(value, dict):
            value = dict(value)
            if "paper_id" not in value:
                value["paper_id"] = value.pop("id", value.pop("source_id", None))
            if "text_chunks" not in value and "chunks" in value:
                value["text_chunks"] = value.pop("chunks")
        return value

    def content_for_review(self) -> str:
        chunks = [
            chunk if isinstance(chunk, str) else chunk.text
            for chunk in self.text_chunks
        ]
        return "\n\n".join(part for part in [self.abstract, *chunks] if part.strip())


class EvidenceStatement(AgentSchema):
    claim: str
    paper_id: str
    source_id: str | None = None
    supporting_passage: str | None = None
    evidence_type: Literal["reported_finding", "author_limitation", "inference", "other"] = "other"


class PaperAnalysis(AgentSchema):
    paper_id: str
    research_objectives: list[str] = Field(default_factory=list)
    research_questions: list[str] = Field(default_factory=list)
    methodologies: list[str] = Field(default_factory=list)
    models_algorithms: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    findings: list[EvidenceStatement] = Field(default_factory=list)
    reported_limitations: list[EvidenceStatement] = Field(default_factory=list)
    inferred_limitations: list[EvidenceStatement] = Field(default_factory=list)
    future_directions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ResearchGap(AgentSchema):
    gap_id: str
    description: str
    supporting_evidence: list[EvidenceStatement] = Field(default_factory=list)
    evidence_strength: Literal["low", "moderate", "strong"] = "low"
    uncertainty: str = ""


class LiteratureReview(AgentSchema):
    topic: str
    paper_analyses: list[PaperAnalysis] = Field(default_factory=list)
    comparative_summary: str = ""
    similarities: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    gaps: list[ResearchGap] = Field(default_factory=list)
    sufficient_evidence: bool = False
    insufficiency_reason: str = ""


class CandidateHypothesis(AgentSchema):
    candidate_id: str
    statement: str
    research_gap_id: str
    rationale: str
    supporting_evidence: list[EvidenceStatement] = Field(min_length=1)
    independent_variables: list[str] = Field(min_length=1)
    dependent_variables: list[str] = Field(min_length=1)
    control_variables: list[str] = Field(default_factory=list)
    expected_outcome: str
    proposed_dataset: str
    baseline_methodology: str
    experimental_methodology: str
    evaluation_metrics: list[str] = Field(min_length=1)
    confounding_factors: list[str] = Field(default_factory=list)
    falsification_criteria: str
    confidence: float = Field(ge=0, le=1)
    evidence_strength_explanation: str
    novelty_status: Literal["unassessed", "provisional"] = "provisional"

    @model_validator(mode="after")
    def require_testable_statement(self) -> "CandidateHypothesis":
        if len(self.statement.strip()) < 12:
            raise ValueError("Hypothesis statement must be specific and testable.")
        for field_name, value in (
            ("expected_outcome", self.expected_outcome),
            ("proposed_dataset", self.proposed_dataset),
            ("baseline_methodology", self.baseline_methodology),
            ("experimental_methodology", self.experimental_methodology),
            ("falsification_criteria", self.falsification_criteria),
        ):
            if not value.strip():
                raise ValueError(f"{field_name} must not be blank.")
        for field_name, values in (
            ("independent_variables", self.independent_variables),
            ("dependent_variables", self.dependent_variables),
            ("evaluation_metrics", self.evaluation_metrics),
        ):
            if any(not value.strip() for value in values):
                raise ValueError(f"{field_name} entries must not be blank.")
        return self

    def to_shared_hypothesis(self) -> Hypothesis:
        """Convert without losing Member 2 experimental details."""
        variable_names = list(dict.fromkeys(
            self.independent_variables + self.dependent_variables + self.control_variables
        ))
        rationale = (
            f"{self.rationale}\n\nResearch gap ({self.research_gap_id}): "
            f"{self.research_gap_id}\nEvidence IDs: "
            f"{', '.join(dict.fromkeys(e.paper_id for e in self.supporting_evidence))}."
        )
        test_plan = json.dumps(
            {
                "proposed_dataset": self.proposed_dataset,
                "baseline_methodology": self.baseline_methodology,
                "experimental_methodology": self.experimental_methodology,
                "evaluation_metrics": self.evaluation_metrics,
                "independent_variables": self.independent_variables,
                "dependent_variables": self.dependent_variables,
                "control_variables": self.control_variables,
                "confounding_factors": self.confounding_factors,
                "falsification_criteria": self.falsification_criteria,
                "supporting_evidence": [
                    evidence.model_dump() for evidence in self.supporting_evidence
                ],
                "confidence": self.confidence,
                "evidence_strength_explanation": self.evidence_strength_explanation,
                "novelty_status": self.novelty_status,
            },
            ensure_ascii=False,
        )
        return Hypothesis(
            id=self.candidate_id,
            statement=self.statement,
            rationale=rationale,
            variables=variable_names,
            expected_outcome=self.expected_outcome,
            test_plan=test_plan,
        )


class HypothesisEvaluation(AgentSchema):
    candidate_id: str
    score: float = Field(ge=0, le=1)
    rationale: str


class AgentFinalResponse(AgentSchema):
    """Detailed coordinator result; shared Hypothesis objects are exposed separately."""

    status: Literal["success", "insufficient_input", "insufficient_evidence", "error"]
    topic: str
    session_id: str | None = None
    literature_review: LiteratureReview | None = None
    candidates: list[CandidateHypothesis] = Field(default_factory=list)
    evaluations: list[HypothesisEvaluation] = Field(default_factory=list)
    selected_candidate_ids: list[str] = Field(default_factory=list)
    error: str = ""

    def selected_hypotheses(self) -> list[Hypothesis]:
        by_id = {candidate.candidate_id: candidate for candidate in self.candidates}
        return [
            by_id[candidate_id].to_shared_hypothesis()
            for candidate_id in self.selected_candidate_ids
            if candidate_id in by_id
        ]
