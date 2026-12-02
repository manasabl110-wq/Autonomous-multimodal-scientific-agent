"""Offline end-to-end coverage for Literature-to-hypothesis integration."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace
from typing import Any

import pytest

from autosci.agents.hypothesis_generator import HypothesisGenerator
from autosci.agents.llm import AgentError
from autosci.agents.literature_reviewer import LiteratureReviewer
from autosci.agents.research_coordinator import ResearchCoordinator
from autosci.agents.schemas import ResearchPaperInput
from autosci.code_execution.experiment_runner import ExperimentRunner
from autosci.literature.adapters import retrieval_to_research_papers
from autosci.models import Hypothesis

TOPIC = "catalyst pore size and product selectivity"

PAPER_CHUNKS = [
    {
        "paper_id": "arxiv:alpha-001",
        "chunk_id": "alpha-c1",
        "chunk_number": 1,
        "source_file": "alpha.txt",
        "source_file": "alpha.txt",
        "title": "Pore size effects in catalytic conversion",
        "abstract": "A study of pore size and catalytic selectivity.",
        "distance_score": 0.14,
        "research_content": "The mesoporous catalyst showed higher selectivity at 350 K.",
    },
    {
        "paper_id": "arxiv:alpha-001",
        "chunk_id": "alpha-c2",
        "chunk_number": 2,
        "source_file": "alpha.txt",
        "source_file": "alpha.txt",
        "title": "Pore size effects in catalytic conversion",
        "abstract": "A study of pore size and catalytic selectivity.",
        "distance_score": 0.19,
        "research_content": "The study did not compare selectivity across multiple temperatures.",
    },
    {
        "paper_id": "arxiv:beta-002",
        "chunk_id": "beta-c1",
        "chunk_number": 1,
        "source_file": "beta.txt",
        "source_file": "beta.txt",
        "title": "Temperature dependence in porous catalysts",
        "abstract": "A study of temperature and catalyst performance.",
        "distance_score": 0.11,
        "research_content": "Selectivity changed with temperature for the tested catalyst.",
    },
    {
        "paper_id": "arxiv:beta-002",
        "chunk_id": "beta-c2",
        "chunk_number": 2,
        "source_file": "beta.txt",
        "source_file": "beta.txt",
        "title": "Temperature dependence in porous catalysts",
        "abstract": "A study of temperature and catalyst performance.",
        "distance_score": 0.21,
        "research_content": "The report provides no comparison between pore-size classes.",
    },
]


class MockStructuredLLM:
    """Return queued structured payloads without invoking a provider."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.calls = 0

    def invoke(self, messages: Any) -> Any:
        response = self.responses[self.calls]
        self.calls += 1
        return SimpleNamespace(content=json.dumps(response))


def _review_response(sufficient: bool = True) -> dict[str, Any]:
    return {
        "topic": TOPIC,
        "paper_analyses": [
            {
                "paper_id": "arxiv:alpha-001",
                "findings": [
                    {
                        "claim": "Mesoporous catalyst selectivity was higher at 350 K.",
                        "paper_id": "arxiv:alpha-001",
                        "source_id": "alpha-c1",
                        "supporting_passage": PAPER_CHUNKS[0]["research_content"],
                        "evidence_type": "reported_finding",
                    }
                ],
                "inferred_limitations": [
                    {
                        "claim": "Temperature coverage was limited.",
                        "paper_id": "arxiv:alpha-001",
                        "source_id": "alpha-c2",
                        "supporting_passage": PAPER_CHUNKS[1]["research_content"],
                        "evidence_type": "inference",
                    }
                ],
            },
            {
                "paper_id": "arxiv:beta-002",
                "findings": [
                    {
                        "claim": "Selectivity varied with temperature.",
                        "paper_id": "arxiv:beta-002",
                        "source_id": "beta-c1",
                        "supporting_passage": PAPER_CHUNKS[2]["research_content"],
                        "evidence_type": "reported_finding",
                    }
                ],
                "reported_limitations": [
                    {
                        "claim": "Pore-size classes were not compared.",
                        "paper_id": "arxiv:beta-002",
                        "source_id": "beta-c2",
                        "supporting_passage": PAPER_CHUNKS[3]["research_content"],
                        "evidence_type": "author_limitation",
                    }
                ],
            },
        ],
        "comparative_summary": "The papers examine different aspects of catalyst selectivity.",
        "gaps": [
            {
                "gap_id": "gap-pore-temperature",
                "description": "Pore-size effects across temperatures remain untested.",
                "supporting_evidence": [
                    {
                        "claim": "The first study did not compare temperatures.",
                        "paper_id": "arxiv:alpha-001",
                        "source_id": "alpha-c2",
                        "supporting_passage": PAPER_CHUNKS[1]["research_content"],
                        "evidence_type": "inference",
                    },
                    {
                        "claim": "The second study did not compare pore-size classes.",
                        "paper_id": "arxiv:beta-002",
                        "source_id": "beta-c2",
                        "supporting_passage": PAPER_CHUNKS[3]["research_content"],
                        "evidence_type": "author_limitation",
                    },
                ],
                "evidence_strength": "moderate",
                "uncertainty": "The supplied papers cover only a small portion of the literature.",
            }
        ],
        "sufficient_evidence": sufficient,
        "insufficiency_reason": "" if sufficient else "The supplied evidence is insufficient.",
    }


def _candidate_response(paper_id: str = "arxiv:alpha-001") -> dict[str, Any]:
    evidence = [
        {
            "claim": "The first study did not compare temperatures.",
            "paper_id": paper_id,
            "source_id": "alpha-c2",
            "supporting_passage": PAPER_CHUNKS[1]["research_content"],
            "evidence_type": "inference",
        },
        {
            "claim": "The second study did not compare pore-size classes.",
            "paper_id": "arxiv:beta-002",
            "source_id": "beta-c2",
            "supporting_passage": PAPER_CHUNKS[3]["research_content"],
            "evidence_type": "author_limitation",
        },
    ]
    return {
        "candidates": [
            {
                "candidate_id": "hyp-pore-temperature",
                "statement": (
                    "At 350 K, mesoporous catalysts produce greater target-product "
                    "selectivity than microporous catalysts."
                ),
                "research_gap_id": "gap-pore-temperature",
                "rationale": "The supplied papers leave pore size and temperature untested together.",
                "supporting_evidence": evidence,
                "independent_variables": ["pore-size class", "reaction temperature"],
                "dependent_variables": ["target-product selectivity"],
                "control_variables": ["catalyst composition", "feed composition"],
                "expected_outcome": "Mesoporous catalysts have greater selectivity at 350 K.",
                "proposed_dataset": "Measurements from a controlled catalyst experiment.",
                "baseline_methodology": "Compare catalyst classes at 350 K.",
                "experimental_methodology": (
                    "Measure both pore-size classes at 300 K, 350 K, and 400 K."
                ),
                "evaluation_metrics": ["target-product selectivity"],
                "confounding_factors": ["catalyst deactivation"],
                "falsification_criteria": (
                    "The selectivity difference is zero or reverses across replicates."
                ),
                "confidence": 0.6,
                "evidence_strength_explanation": (
                    "The relationship is a testable inference from two supplied papers."
                ),
                "novelty_status": "provisional",
            }
        ]
    }


def _adapted_papers() -> list[ResearchPaperInput]:
    return retrieval_to_research_papers(
        {"research_evidence": PAPER_CHUNKS}
    )


def test_literature_to_hypothesis_generation_preserves_sources_and_member3_contract():
    papers = _adapted_papers()

    assert len(papers) == 2
    assert all(isinstance(paper, ResearchPaperInput) for paper in papers)
    assert {paper.paper_id for paper in papers} == {
        "arxiv:alpha-001",
        "arxiv:beta-002",
    }
    adapted_chunks = {
        chunk.source_id: chunk.text
        for paper in papers
        for chunk in paper.text_chunks
    }
    assert len(adapted_chunks) == 4
    assert adapted_chunks["alpha-c1"] == PAPER_CHUNKS[0]["research_content"]
    assert adapted_chunks["beta-c2"] == PAPER_CHUNKS[3]["research_content"]
    for paper in papers:
        assert all(
            item["interpretation"] == "retrieval distance; not evidence support"
            for item in paper.metadata["retrieved_chunks"]
        )

    review_llm = MockStructuredLLM([_review_response()])
    generator_llm = MockStructuredLLM([_candidate_response()])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=review_llm),
        generator=HypothesisGenerator(llm=generator_llm),
    )
    hypotheses = coordinator.run_research(TOPIC, papers, session_id="literature-e2e")

    assert len(hypotheses) == 1
    hypothesis = hypotheses[0]
    assert isinstance(hypothesis, Hypothesis)
    test_plan = json.loads(hypothesis.test_plan)
    cited = test_plan["supporting_evidence"]
    assert {
        (item["paper_id"], item["source_id"])
        for item in cited
    } == {
        ("arxiv:alpha-001", "alpha-c2"),
        ("arxiv:beta-002", "beta-c2"),
    }
    for item in cited:
        assert item["supporting_passage"] == adapted_chunks[item["source_id"]]
        assert "distance_score" not in item
    assert review_llm.calls == generator_llm.calls == 1

    parameters = inspect.signature(ExperimentRunner.run_hypothesis).parameters
    assert list(parameters) == ["self", "hypothesis", "dataset_hint"]
    assert parameters["dataset_hint"].default == ""


def test_literature_to_coordinator_insufficient_evidence_returns_no_hypotheses():
    candidate_llm = MockStructuredLLM([_candidate_response()])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([_review_response(False)])),
        generator=HypothesisGenerator(llm=candidate_llm),
    )

    result = coordinator.run_detailed(TOPIC, _adapted_papers(), session_id="insufficient")

    assert result.status == "insufficient_evidence"
    assert result.selected_hypotheses() == []
    assert candidate_llm.calls == 0


def test_literature_to_coordinator_rejects_missing_input_and_fabricated_citations():
    with pytest.raises(ValueError, match="canonical paper_id"):
        retrieval_to_research_papers(
            [{"chunk_id": "orphan-chunk", "research_content": "A passage."}]
        )

    empty_coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([])),
        generator=HypothesisGenerator(llm=MockStructuredLLM([])),
    )
    assert empty_coordinator.run_detailed("", []).selected_hypotheses() == []

    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([_review_response()])),
        generator=HypothesisGenerator(
            llm=MockStructuredLLM([_candidate_response("fabricated-paper-id")])
        ),
    )
    result = coordinator.run_detailed(TOPIC, _adapted_papers())
    assert result.status == "error"
    assert result.selected_hypotheses() == []
    assert "unknown paper ID" in result.error


def test_empty_papers_with_valid_topic_skip_reviewer_and_generator():
    class MustNotRunReviewer:
        def review(self, topic, papers):
            raise AssertionError("Reviewer should not run without papers.")

    class MustNotRunGenerator:
        def generate_candidates(self, review):
            raise AssertionError("Generator should not run without papers.")

        @staticmethod
        def evaluate_candidates(candidates):
            raise AssertionError("Generator should not run without papers.")

    coordinator = ResearchCoordinator(
        reviewer=MustNotRunReviewer(),
        generator=MustNotRunGenerator(),
    )
    assert coordinator.run_research(TOPIC, [], session_id="no-papers") == []


def test_reviewer_rejects_gap_passage_not_in_its_cited_chunk():
    review = _review_response()
    review["gaps"][0]["supporting_evidence"][0]["supporting_passage"] = (
        "This statement is not in the supplied chunk."
    )
    generator_llm = MockStructuredLLM([_candidate_response()])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([review])),
        generator=HypothesisGenerator(llm=generator_llm),
    )

    result = coordinator.run_detailed(TOPIC, _adapted_papers())

    assert result.status == "error"
    assert result.selected_hypotheses() == []
    assert "does not match source alpha-c2" in result.error
    assert generator_llm.calls == 0


@pytest.mark.parametrize(
    "passage",
    [
        ".,;:!? " * 10,
        "catalystselectivitytemperaturecomparison",
        "Pore size affects yield in trials",
    ],
    ids=["punctuation-only", "one-word", "very-short"],
)
def test_reviewer_rejects_trivial_gap_passages(passage: str):
    review = _review_response()
    review["gaps"][0]["supporting_evidence"][0]["supporting_passage"] = passage
    generator_llm = MockStructuredLLM([_candidate_response()])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([review])),
        generator=HypothesisGenerator(llm=generator_llm),
    )

    result = coordinator.run_detailed(TOPIC, _adapted_papers())

    assert result.status == "error"
    assert result.selected_hypotheses() == []
    assert generator_llm.calls == 0


@pytest.mark.parametrize(
    ("source_id", "passage"),
    [
        ("", PAPER_CHUNKS[1]["research_content"]),
        ("alpha-c2", "This passage is not in the verified source."),
    ],
)
def test_generator_rejects_missing_or_unverifiable_support(
    source_id: str,
    passage: str,
):
    candidate = _candidate_response()
    candidate["candidates"][0]["supporting_evidence"][0]["source_id"] = source_id
    candidate["candidates"][0]["supporting_evidence"][0]["supporting_passage"] = passage
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([_review_response()])),
        generator=HypothesisGenerator(llm=MockStructuredLLM([candidate])),
    )

    result = coordinator.run_detailed(TOPIC, _adapted_papers())

    assert result.status == "error"
    assert result.selected_hypotheses() == []
    assert (
        "non-empty source ID" in result.error
        or "does not match verified source alpha-c2" in result.error
    )


@pytest.mark.parametrize(
    "passage",
    [
        ".,;:!? " * 10,
        "catalystselectivitytemperaturecomparison",
        "Pore size affects yield in trials",
    ],
    ids=["punctuation-only", "one-word", "very-short"],
)
def test_generator_rejects_trivial_candidate_passages(passage: str):
    candidate = _candidate_response()
    candidate["candidates"][0]["supporting_evidence"][0]["supporting_passage"] = (
        passage
    )
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([_review_response()])),
        generator=HypothesisGenerator(llm=MockStructuredLLM([candidate])),
    )

    result = coordinator.run_detailed(TOPIC, _adapted_papers())

    assert result.status == "error"
    assert result.selected_hypotheses() == []
    assert "supporting passage" in result.error


def test_source_passages_match_after_whitespace_normalization():
    review = _review_response()
    candidate = _candidate_response()
    review["gaps"][0]["supporting_evidence"][0]["supporting_passage"] = (
        "The study did not compare selectivity\n across multiple temperatures."
    )
    candidate["candidates"][0]["supporting_evidence"][0]["supporting_passage"] = (
        "The study did not compare selectivity  across\nmultiple temperatures."
    )
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=MockStructuredLLM([review])),
        generator=HypothesisGenerator(llm=MockStructuredLLM([candidate])),
    )

    hypotheses = coordinator.run_research(TOPIC, _adapted_papers())

    assert len(hypotheses) == 1
