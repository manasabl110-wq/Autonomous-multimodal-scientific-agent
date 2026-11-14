"""Offline tests for Member 2 contracts and the LangGraph workflow."""

from __future__ import annotations

import json

import pytest

from autosci.agents.agent_memory import AgentMemory
from autosci.agents.hypothesis_generator import HypothesisGenerator
from autosci.agents.llm import AgentError
from autosci.agents.literature_reviewer import LiteratureReviewer
from autosci.agents.research_coordinator import ResearchCoordinator
from autosci.agents.schemas import CandidateHypothesis, LiteratureReview
from autosci.code_execution.experiment_runner import ExperimentRunner
from autosci.models import Hypothesis


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        content = json.dumps(response) if not isinstance(response, str) else response
        return type("Response", (), {"content": content})()


def _review_response():
    return {
        "topic": "sleep and learning",
        "paper_analyses": [{
            "paper_id": "P1",
            "findings": [{
                "claim": "Sleep was associated with improved recall.",
                "paper_id": "P1",
                "source_id": "chunk-1",
                "supporting_passage": "Recall improved in the extended-sleep group.",
                "evidence_type": "reported_finding",
            }],
            "reported_limitations": [],
            "inferred_limitations": [],
        }],
        "comparative_summary": "One supplied study reports an association.",
        "gaps": [{
            "gap_id": "G1",
            "description": "Few controlled comparisons across sleep durations.",
            "supporting_evidence": [{
                "claim": "Only one duration comparison was reported.",
                "paper_id": "P1",
                "source_id": "chunk-1",
                "evidence_type": "inference",
            }],
            "evidence_strength": "low",
            "uncertainty": "The supplied corpus is small.",
        }],
        "sufficient_evidence": True,
    }


def _candidate():
    return {
        "candidate_id": "H1",
        "statement": "Among adult learners, 8 hours of sleep yields higher next-day recall than 6 hours.",
        "research_gap_id": "G1",
        "rationale": "The supplied paper suggests a possible association.",
        "supporting_evidence": [{
            "claim": "Sleep was associated with improved recall.",
            "paper_id": "P1",
            "source_id": "chunk-1",
            "supporting_passage": "Recall improved in the extended-sleep group.",
            "evidence_type": "reported_finding",
        }],
        "independent_variables": ["sleep duration"],
        "dependent_variables": ["next-day recall score"],
        "control_variables": ["study material"],
        "expected_outcome": "The 8-hour group has a higher mean recall score.",
        "proposed_dataset": "A preregistered controlled study of adult learners.",
        "baseline_methodology": "Compare 6-hour sleep to usual sleep.",
        "experimental_methodology": "Randomly assign eligible participants to 6- and 8-hour sleep schedules.",
        "evaluation_metrics": ["mean recall score", "confidence interval"],
        "confounding_factors": ["caffeine intake"],
        "falsification_criteria": "No positive between-group difference in recall.",
        "confidence": 0.55,
        "evidence_strength_explanation": "Only one supplied study supports the relationship.",
    }


def test_reviewer_preserves_sources_and_retries_invalid_json_once():
    llm = FakeLLM(["not json", _review_response()])
    result = LiteratureReviewer(llm=llm).review(
        "sleep and learning",
        [{"id": "P1", "abstract": "Recall improved.", "chunks": [{"source_id": "chunk-1", "text": "Recall improved."}]}],
    )
    assert llm.calls == 2
    assert result.paper_analyses[0].findings[0].source_id == "chunk-1"


def test_reviewer_rejects_unknown_citation():
    payload = _review_response()
    payload["paper_analyses"][0]["findings"][0]["paper_id"] = "NOT-SUPPLIED"
    with pytest.raises(AgentError, match="unknown paper ID"):
        LiteratureReviewer(llm=FakeLLM([payload])).review(
            "sleep and learning", [{"paper_id": "P1", "abstract": "text"}]
        )


def test_insufficient_evidence_does_not_generate_candidates():
    review = LiteratureReview(topic="topic", sufficient_evidence=False)
    assert HypothesisGenerator(llm=FakeLLM([])).generate_candidates(review) == []


def test_candidate_conversion_preserves_experiment_details_and_contract():
    candidate = CandidateHypothesis.model_validate(_candidate())
    shared = candidate.to_shared_hypothesis()
    assert isinstance(shared, Hypothesis)
    assert set(shared.__dataclass_fields__) == {
        "id", "statement", "rationale", "variables", "expected_outcome", "test_plan"
    }
    plan = json.loads(shared.test_plan)
    assert plan["falsification_criteria"] == candidate.falsification_criteria
    assert plan["supporting_evidence"][0]["source_id"] == "chunk-1"


def test_converted_hypothesis_is_accepted_by_member3_runner():
    class Generator:
        def generate(self, hypothesis, dataset_hint=""):
            assert isinstance(hypothesis, Hypothesis)
            return type("Generated", (), {"code": (
                'import json\nprint("__AUTOSCI_RESULT__" + json.dumps({"p_value": 0.01}))'
            ), "attempt": 1})()

    class Sandbox:
        def run(self, code):
            from autosci.models import ExecutionResult, ExecutionStatus
            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                results={"p_value": 0.01},
            )

    hypothesis = CandidateHypothesis.model_validate(_candidate()).to_shared_hypothesis()
    result = ExperimentRunner(
        generator=Generator(),
        sandbox=Sandbox(),
        save_artifacts=False,
    ).run_hypothesis(hypothesis)
    assert result.status.value == "success"


def test_candidate_requires_evidence_and_testability():
    payload = _candidate()
    payload["supporting_evidence"] = []
    with pytest.raises(ValueError):
        CandidateHypothesis.model_validate(payload)


def test_coordinator_runs_langgraph_and_ranks_without_live_api():
    review_llm = FakeLLM([_review_response()])
    candidate_llm = FakeLLM([{"candidates": [_candidate()]}])
    memory = AgentMemory()
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=review_llm),
        generator=HypothesisGenerator(llm=candidate_llm),
        memory=memory,
    )
    hypotheses = coordinator.run_research(
        "sleep and learning",
        [{"paper_id": "P1", "abstract": "Recall improved.", "text_chunks": ["Recall improved."]}],
        session_id="session-a",
    )
    assert len(hypotheses) == 1
    assert isinstance(hypotheses[0], Hypothesis)
    assert coordinator.last_response.status == "success"
    assert memory.get("session-a").paper_ids == ["P1"]
    assert coordinator.run_detailed("", [], "empty").status == "insufficient_input"


def test_coordinator_returns_insufficient_evidence_without_generation():
    payload = _review_response()
    payload["sufficient_evidence"] = False
    payload["insufficiency_reason"] = "No consistent evidence."
    candidate_llm = FakeLLM([{"candidates": [_candidate()]}])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=FakeLLM([payload])),
        generator=HypothesisGenerator(llm=candidate_llm),
    )
    result = coordinator.run_detailed(
        "sleep and learning", [{"paper_id": "P1", "abstract": "text"}]
    )
    assert result.status == "insufficient_evidence"
    assert candidate_llm.calls == 0


def test_generator_rejects_unknown_paper_ids():
    review = LiteratureReview.model_validate(_review_response())
    candidate = _candidate()
    candidate["supporting_evidence"][0]["paper_id"] = "UNKNOWN"
    with pytest.raises(AgentError, match="unknown paper ID"):
        HypothesisGenerator(llm=FakeLLM([{"candidates": [candidate]}])).generate_candidates(review)


def test_coordinator_exposes_provider_errors_without_secrets():
    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("provider failed")

    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=BrokenLLM()),
        generator=HypothesisGenerator(llm=FakeLLM([])),
    )
    result = coordinator.run_detailed(
        "sleep and learning", [{"paper_id": "P1", "abstract": "text"}]
    )
    assert result.status == "error"
    assert "RuntimeError" in result.error
    with pytest.raises(AgentError, match="Gemini request failed"):
        coordinator.run_research(
            "sleep and learning", [{"paper_id": "P1", "abstract": "text"}]
        )
