"""Offline tests for Member 2 contracts and the LangGraph workflow."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from autosci.agents.agent_memory import AgentMemory
from autosci.agents.hypothesis_generator import HypothesisGenerator
from autosci.agents.llm import AgentError
from autosci.agents.literature_reviewer import LiteratureReviewer
from autosci.agents.research_coordinator import ResearchCoordinator
from autosci.agents.schemas import CandidateHypothesis, HypothesisEvaluation, LiteratureReview
from autosci.code_execution.experiment_runner import ExperimentRunner
from autosci.models import Hypothesis


SOURCE_PASSAGE = (
    "Recall improved in the extended-sleep group across the measured learning tasks."
)


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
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
                "supporting_passage": SOURCE_PASSAGE,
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
                "supporting_passage": SOURCE_PASSAGE,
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
        "rationale": (
            "The gap is the lack of controlled comparisons across sleep durations; "
            "this hypothesis tests 8 versus 6 hours to address that gap, using the "
            "reported improvement in recall as supporting evidence."
        ),
        "supporting_evidence": [{
            "claim": "Sleep was associated with improved recall.",
            "paper_id": "P1",
            "source_id": "chunk-1",
            "supporting_passage": SOURCE_PASSAGE,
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
        [{
            "id": "P1",
            "abstract": "Recall improved.",
            "chunks": [{"source_id": "chunk-1", "text": SOURCE_PASSAGE}],
        }],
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


def test_candidate_ranking_rewards_stronger_evidence_coverage():
    single_paper = CandidateHypothesis.model_validate(_candidate())
    multi_paper_data = deepcopy(_candidate())
    multi_paper_data["candidate_id"] = "H2"
    multi_paper_data["supporting_evidence"].append({
        **multi_paper_data["supporting_evidence"][0],
        "paper_id": "P2",
        "source_id": "chunk-2",
    })
    multi_paper = CandidateHypothesis.model_validate(multi_paper_data)

    evaluations = HypothesisGenerator.evaluate_candidates(
        [single_paper, multi_paper]
    )

    assert [evaluation.candidate_id for evaluation in evaluations] == ["H2", "H1"]
    assert evaluations[0].score - evaluations[1].score == pytest.approx(0.225)


def test_candidate_ranking_rewards_more_complete_designs():
    complete_data = _candidate()
    complete_data["candidate_id"] = "H1"
    complete = CandidateHypothesis.model_validate(complete_data)

    incomplete = CandidateHypothesis.model_validate(_candidate())
    incomplete.candidate_id = "H2"
    incomplete.proposed_dataset = ""
    incomplete.baseline_methodology = ""
    incomplete.evaluation_metrics = []

    evaluations = HypothesisGenerator.evaluate_candidates([incomplete, complete])

    assert [evaluation.candidate_id for evaluation in evaluations] == ["H1", "H2"]
    assert evaluations[0].score - evaluations[1].score == pytest.approx(0.15)


def test_candidate_ranking_includes_confidence_weight():
    lower_confidence_data = _candidate()
    lower_confidence_data["candidate_id"] = "H1"
    lower_confidence_data["confidence"] = 0.2
    higher_confidence_data = deepcopy(lower_confidence_data)
    higher_confidence_data["candidate_id"] = "H2"
    higher_confidence_data["confidence"] = 0.8
    candidates = [
        CandidateHypothesis.model_validate(lower_confidence_data),
        CandidateHypothesis.model_validate(higher_confidence_data),
    ]

    evaluations = HypothesisGenerator.evaluate_candidates(candidates)

    assert [evaluation.candidate_id for evaluation in evaluations] == ["H2", "H1"]
    assert evaluations[0].score - evaluations[1].score == pytest.approx(0.12)


def test_candidate_ranking_breaks_equal_scores_by_candidate_id():
    first_data = _candidate()
    first_data["candidate_id"] = "H2"
    second_data = deepcopy(first_data)
    second_data["candidate_id"] = "H1"
    candidates = [
        CandidateHypothesis.model_validate(first_data),
        CandidateHypothesis.model_validate(second_data),
    ]

    evaluations = HypothesisGenerator.evaluate_candidates(candidates)

    assert [evaluation.candidate_id for evaluation in evaluations] == ["H1", "H2"]
    assert evaluations[0].score == evaluations[1].score


def test_candidate_ranking_does_not_mutate_candidates():
    first_data = _candidate()
    first_data["candidate_id"] = "H2"
    second_data = deepcopy(first_data)
    second_data["candidate_id"] = "H1"
    candidates = [
        CandidateHypothesis.model_validate(first_data),
        CandidateHypothesis.model_validate(second_data),
    ]
    original_order = list(candidates)
    original_values = [candidate.model_dump() for candidate in candidates]

    HypothesisGenerator.evaluate_candidates(candidates)

    assert candidates == original_order
    assert [candidate.model_dump() for candidate in candidates] == original_values


def test_generator_prompt_requires_gap_linked_rationale():
    llm = FakeLLM([{"candidates": [_candidate()]}])
    HypothesisGenerator(llm=llm).generate_candidates(
        LiteratureReview.model_validate(_review_response())
    )
    prompt = " ".join(llm.messages[0][-1][-1].split())

    assert (
        "Each rationale must explicitly explain how its hypothesis addresses"
        in prompt
    )
    assert "connecting the gap, proposed hypothesis, and supporting evidence" in prompt
    assert "using the reported improvement in recall as supporting evidence" in (
        _candidate()["rationale"]
    )


def test_generator_rejects_exact_duplicate_statements_with_different_ids():
    first = _candidate()
    second = deepcopy(first)
    second["candidate_id"] = "H2"
    llm = FakeLLM([{"candidates": [first, second]}])

    with pytest.raises(AgentError, match="Duplicate or near-duplicate hypothesis statements"):
        HypothesisGenerator(llm=llm).generate_candidates(
            LiteratureReview.model_validate(_review_response())
        )


def test_generator_rejects_case_and_whitespace_only_statement_duplicates():
    first = _candidate()
    second = deepcopy(first)
    second["candidate_id"] = "H2"
    second["statement"] = "  " + first["statement"].upper().replace(" ", "   ")
    llm = FakeLLM([{"candidates": [first, second]}])

    with pytest.raises(AgentError, match="Duplicate or near-duplicate hypothesis statements"):
        HypothesisGenerator(llm=llm).generate_candidates(
            LiteratureReview.model_validate(_review_response())
        )


def test_generator_rejects_conservatively_detected_near_duplicate_statements():
    first = _candidate()
    second = deepcopy(first)
    second["candidate_id"] = "H2"
    second["statement"] = (
        "Among adult learners, 8 hours of sleep yields a higher next-day recall "
        "than 6 hours."
    )
    llm = FakeLLM([{"candidates": [first, second]}])

    with pytest.raises(AgentError, match="Duplicate or near-duplicate hypothesis statements"):
        HypothesisGenerator(llm=llm).generate_candidates(
            LiteratureReview.model_validate(_review_response())
        )


def test_generator_allows_distinct_hypotheses_sharing_scientific_terminology():
    first = _candidate()
    second = deepcopy(first)
    second["candidate_id"] = "H2"
    second["statement"] = (
        "Among adult learners, 8 hours of sleep reduces next-day anxiety "
        "compared with 6 hours."
    )
    llm = FakeLLM([{"candidates": [first, second]}])

    candidates = HypothesisGenerator(llm=llm).generate_candidates(
        LiteratureReview.model_validate(_review_response())
    )

    assert [candidate.candidate_id for candidate in candidates] == ["H1", "H2"]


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


@pytest.mark.parametrize(
    "field",
    [
        "independent_variables",
        "dependent_variables",
        "baseline_methodology",
        "experimental_methodology",
        "expected_outcome",
        "proposed_dataset",
        "evaluation_metrics",
        "falsification_criteria",
    ],
)
@pytest.mark.parametrize("blank", ["", " \t\n"], ids=["empty", "whitespace"])
def test_candidate_rejects_blank_required_content(field: str, blank: str):
    payload = _candidate()
    if field in {
        "independent_variables",
        "dependent_variables",
        "evaluation_metrics",
    }:
        payload[field] = [blank]
    else:
        payload[field] = blank

    with pytest.raises(ValueError):
        CandidateHypothesis.model_validate(payload)


def test_candidate_accepts_existing_valid_required_content():
    candidate = CandidateHypothesis.model_validate(_candidate())

    assert candidate.independent_variables == ["sleep duration"]
    assert candidate.dependent_variables == ["next-day recall score"]
    assert candidate.expected_outcome == "The 8-hour group has a higher mean recall score."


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
        [{
            "paper_id": "P1",
            "abstract": "Recall improved.",
            "text_chunks": [{"source_id": "chunk-1", "text": SOURCE_PASSAGE}],
        }],
        session_id="session-a",
    )
    assert len(hypotheses) == 1
    assert isinstance(hypotheses[0], Hypothesis)
    assert coordinator.last_response.status == "success"
    assert memory.get("session-a").paper_ids == ["P1"]
    assert coordinator.run_detailed("", [], "empty").status == "insufficient_input"


def test_coordinator_reuses_memory_only_within_the_same_session():
    review_llm = FakeLLM([_review_response()])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=review_llm),
        generator=HypothesisGenerator(llm=FakeLLM([{"candidates": [_candidate()]}])),
    )
    papers = [{
        "paper_id": "P1",
        "abstract": "Recall improved.",
        "text_chunks": [{"source_id": "chunk-1", "text": SOURCE_PASSAGE}],
    }]

    coordinator.run_detailed("sleep and learning", papers, session_id="session-a")
    first_prompt = review_llm.messages[0][-1][-1]
    assert "Background context (continuity only): None" in first_prompt

    coordinator.run_detailed("sleep and learning", papers, session_id="session-a")
    second_prompt = review_llm.messages[1][-1][-1]
    assert "Previous topic: sleep and learning" in second_prompt
    assert "One supplied study reports an association." in second_prompt

    coordinator.run_detailed("sleep and learning", papers, session_id="session-b")
    third_prompt = review_llm.messages[2][-1][-1]
    assert "Background context (continuity only): None" in third_prompt
    assert "One supplied study reports an association." not in third_prompt


def test_failed_followup_preserves_previous_session_memory():
    memory = AgentMemory()
    review_llm = FakeLLM([_review_response(), "not json", "still not json"])
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=review_llm),
        generator=HypothesisGenerator(llm=FakeLLM([{"candidates": [_candidate()]}])),
        memory=memory,
    )
    papers = [{
        "paper_id": "P1",
        "abstract": "Recall improved.",
        "text_chunks": [{"source_id": "chunk-1", "text": SOURCE_PASSAGE}],
    }]

    successful_response = coordinator.run_detailed(
        "sleep and learning", papers, session_id="session-a"
    )
    assert successful_response.status == "success"
    previous_record = memory.get("session-a")
    previous_snapshot = deepcopy(previous_record)

    failed_response = coordinator.run_detailed(
        "sleep and learning", papers, session_id="session-a"
    )

    assert failed_response.status == "error"
    assert memory.get("session-a") is previous_record
    assert memory.get("session-a") == previous_snapshot


def test_reviewer_rejects_memory_only_citations_and_passages():
    papers = [{
        "paper_id": "P1",
        "abstract": "Recall improved.",
        "text_chunks": [{"source_id": "current-source", "text": SOURCE_PASSAGE}],
    }]
    memory_context = (
        "Earlier context mentioned remembered-only-source and an unrelated passage."
    )

    unknown_source = _review_response()
    unknown_source["paper_analyses"][0]["findings"][0]["source_id"] = (
        "remembered-only-source"
    )
    with pytest.raises(AgentError, match="unknown source ID"):
        LiteratureReviewer(llm=FakeLLM([unknown_source])).review(
            "sleep and learning", papers, background_context=memory_context
        )

    unsupported_passage = _review_response()
    unsupported_passage["paper_analyses"][0]["findings"][0][
        "source_id"
    ] = "current-source"
    unsupported_passage["gaps"][0]["supporting_evidence"][0][
        "source_id"
    ] = "current-source"
    unsupported_passage["gaps"][0]["supporting_evidence"][0][
        "supporting_passage"
    ] = "An unrelated memory-only passage that does not occur in the current source."
    with pytest.raises(AgentError):
        LiteratureReviewer(llm=FakeLLM([unsupported_passage])).review(
            "sleep and learning", papers, background_context=memory_context
        )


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
        "sleep and learning",
        [{
            "paper_id": "P1",
            "abstract": "text",
            "text_chunks": [{"source_id": "chunk-1", "text": SOURCE_PASSAGE}],
        }],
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
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            raise RuntimeError("provider failed")

    class NeverCalledGenerator:
        def __init__(self):
            self.calls = 0

        def generate_candidates(self, review):
            self.calls += 1
            raise RuntimeError("generator should not be called")

    reviewer_llm = BrokenLLM()
    generator = NeverCalledGenerator()
    coordinator = ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=reviewer_llm),
        generator=generator,
    )
    result = coordinator.run_detailed(
        "sleep and learning", [{"paper_id": "P1", "abstract": "text"}]
    )
    assert result.status == "error"
    assert "RuntimeError" in result.error
    assert reviewer_llm.calls == 1
    assert generator.calls == 0
    with pytest.raises(AgentError, match="Gemini request failed"):
        coordinator.run_research(
            "sleep and learning", [{"paper_id": "P1", "abstract": "text"}]
        )
    assert reviewer_llm.calls == 2
    assert generator.calls == 0


def test_generator_failure_preserves_memory_and_calls_each_agent_once():
    class CountingReviewer:
        def __init__(self):
            self.calls = 0

        def review(self, topic, papers, background_context=None):
            self.calls += 1
            return LiteratureReview.model_validate(_review_response())

    class FailOnSecondGeneration:
        def __init__(self):
            self.generation_calls = 0
            self.evaluation_calls = 0

        def generate_candidates(self, review):
            self.generation_calls += 1
            if self.generation_calls == 2:
                raise RuntimeError("generator failed")
            return [CandidateHypothesis.model_validate(_candidate())]

        def evaluate_candidates(self, candidates):
            self.evaluation_calls += 1
            return [
                HypothesisEvaluation(
                    candidate_id=candidate.candidate_id,
                    score=0.9,
                    rationale="Supported by the supplied review.",
                )
                for candidate in candidates
            ]

    memory = AgentMemory()
    reviewer = CountingReviewer()
    generator = FailOnSecondGeneration()
    coordinator = ResearchCoordinator(
        reviewer=reviewer,
        generator=generator,
        memory=memory,
    )
    papers = [{
        "paper_id": "P1",
        "abstract": "Recall improved.",
        "text_chunks": [{"source_id": "chunk-1", "text": SOURCE_PASSAGE}],
    }]

    successful_response = coordinator.run_detailed(
        "sleep and learning", papers, session_id="session-a"
    )
    assert successful_response.status == "success"
    assert reviewer.calls == 1
    assert generator.generation_calls == 1
    previous_record = memory.get("session-a")
    previous_snapshot = deepcopy(previous_record)

    failed_response = coordinator.run_detailed(
        "sleep and learning", papers, session_id="session-a"
    )

    assert failed_response.status == "error"
    assert reviewer.calls == 2
    assert generator.generation_calls == 2
    assert memory.get("session-a") is previous_record
    assert memory.get("session-a") == previous_snapshot
