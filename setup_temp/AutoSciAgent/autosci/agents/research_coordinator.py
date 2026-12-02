"""LangGraph workflow coordinating literature review and hypothesis generation."""

from __future__ import annotations

from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from autosci.agents.agent_memory import AgentMemory
from autosci.agents.hypothesis_generator import HypothesisGenerator
from autosci.agents.llm import AgentError
from autosci.agents.literature_reviewer import LiteratureReviewer
from autosci.agents.schemas import (
    AgentFinalResponse,
    CandidateHypothesis,
    LiteratureReview,
    ResearchPaperInput,
)
from autosci.logger import get_logger
from autosci.models import Hypothesis

logger = get_logger(__name__)


class _WorkflowState(TypedDict, total=False):
    topic: str
    papers: list[ResearchPaperInput | dict[str, Any]]
    session_id: str
    background_context: str | None
    status: str
    error: str
    review: LiteratureReview
    candidates: list[CandidateHypothesis]
    evaluations: list[Any]
    selected_candidate_ids: list[str]
    hypotheses: list[Hypothesis]
    response: AgentFinalResponse


class ResearchCoordinator:
    """Run a bounded, single-pass workflow and return shared Hypothesis objects."""

    def __init__(
        self,
        reviewer: LiteratureReviewer | None = None,
        generator: HypothesisGenerator | None = None,
        memory: AgentMemory | None = None,
        max_selected: int = 3,
    ) -> None:
        self.reviewer = reviewer or LiteratureReviewer()
        self.generator = generator or HypothesisGenerator()
        self.memory = memory or AgentMemory()
        self.max_selected = max(1, max_selected)
        self.last_response: AgentFinalResponse | None = None
        graph = StateGraph(_WorkflowState)
        graph.add_node("validate_input", self._validate_input)
        graph.add_node("review_literature", self._review_literature)
        graph.add_node("generate_hypotheses", self._generate_hypotheses)
        graph.add_node("finalize", self._finalize)
        graph.add_edge(START, "validate_input")
        graph.add_conditional_edges(
            "validate_input",
            self._after_validation,
            {"review": "review_literature", "finalize": "finalize"},
        )
        graph.add_conditional_edges(
            "review_literature",
            self._after_review,
            {"generate": "generate_hypotheses", "finalize": "finalize"},
        )
        graph.add_edge("generate_hypotheses", "finalize")
        graph.add_edge("finalize", END)
        self._graph = graph.compile()

    def run_research(
        self,
        topic: str,
        papers: list[ResearchPaperInput | dict[str, Any]] | None = None,
        session_id: str | None = None,
    ) -> list[Hypothesis]:
        """Return selected hypotheses in the exact Member 3 shared contract."""
        response = self.run_detailed(topic, papers, session_id)
        if response.status == "error":
            raise AgentError(response.error or "Research workflow failed.")
        return response.selected_hypotheses()

    def run_detailed(
        self,
        topic: str,
        papers: list[ResearchPaperInput | dict[str, Any]] | None = None,
        session_id: str | None = None,
    ) -> AgentFinalResponse:
        session = session_id or str(uuid4())
        previous_session = self.memory.get(session)
        background_context = None
        if previous_session is not None:
            context_parts = []
            if previous_session.topic.strip():
                context_parts.append(f"Previous topic: {previous_session.topic}")
            if previous_session.literature_summary.strip():
                context_parts.append(
                    f"Previous literature summary: {previous_session.literature_summary}"
                )
            background_context = "\n".join(context_parts) or None
        state = self._graph.invoke(
            {
                "topic": topic,
                "papers": papers or [],
                "session_id": session,
                "background_context": background_context,
                "status": "pending",
                "error": "",
                "candidates": [],
                "evaluations": [],
                "selected_candidate_ids": [],
                "hypotheses": [],
            }
        )
        response: AgentFinalResponse = state["response"]
        self.last_response = response
        if response.status in {"success", "insufficient_evidence"}:
            self.memory.update(session, response)
        return response

    def _validate_input(self, state: _WorkflowState) -> dict[str, Any]:
        topic = state.get("topic")
        if not isinstance(topic, str) or not topic.strip():
            return {"status": "insufficient_input", "error": "A research topic is required."}
        papers = state.get("papers")
        if not isinstance(papers, list) or not papers:
            return {"status": "insufficient_input", "error": "At least one paper is required."}
        return {"status": "ready", "error": ""}

    @staticmethod
    def _after_validation(state: _WorkflowState) -> str:
        return "review" if state.get("status") == "ready" else "finalize"

    def _review_literature(self, state: _WorkflowState) -> dict[str, Any]:
        try:
            review = self.reviewer.review(
                state["topic"],
                state["papers"],
                background_context=state.get("background_context"),
            )
        except Exception as exc:
            logger.warning("Literature review failed (%s).", type(exc).__name__)
            return {"status": "error", "error": str(exc)}
        supported_gaps = [gap for gap in review.gaps if gap.supporting_evidence]
        status = (
            "ready"
            if review.sufficient_evidence and supported_gaps
            else "insufficient_evidence"
        )
        if status == "insufficient_evidence" and not review.insufficiency_reason:
            review.insufficiency_reason = (
                "The supplied review did not establish an evidence-supported research gap."
            )
        return {"review": review, "status": status, "error": review.insufficiency_reason}

    @staticmethod
    def _after_review(state: _WorkflowState) -> str:
        return "generate" if state.get("status") == "ready" else "finalize"

    def _generate_hypotheses(self, state: _WorkflowState) -> dict[str, Any]:
        try:
            candidates = self.generator.generate_candidates(state["review"])
            evaluations = self.generator.evaluate_candidates(candidates)
            candidate_ids = {candidate.candidate_id for candidate in candidates}
            ordered_ids = [
                evaluation.candidate_id for evaluation in evaluations
                if evaluation.candidate_id in candidate_ids
            ][: self.max_selected]
            by_id = {candidate.candidate_id: candidate for candidate in candidates}
            hypotheses = [by_id[candidate_id].to_shared_hypothesis() for candidate_id in ordered_ids]
            return {
                "status": "success" if hypotheses else "insufficient_evidence",
                "candidates": candidates,
                "evaluations": evaluations,
                "selected_candidate_ids": ordered_ids,
                "hypotheses": hypotheses,
            }
        except Exception as exc:
            logger.warning("Hypothesis generation failed (%s).", type(exc).__name__)
            return {"status": "error", "error": str(exc), "hypotheses": []}

    @staticmethod
    def _finalize(state: _WorkflowState) -> dict[str, Any]:
        status = state.get("status", "error")
        review = state.get("review")
        response = AgentFinalResponse(
            status=status if status in {"success", "insufficient_input", "insufficient_evidence", "error"} else "error",
            topic=state.get("topic") if isinstance(state.get("topic"), str) else "",
            session_id=state.get("session_id"),
            literature_review=review,
            candidates=state.get("candidates", []),
            evaluations=state.get("evaluations", []),
            selected_candidate_ids=state.get("selected_candidate_ids", []),
            error=state.get("error", ""),
        )
        return {"response": response}
