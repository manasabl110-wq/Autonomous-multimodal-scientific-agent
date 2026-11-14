"""Evidence-preserving review of papers supplied by Member 1 or a test fixture."""

from __future__ import annotations

import json
from typing import Any

from autosci.agents.llm import AgentError, create_gemini, invoke_json
from autosci.agents.prompts import PAPER_REVIEW_PROMPT, PAPER_REVIEW_SYSTEM
from autosci.agents.schemas import LiteratureReview, ResearchPaperInput
from autosci.config import Settings
from autosci.logger import get_logger

logger = get_logger(__name__)


class LiteratureReviewer:
    """Review supplied content only; paper retrieval remains Member 1's concern."""

    def __init__(self, llm: Any = None, settings: Settings | None = None) -> None:
        self._llm = llm
        self._settings = settings

    def review(self, topic: str, papers: list[ResearchPaperInput | dict[str, Any]]) -> LiteratureReview:
        """Analyze a paper batch in one model call and validate citation IDs."""
        normalized = [ResearchPaperInput.model_validate(paper) for paper in papers]
        if not topic.strip():
            raise ValueError("Research topic cannot be empty.")
        if not normalized:
            return LiteratureReview(
                topic=topic,
                sufficient_evidence=False,
                insufficiency_reason="No papers were supplied.",
            )
        paper_ids = {paper.paper_id for paper in normalized}
        if len(paper_ids) != len(normalized):
            raise ValueError("Each supplied paper must have a unique paper_id.")
        if not any(paper.content_for_review().strip() for paper in normalized):
            return LiteratureReview(
                topic=topic,
                paper_analyses=[
                    {"paper_id": paper.paper_id, "missing_information": ["paper text"]}
                    for paper in normalized
                ],
                sufficient_evidence=False,
                insufficiency_reason="Supplied papers contain no abstract or text chunks.",
            )
        for paper in normalized:
            if not paper.content_for_review().strip():
                logger.info("Paper %s has no abstract or text chunks.", paper.paper_id)
        if self._llm is None:
            self._llm = create_gemini(self._settings)
        records = [paper.model_dump(mode="json") for paper in normalized]
        source_ids = {
            paper.paper_id: {
                chunk.source_id
                for chunk in paper.text_chunks
                if not isinstance(chunk, str) and chunk.source_id
            }
            for paper in normalized
        }
        prompt = PAPER_REVIEW_PROMPT.format(
            topic=topic.strip(),
            papers=json.dumps(records, ensure_ascii=False),
        )
        result = invoke_json(self._llm, PAPER_REVIEW_SYSTEM, prompt, LiteratureReview)
        if result.topic.strip().casefold() != topic.strip().casefold():
            raise AgentError("Literature review topic does not match the requested topic.")
        analyzed_ids = [analysis.paper_id for analysis in result.paper_analyses]
        if len(analyzed_ids) != len(set(analyzed_ids)) or set(analyzed_ids) != paper_ids:
            raise AgentError("Literature review must analyze each supplied paper exactly once.")
        for evidence in _all_evidence(result):
            if evidence.paper_id not in paper_ids:
                raise AgentError(f"Literature review cited unknown paper ID: {evidence.paper_id}.")
            known_sources = source_ids[evidence.paper_id]
            if evidence.source_id and known_sources and evidence.source_id not in known_sources:
                raise AgentError(
                    f"Literature review cited unknown source ID: {evidence.source_id}."
                )
        for gap in result.gaps:
            for evidence in gap.supporting_evidence:
                if evidence.paper_id not in paper_ids:
                    raise AgentError(f"Research gap cited unknown paper ID: {evidence.paper_id}.")
                known_sources = source_ids[evidence.paper_id]
                if evidence.source_id and known_sources and evidence.source_id not in known_sources:
                    raise AgentError(
                        f"Research gap cited unknown source ID: {evidence.source_id}."
                    )
        return result


def _all_evidence(review: LiteratureReview):
    for analysis in review.paper_analyses:
        yield from analysis.findings
        yield from analysis.reported_limitations
        yield from analysis.inferred_limitations
