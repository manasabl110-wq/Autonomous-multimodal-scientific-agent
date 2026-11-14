"""Small in-process session memory; paper bodies are intentionally not retained."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from autosci.agents.schemas import AgentFinalResponse


@dataclass
class ResearchSession:
    session_id: str
    topic: str
    paper_ids: list[str] = field(default_factory=list)
    literature_summary: str = ""
    gap_ids: list[str] = field(default_factory=list)
    candidate_ids: list[str] = field(default_factory=list)
    selected_candidate_ids: list[str] = field(default_factory=list)
    execution_context: list[dict[str, Any]] = field(default_factory=list)


class AgentMemory:
    """Session-keyed lightweight state, isolated by caller-provided session ID."""

    def __init__(self, max_sessions: int = 100) -> None:
        self.max_sessions = max(1, max_sessions)
        self._sessions: dict[str, ResearchSession] = {}

    def update(self, session_id: str, response: AgentFinalResponse) -> ResearchSession:
        review = response.literature_review
        session = ResearchSession(
            session_id=session_id,
            topic=response.topic,
            paper_ids=(
                [analysis.paper_id for analysis in review.paper_analyses] if review else []
            ),
            literature_summary=review.comparative_summary if review else "",
            gap_ids=[gap.gap_id for gap in review.gaps] if review else [],
            candidate_ids=[candidate.candidate_id for candidate in response.candidates],
            selected_candidate_ids=list(response.selected_candidate_ids),
        )
        if session_id not in self._sessions and len(self._sessions) >= self.max_sessions:
            oldest = next(iter(self._sessions))
            del self._sessions[oldest]
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> ResearchSession | None:
        return self._sessions.get(session_id)

    def add_execution_context(self, session_id: str, context: dict[str, Any]) -> None:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown research session: {session_id}")
        session.execution_context.append(dict(context))
