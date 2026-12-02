"""Paper-level ranking based on retrieved chunk distances."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Iterable


VALID_STRATEGIES = ("minimum", "average", "top3_average")


def _valid_distance(distance: Any) -> float:
    if (
        isinstance(distance, bool)
        or not isinstance(distance, Real)
        or not math.isfinite(float(distance))
        or float(distance) < 0
    ):
        raise ValueError("Ranking distance must be a finite, non-negative number.")
    return float(distance)


def group_papers(retrieved_chunks: Iterable[dict[str, Any]]) -> dict[str, list[float]]:
    """Group chunk distances by canonical paper ID without changing chunk records."""
    if retrieved_chunks is None:
        raise TypeError("Retrieved chunks must be an iterable.")

    groups: dict[str, list[float]] = {}
    for index, chunk in enumerate(retrieved_chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Retrieved chunk at index {index} must be a dictionary.")
        paper_id = chunk.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError(f"Retrieved chunk at index {index} has no canonical paper_id.")
        paper_id = paper_id.strip()
        if paper_id.casefold() == "unknown":
            raise ValueError(f"Retrieved chunk at index {index} has no canonical paper_id.")
        if "distance_score" not in chunk:
            raise ValueError(
                f"Retrieved chunk at index {index} has no distance_score."
            )
        groups.setdefault(paper_id, []).append(
            _valid_distance(chunk["distance_score"])
        )
    return groups


def rank_papers(
    paper_groups: dict[str, list[Real]],
    strategy: str = "average",
) -> list[dict[str, Any]]:
    """Rank papers by chunk distance; lower is higher and paper ID breaks ties."""
    if not isinstance(paper_groups, dict):
        raise TypeError("Paper groups must be a dictionary.")
    if strategy not in VALID_STRATEGIES:
        raise ValueError("Unknown ranking strategy.")

    ranked_papers: list[dict[str, Any]] = []
    for paper_id, distances in paper_groups.items():
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError("Paper groups contain an invalid canonical paper_id.")
        paper_id = paper_id.strip()
        if paper_id.casefold() == "unknown":
            raise ValueError("Paper groups contain an invalid canonical paper_id.")
        if not isinstance(distances, (list, tuple)) or not distances:
            raise ValueError(f"Paper {paper_id} has no chunk distances.")

        valid_distances = [_valid_distance(distance) for distance in distances]
        sorted_distances = sorted(valid_distances)
        if strategy == "minimum":
            score = sorted_distances[0]
        elif strategy == "top3_average":
            selected = sorted_distances[:3]
            score = sum(selected) / len(selected)
        else:
            score = sum(valid_distances) / len(valid_distances)

        ranked_paper: dict[str, Any] = {
            "paper_id": paper_id,
            "ranking_score": score,
            "matched_chunks": len(valid_distances),
            "strategy": strategy,
        }
        if strategy == "average":
            ranked_paper["average_distance"] = score
        ranked_papers.append(ranked_paper)

    ranked_papers.sort(key=lambda item: (item["ranking_score"], item["paper_id"]))
    for rank, paper in enumerate(ranked_papers, start=1):
        paper["rank"] = rank
    return ranked_papers


def rank_retrieved_chunks(
    retrieved_chunks: Iterable[dict[str, Any]],
    strategy: str = "average",
) -> list[dict[str, Any]]:
    """Rank papers while retaining original chunk records as provenance."""
    if retrieved_chunks is None:
        raise TypeError("Retrieved chunks must be an iterable.")
    records = list(retrieved_chunks)
    ranked = rank_papers(group_papers(records), strategy=strategy)
    for paper in ranked:
        paper_id = paper["paper_id"]
        paper["chunks"] = [
            dict(chunk)
            for chunk in records
            if isinstance(chunk, dict)
            and str(chunk.get("paper_id")).strip() == paper_id
        ]
    return ranked


def rank_papers_by_average_distance(
    retrieved_chunks: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Backward-compatible average-distance ranking."""
    return rank_papers(
        group_papers(retrieved_chunks),
        strategy="average",
    )
