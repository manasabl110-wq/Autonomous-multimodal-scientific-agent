"""Precision@K and reciprocal-rank retrieval evaluation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from autosci.literature.research_interface import get_research_evidence


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("K must be a positive integer.")


def precision_at_k(
    retrieved_results: Sequence[Any],
    relevant_results: Iterable[Any],
    k: int,
) -> float:
    """Return relevant retrieved items in the first K divided by actual top-K size.

    Precision@K is the fraction of retrieved positions 1 through K that are
    relevant. If fewer than K results exist, the divisor is the number of
    available retrieved results.
    """
    _validate_k(k)
    if not retrieved_results:
        return 0.0

    top_k = list(retrieved_results)[:k]
    if not top_k:
        return 0.0
    relevant = set(relevant_results)
    relevant_count = sum(1 for result in top_k if result in relevant)
    return relevant_count / len(top_k)


def reciprocal_rank(
    retrieved_results: Sequence[Any],
    relevant_results: Iterable[Any],
) -> float:
    """Return 1/rank of the first relevant item, or zero when none is found."""
    relevant = set(relevant_results)
    for rank, result in enumerate(retrieved_results, start=1):
        if result in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    evaluation_dataset: Sequence[dict[str, Any]],
    k: int = 5,
    retrieval_depth: int = 100,
    retriever: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate queries with configurable retrieval depth.

    Precision@K is calculated over the top K paper IDs. Reciprocal rank uses
    the complete retrieved ranking, even when the relevant paper occurs below
    K. A query without a relevant result contributes zero to MRR.
    """
    _validate_k(k)
    _validate_k(retrieval_depth)
    if not evaluation_dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    retrieve = retriever or get_research_evidence
    evaluation_results: list[dict[str, Any]] = []

    for item in evaluation_dataset:
        query = item["query"]
        relevant_papers = set(item["relevant_papers"])
        response = retrieve(query, top_k=retrieval_depth)
        evidence = response.get("research_evidence", [])

        retrieved_papers: list[Any] = []
        seen: set[Any] = set()
        for record in evidence:
            paper_id = record.get("paper_id")
            if (
                isinstance(paper_id, str)
                and paper_id.strip()
                and paper_id.strip().casefold() != "unknown"
                and paper_id not in seen
            ):
                seen.add(paper_id)
                retrieved_papers.append(paper_id)

        precision = precision_at_k(retrieved_papers, relevant_papers, k)
        rr = reciprocal_rank(retrieved_papers, relevant_papers)
        evaluation_results.append({
            "query": query,
            "retrieved_papers": retrieved_papers,
            "relevant_papers": list(relevant_papers),
            "precision_at_k": precision,
            "reciprocal_rank": rr,
        })

    average_precision = sum(
        result["precision_at_k"] for result in evaluation_results
    ) / len(evaluation_results)
    mean_reciprocal_rank = sum(
        result["reciprocal_rank"] for result in evaluation_results
    ) / len(evaluation_results)

    return {
        "total_queries": len(evaluation_results),
        "k": k,
        "retrieval_depth": retrieval_depth,
        "average_precision_at_k": average_precision,
        "mean_reciprocal_rank": mean_reciprocal_rank,
        "results": evaluation_results,
    }
