"""
Evaluate paper-level ranking strategies using Accuracy, MRR,
and Hit Rate@K.
"""

from literature.paper_ranker import group_papers, rank_papers
from literature.research_interface import get_research_evidence


def calculate_reciprocal_rank(ranked_papers, relevant_papers):
    """Calculate reciprocal rank of the first relevant paper."""

    for rank, paper in enumerate(ranked_papers, start=1):
        if paper["paper_id"] in relevant_papers:
            return 1 / rank

    return 0.0


def calculate_hit_rate_at_k(ranked_papers, relevant_papers, k):
    """Return 1 if a relevant paper appears in the top K results."""

    if k < 1:
        raise ValueError("K must be greater than zero")

    for paper in ranked_papers[:k]:
        if paper["paper_id"] in relevant_papers:
            return 1.0

    return 0.0


def evaluate_ranking_strategies(evaluation_dataset, top_k=15):

    strategies = ["minimum", "average", "top3_average"]

    results = {
        strategy: {
            "correct": 0,
            "total": 0,
            "reciprocal_rank_sum": 0.0,
            "hit_rate_at_3_sum": 0.0,
            "hit_rate_at_5_sum": 0.0,
            "details": []
        }
        for strategy in strategies
    }

    for item in evaluation_dataset:

        query = item["query"]
        relevant_papers = item["relevant_papers"]

        response = get_research_evidence(query, top_k=top_k)

        groups = group_papers(response["research_evidence"])

        for strategy in strategies:

            ranked = rank_papers(groups, strategy)

            predicted_paper = (
                ranked[0]["paper_id"] if ranked else None
            )

            is_correct = predicted_paper in relevant_papers

            reciprocal_rank = calculate_reciprocal_rank(
                ranked, relevant_papers
            )

            hit_rate_at_3 = calculate_hit_rate_at_k(
                ranked, relevant_papers, 3
            )

            hit_rate_at_5 = calculate_hit_rate_at_k(
                ranked, relevant_papers, 5
            )

            metrics = results[strategy]

            metrics["total"] += 1
            metrics["reciprocal_rank_sum"] += reciprocal_rank
            metrics["hit_rate_at_3_sum"] += hit_rate_at_3
            metrics["hit_rate_at_5_sum"] += hit_rate_at_5

            if is_correct:
                metrics["correct"] += 1

            metrics["details"].append({
                "query": query,
                "predicted_paper": predicted_paper,
                "relevant_papers": relevant_papers,
                "correct": is_correct,
                "reciprocal_rank": reciprocal_rank,
                "hit_rate_at_3": hit_rate_at_3,
                "hit_rate_at_5": hit_rate_at_5
            })

    for strategy in strategies:

        metrics = results[strategy]
        total = metrics["total"]

        metrics["accuracy"] = (
            metrics["correct"] / total if total else 0
        )

        metrics["mrr"] = (
            metrics["reciprocal_rank_sum"] / total if total else 0
        )

        metrics["hit_rate_at_3"] = (
            metrics["hit_rate_at_3_sum"] / total
            if total else 0
        )

        metrics["hit_rate_at_5"] = (
            metrics["hit_rate_at_5_sum"] / total
            if total else 0
        )

    return results