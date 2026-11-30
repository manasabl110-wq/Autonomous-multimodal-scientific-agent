"""
Evaluate different paper-level ranking strategies.
"""

from literature.paper_ranker import group_papers, rank_papers
from literature.research_interface import get_research_evidence


def evaluate_ranking_strategies(evaluation_dataset, top_k=15):

    strategies = ["minimum", "average", "top3_average"]

    results = {
        strategy: {
            "correct": 0,
            "total": 0,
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

            results[strategy]["total"] += 1

            if is_correct:
                results[strategy]["correct"] += 1

            results[strategy]["details"].append({
                "query": query,
                "predicted_paper": predicted_paper,
                "relevant_papers": relevant_papers,
                "correct": is_correct
            })

    for strategy in strategies:

        total = results[strategy]["total"]
        correct = results[strategy]["correct"]

        results[strategy]["accuracy"] = (
            correct / total if total else 0
        )

    return results