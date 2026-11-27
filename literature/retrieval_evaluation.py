"""
Evaluate research retrieval performance using Precision@K and MRR.
"""

from literature.research_interface import get_research_evidence


def precision_at_k(retrieved_results, relevant_results, k):
    """Calculate Precision@K."""

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("K must be a positive integer")

    if not retrieved_results:
        return 0.0

    top_k = retrieved_results[:k]

    relevant_count = sum(
        1 for result in top_k if result in relevant_results
    )

    return relevant_count / len(top_k)


def reciprocal_rank(retrieved_results, relevant_results):
    """Calculate the reciprocal rank of the first relevant result."""

    for rank, result in enumerate(retrieved_results, start=1):
        if result in relevant_results:
            return 1 / rank

    return 0.0


def evaluate_retrieval(evaluation_dataset, k=5):
    """Evaluate research retrieval using Precision@K and MRR."""

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("K must be a positive integer")

    if not evaluation_dataset:
        raise ValueError("Evaluation dataset cannot be empty")

    evaluation_results = []

    for item in evaluation_dataset:

        query = item["query"]
        relevant_papers = item["relevant_papers"]

        response = get_research_evidence(query, top_k=115)

        retrieved_papers = list(dict.fromkeys(
            evidence["paper_id"]
            for evidence in response["research_evidence"]
            if evidence["paper_id"] != "Unknown"
        ))

        retrieved_papers = retrieved_papers[:k]

        precision = precision_at_k(
            retrieved_papers,
            relevant_papers,
            k
        )

        rr = reciprocal_rank(
            retrieved_papers,
            relevant_papers
        )

        evaluation_results.append({
            "query": query,
            "retrieved_papers": retrieved_papers,
            "relevant_papers": relevant_papers,
            "precision_at_k": precision,
            "reciprocal_rank": rr
        })

    average_precision = sum(
        result["precision_at_k"]
        for result in evaluation_results
    ) / len(evaluation_results)

    mean_reciprocal_rank = sum(
        result["reciprocal_rank"]
        for result in evaluation_results
    ) / len(evaluation_results)

    return {
        "total_queries": len(evaluation_results),
        "k": k,
        "average_precision_at_k": average_precision,
        "mean_reciprocal_rank": mean_reciprocal_rank,
        "results": evaluation_results
    }