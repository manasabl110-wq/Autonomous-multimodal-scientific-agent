def precision_at_k(retrieved_results, relevant_results, k):
    """
    Calculate Precision@K for retrieved research results.
    """

    if k <= 0:
        raise ValueError("K must be greater than zero")

    if not retrieved_results:
        return 0.0

    top_k = retrieved_results[:k]

    relevant_count = sum(
        1 for result in top_k if result in relevant_results
    )

    return relevant_count / len(top_k)