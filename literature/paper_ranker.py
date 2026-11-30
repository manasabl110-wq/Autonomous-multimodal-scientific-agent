"""
Paper-level ranking using average chunk distance.
"""


def rank_papers_by_average_distance(retrieved_chunks):
    """
    Group retrieved chunks by paper ID and rank papers
    using their average cosine distance.
    """

    if not retrieved_chunks:
        return []

    paper_groups = {}

    for chunk in retrieved_chunks:

        paper_id = chunk.get("paper_id", "Unknown")
        distance = chunk.get("distance_score")

        if paper_id == "Unknown" or distance is None:
            continue

        paper_groups.setdefault(paper_id, []).append(distance)

    ranked_papers = []

    for paper_id, distances in paper_groups.items():

        average_distance = sum(distances) / len(distances)

        ranked_papers.append({
            "paper_id": paper_id,
            "average_distance": average_distance,
            "matched_chunks": len(distances)
        })

    ranked_papers.sort(
        key=lambda item: item["average_distance"]
    )

    for rank, paper in enumerate(ranked_papers, start=1):
        paper["rank"] = rank

    return ranked_papers