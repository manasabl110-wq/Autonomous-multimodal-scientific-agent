"""
Paper-level ranking using different chunk-distance strategies.
"""


def group_papers(retrieved_chunks):
    """Group retrieved chunks by paper ID."""

    paper_groups = {}

    for chunk in retrieved_chunks:
        paper_id = chunk.get("paper_id", "Unknown")
        distance = chunk.get("distance_score")

        if paper_id == "Unknown" or distance is None:
            continue

        paper_groups.setdefault(paper_id, []).append(distance)

    return paper_groups


def rank_papers(paper_groups, strategy="average"):
    """Rank papers using the selected distance strategy."""

    valid_strategies = ("minimum", "average", "top3_average")

    if strategy not in valid_strategies:
        raise ValueError("Unknown ranking strategy")

    ranked_papers = []

    for paper_id, distances in paper_groups.items():
        if not distances:
            continue

        sorted_distances = sorted(distances)

        if strategy == "minimum":
            score = sorted_distances[0]

        elif strategy == "top3_average":
            selected = sorted_distances[:3]
            score = sum(selected) / len(selected)

        else:
            score = sum(distances) / len(distances)

        ranked_paper = {
            "paper_id": paper_id,
            "ranking_score": score,
            "matched_chunks": len(distances),
            "strategy": strategy
        }

        if strategy == "average":
            ranked_paper["average_distance"] = score

        ranked_papers.append(ranked_paper)

    ranked_papers.sort(key=lambda item: item["ranking_score"])

    for rank, paper in enumerate(ranked_papers, start=1):
        paper["rank"] = rank

    return ranked_papers


def rank_papers_by_average_distance(retrieved_chunks):
    """Backward-compatible average-distance ranking."""

    return rank_papers(
        group_papers(retrieved_chunks),
        strategy="average"
    )