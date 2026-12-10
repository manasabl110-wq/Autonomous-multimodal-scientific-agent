"""Fetch paper metadata from arXiv without initializing a client at import."""

from __future__ import annotations

from typing import Any


def _paper_id(result: Any) -> str:
    short_id = getattr(result, "get_short_id", None)
    if callable(short_id):
        return str(short_id())
    entry_id = str(getattr(result, "entry_id", ""))
    return entry_id.rstrip("/").rsplit("/", 1)[-1]


def fetch_research_papers(
    topic: str,
    max_results: int = 5,
    client: Any = None,
) -> list[dict[str, Any]]:
    """Return canonical arXiv metadata; results are not labelled peer reviewed."""
    if not topic or not topic.strip():
        raise ValueError("Research topic cannot be empty.")
    if max_results < 1:
        raise ValueError("max_results must be positive.")
    import arxiv

    client = client or arxiv.Client()
    search = arxiv.Search(
        query=topic.strip(),
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers: list[dict[str, Any]] = []
    for result in client.results(search):
        entry_id = str(getattr(result, "entry_id", "") or "")
        published = getattr(result, "published", None)
        journal_ref = getattr(result, "journal_ref", None)
        abstract = str(getattr(result, "summary", "") or "").strip()
        papers.append({
            "paper_id": _paper_id(result),
            "title": str(getattr(result, "title", "") or "").strip(),
            "authors": [str(author.name) for author in getattr(result, "authors", [])],
            "abstract": abstract,
            "summary": abstract,
            "published": published.isoformat() if published else None,
            "year": published.year if published else None,
            "url": entry_id,
            "entry_id": entry_id,
            "pdf_url": str(getattr(result, "pdf_url", "") or ""),
            "publication_status": "preprint",
            "venue": str(journal_ref) if journal_ref else None,
        })
    return papers


if __name__ == "__main__":
    topic = input("Enter research topic: ")
    for index, paper in enumerate(fetch_research_papers(topic), 1):
        print(f"\nPaper: {index}")
        print("arXiv ID:", paper["paper_id"])
        print("Title:", paper["title"])
        print("Authors:", paper["authors"])
        print("Published:", paper["published"])
        print("Abstract:", paper["abstract"][:300])
        print("PDF:", paper["pdf_url"])
