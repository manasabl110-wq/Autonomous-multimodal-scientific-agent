"""Member-facing retrieval interface; no model/database setup occurs on import."""

from __future__ import annotations

import json
from typing import Any

from autosci.literature.research_validation import validate_evidence
from autosci.literature.semantic_search import search_research_papers


def get_research_evidence(
    query: str,
    top_k: int = 5,
    model: Any = None,
    collection: Any = None,
) -> dict[str, Any]:
    """Return source chunks, paper metadata, and the original Chroma distance."""
    results = search_research_papers(
        query, top_k=top_k, model=model, collection=collection
    )
    ids = results.get("ids") or [[]]
    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]
    distances = results.get("distances") or [[]]
    evidence = []
    for index, document in enumerate(documents[0] or []):
        metadata = (metadatas[0][index] or {}) if metadatas and metadatas[0] else {}
        distance = distances[0][index] if distances and distances[0] else None
        chunk_id = ids[0][index] if ids and ids[0] and index < len(ids[0]) else None
        try:
            authors = json.loads(metadata.get("authors_json", "[]"))
        except (TypeError, json.JSONDecodeError):
            authors = []
        evidence.append({
            "result_number": index + 1,
            "chunk_id": chunk_id,
            "source_id": chunk_id,
            "paper_id": metadata.get("paper_id"),
            "title": metadata.get("title", ""),
            "authors": authors,
            "abstract": metadata.get("abstract", ""),
            "published": metadata.get("published") or None,
            "url": metadata.get("url") or None,
            "pdf_url": metadata.get("pdf_url") or None,
            "publication_status": metadata.get("publication_status", "unknown"),
            "venue": metadata.get("venue") or None,
            "source_file": metadata.get("source_file", ""),
            "chunk_number": metadata.get("chunk_number"),
            "distance_score": distance,
            "research_content": document,
        })
    result = {
        "research_query": query,
        "total_results": len(evidence),
        "research_evidence": evidence,
    }
    validation = validate_evidence(evidence)
    if not validation["valid"]:
        details = "; ".join(
            f"record {error['record_number']}: {error['error']}"
            for error in validation["errors"]
        )
        raise ValueError(f"Invalid retrieved evidence: {details}")
    return result


if __name__ == "__main__":
    question = input("Enter research question: ")
    print(get_research_evidence(question))
