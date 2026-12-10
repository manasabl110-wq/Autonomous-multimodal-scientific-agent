"""Adapters between retrieval evidence and Member 2's Pydantic paper contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from autosci.agents.schemas import ResearchPaperInput, TextChunk
from autosci.literature.research_validation import validate_evidence


def _year(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).year
    except ValueError:
        try:
            return int(str(value)[:4])
        except (TypeError, ValueError):
            return None


def retrieval_to_research_papers(
    retrieval: dict[str, Any] | list[dict[str, Any]],
    paper_metadata: list[dict[str, Any]] | None = None,
) -> list[ResearchPaperInput]:
    """Group retrieved chunks by canonical paper ID into Member 2 input objects.

    Retrieval distances are preserved in metadata as ranking context only. They
    are not converted into evidence claims or treated as support strength.
    """
    if isinstance(retrieval, dict):
        records = retrieval.get("research_evidence", [])
    elif isinstance(retrieval, list):
        records = retrieval
    else:
        raise TypeError("retrieval must be a result dictionary or evidence list.")
    if not records:
        return []

    metadata_by_id: dict[str, dict[str, Any]] = {}
    for item in paper_metadata or []:
        paper_id = item.get("paper_id") or item.get("id")
        if paper_id:
            metadata_by_id[str(paper_id)] = item

    grouped: dict[str, dict[str, Any]] = {}
    normalized_records: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        record_metadata = record.get("metadata") or {}
        embedded_metadata = record.get("paper_metadata") or {}
        if not isinstance(record_metadata, dict):
            record_metadata = {}
        if not isinstance(embedded_metadata, dict):
            embedded_metadata = {}
        paper_id = (
            record.get("paper_id")
            or record_metadata.get("paper_id")
            or embedded_metadata.get("paper_id")
        )
        if not paper_id or str(paper_id).strip().lower() == "unknown":
            raise ValueError(f"Retrieved chunk at index {index} has no canonical paper_id.")
        paper_id = str(paper_id)
        supplied = metadata_by_id.get(paper_id, {})
        metadata = {**embedded_metadata, **record_metadata, **supplied}
        group = grouped.setdefault(paper_id, {
            "paper_id": paper_id,
            "title": record.get("title") or metadata.get("title") or "",
            "authors": record.get("authors") or metadata.get("authors") or [],
            "published": record.get("published") or metadata.get("published"),
            "year": record.get("year") or metadata.get("year"),
            "venue": record.get("venue") or metadata.get("venue"),
            "publication_status": (
                record.get("publication_status")
                or metadata.get("publication_status")
                or "unknown"
            ),
            "url": record.get("url") or metadata.get("url") or metadata.get("entry_id"),
            "pdf_url": record.get("pdf_url") or metadata.get("pdf_url"),
            "abstract": (
                record.get("abstract")
                or metadata.get("abstract")
                or metadata.get("summary")
                or ""
            ),
            "text_chunks": [],
            "retrieval_scores": [],
            "retrieved_chunks": [],
            "source_files": [],
            "metadata": metadata,
        })
        text = record.get("research_content")
        if text is None:
            text = record.get("text", record.get("document"))
        source_id = record.get("chunk_id") or record.get("source_id") or record.get("id")
        chunk_number = record.get("chunk_number")
        if chunk_number is None:
            chunk_number = metadata.get("chunk_number")
        source_file = record.get("source_file") or metadata.get("source_file")
        score = record.get("distance_score", record.get("distance"))
        normalized: dict[str, Any] = {}
        for field, value in (
            ("chunk_id", source_id),
            ("paper_id", paper_id),
            ("source_file", source_file),
            ("chunk_number", chunk_number),
            ("distance_score", score),
            ("research_content", text),
        ):
            if value is not None:
                normalized[field] = value
        normalized_records.append(normalized)
        if text is None or not str(text).strip():
            continue
        group["text_chunks"].append(
            TextChunk(source_id=str(source_id) if source_id else None, text=str(text))
        )
        group["retrieved_chunks"].append({
            "paper_id": paper_id,
            "chunk_id": str(source_id) if source_id else None,
            "source_id": str(source_id) if source_id else None,
            "chunk_number": chunk_number,
            "source_file": str(source_file) if source_file else None,
            "distance_score": score,
            "interpretation": "retrieval distance; not evidence support",
        })
        if score is not None:
            group["retrieval_scores"].append({
                "source_id": str(source_id) if source_id else None,
                "distance_score": score,
                "interpretation": "retrieval distance; not evidence support",
            })
        if source_file:
            group["source_files"].append(str(source_file))

    validation = validate_evidence(normalized_records)
    if not validation["valid"]:
        details = "; ".join(
            f"record {error['record_number']}: {error['error']}"
            for error in validation["errors"]
        )
        raise ValueError(f"Invalid retrieved evidence: {details}")

    output = []
    for paper_id, item in grouped.items():
        metadata = dict(item.pop("metadata"))
        published = item["published"]
        pdf_url = item["pdf_url"]
        metadata["published"] = published
        metadata["pdf_url"] = pdf_url
        metadata["retrieval_scores"] = item.pop("retrieval_scores")
        metadata["retrieved_chunks"] = item.pop("retrieved_chunks")
        metadata["source_files"] = list(dict.fromkeys(item.pop("source_files")))
        item["year"] = item["year"] or _year(published)
        item.pop("published", None)
        item.pop("pdf_url", None)
        item["metadata"] = metadata
        output.append(ResearchPaperInput.model_validate(item))
    return output
