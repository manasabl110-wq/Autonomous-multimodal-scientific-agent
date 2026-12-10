"""Persist embeddings and searchable source metadata in ChromaDB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from autosci.literature.paths import CHROMA_DIR, COLLECTION_NAME, EMBEDDINGS_DIR

EMBEDDING_DIR = EMBEDDINGS_DIR
DB_DIR = CHROMA_DIR


def _client_at(path: str | Path) -> Any:
    import chromadb

    return chromadb.PersistentClient(path=str(path))


def store_embeddings(
    embedding_dir: str | Path = EMBEDDING_DIR,
    db_dir: str | Path = DB_DIR,
    client: Any = None,
) -> int:
    """Upsert vectors and metadata; clients can be injected for tests."""
    directory = Path(embedding_dir)
    if not directory.exists():
        return 0
    files = sorted(directory.glob("*.npz"))
    if not files:
        return 0
    client = client or _client_at(db_dir)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    total = 0
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            embeddings = data["embeddings"]
            chunk_ids = data["chunk_ids"].astype(str).tolist()
            paper_ids = data["paper_ids"].astype(str).tolist()
            texts = data["texts"].astype(str).tolist()
            chunk_numbers = (
                data["chunk_numbers"].tolist()
                if "chunk_numbers" in data.files
                else [0] * len(texts)
            )
            source_files = (
                data["source_files"].astype(str).tolist()
                if "source_files" in data.files
                else [path.name] * len(texts)
            )
            paper_metadata = (
                [json.loads(value) for value in data["paper_metadata"].astype(str).tolist()]
                if "paper_metadata" in data.files
                else [{} for _ in texts]
            )
        metadatas = []
        for index, paper in enumerate(paper_metadata):
            authors = paper.get("authors", [])
            metadatas.append({
                "paper_id": paper_ids[index],
                "source_file": source_files[index],
                "chunk_number": int(chunk_numbers[index]),
                "title": str(paper.get("title") or ""),
                "abstract": str(paper.get("abstract") or paper.get("summary") or ""),
                "published": str(paper.get("published") or ""),
                "url": str(paper.get("url") or paper.get("entry_id") or ""),
                "pdf_url": str(paper.get("pdf_url") or ""),
                "publication_status": str(paper.get("publication_status") or "unknown"),
                "venue": str(paper.get("venue") or ""),
                "authors_json": json.dumps(authors, ensure_ascii=False),
            })
        collection.upsert(
            ids=chunk_ids,
            embeddings=np.asarray(embeddings).tolist(),
            documents=texts,
            metadatas=metadatas,
        )
        total += len(texts)
    return total


if __name__ == "__main__":
    print("Embeddings stored:", store_embeddings())
