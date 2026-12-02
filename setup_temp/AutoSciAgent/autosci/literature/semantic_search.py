"""Lazy semantic search against the local ChromaDB collection."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from autosci.literature.paths import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _load_model() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _load_collection(db_dir: str = str(CHROMA_DIR)) -> Any:
    import chromadb

    client = chromadb.PersistentClient(path=db_dir)
    return client.get_collection(name=COLLECTION_NAME)


def search_research_papers(
    query: str,
    top_k: int = 5,
    model: Any = None,
    collection: Any = None,
) -> dict[str, Any]:
    """Return Chroma results; scores remain distances, not support probabilities."""
    if not query or not query.strip():
        raise ValueError("Research query cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    model = _load_model() if model is None else model
    collection = _load_collection() if collection is None else collection
    encoded_query = model.encode(query.strip())
    query_embedding = (
        encoded_query.tolist()
        if callable(getattr(encoded_query, "tolist", None))
        else list(encoded_query)
    )
    count_method = getattr(collection, "count", None)
    if callable(count_method):
        count = count_method()
        if count == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
        top_k = min(top_k, count)
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )


if __name__ == "__main__":
    while True:
        query = input("Enter research query (or type exit): ")
        if query.strip().lower() == "exit":
            break
        try:
            results = search_research_papers(query)
            for index, document in enumerate(results["documents"][0], 1):
                metadata = results["metadatas"][0][index - 1] or {}
                distance = results["distances"][0][index - 1]
                print(
                    f"\nResult {index} | {metadata.get('paper_id', 'Unknown')} "
                    f"| distance={distance}\n{document[:1000]}"
                )
        except Exception as exc:
            print(f"Search failed: {type(exc).__name__}: {exc}")
