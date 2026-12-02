"""Generate local sentence embeddings for chunk JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from autosci.literature.paths import (
    CHUNKS_DIR,
    EMBEDDINGS_DIR,
    EMBEDDING_MODEL_NAME,
)

INPUT_DIR = CHUNKS_DIR
OUTPUT_DIR = EMBEDDINGS_DIR
MODEL_NAME = EMBEDDING_MODEL_NAME


def generate_embeddings(
    input_dir: str | Path = INPUT_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    model: Any = None,
) -> list[dict[str, Any]]:
    """Encode chunk files and return a per-file success/failure summary.

    The return value is a per-file outcome list rather than the previous
    integrated chunk-count integer, so callers can identify failed files.
    """
    source_dir, destination = Path(input_dir), Path(output_dir)
    if not source_dir.exists():
        return []
    files = sorted(
        path for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".json"
    )
    if not files:
        return []
    if model is None:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(MODEL_NAME)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            return [
                {
                    "filename": path.name,
                    "status": "failed",
                    "error": error,
                }
                for path in files
            ]
    destination.mkdir(parents=True, exist_ok=True)
    outcomes: list[dict[str, Any]] = []
    for path in files:
        try:
            chunks = json.loads(path.read_text(encoding="utf-8"))
            if not chunks:
                outcomes.append({
                    "filename": path.name,
                    "status": "skipped",
                    "reason": "empty",
                    "chunks": 0,
                })
                continue
            texts = [str(chunk["text"]) for chunk in chunks]
            vectors = model.encode(
                texts, show_progress_bar=False, convert_to_numpy=True
            )
            metadata = [chunk.get("paper_metadata", {}) for chunk in chunks]
            output_path = destination / f"{path.stem}.npz"
            np.savez_compressed(
                output_path,
                embeddings=np.asarray(vectors, dtype=np.float32),
                chunk_ids=np.asarray([chunk["chunk_id"] for chunk in chunks], dtype=str),
                paper_ids=np.asarray([chunk["paper_id"] for chunk in chunks], dtype=str),
                texts=np.asarray(texts, dtype=str),
                chunk_numbers=np.asarray(
                    [int(chunk.get("chunk_number", 0)) for chunk in chunks],
                    dtype=np.int64,
                ),
                source_files=np.asarray(
                    [str(chunk.get("source_file", "")) for chunk in chunks], dtype=str
                ),
                paper_metadata=np.asarray(
                    [json.dumps(item, ensure_ascii=False) for item in metadata],
                    dtype=str,
                ),
            )
            outcomes.append({
                "filename": path.name,
                "status": "success",
                "chunks": len(chunks),
                "path": str(output_path),
            })
        except Exception as exc:
            outcomes.append({
                "filename": path.name,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return outcomes


if __name__ == "__main__":
    print("Embeddings generated:", generate_embeddings())
