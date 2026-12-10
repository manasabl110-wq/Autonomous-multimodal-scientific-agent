"""Create overlapping, source-addressable text chunks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autosci.literature.paths import CHUNKS_DIR, CLEANED_TEXT_DIR, PAPERS_DIR

INPUT_DIR = CLEANED_TEXT_DIR
OUTPUT_DIR = CHUNKS_DIR
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    words = text.split()
    step = chunk_size - overlap
    return [
        " ".join(words[start : start + chunk_size])
        for start in range(0, len(words), step)
        if words[start : start + chunk_size]
    ]


def process_files(
    input_dir: str | Path = INPUT_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    metadata_dir: str | Path = PAPERS_DIR,
) -> list[dict[str, Any]]:
    source_dir, destination, metadata_root = (
        Path(input_dir), Path(output_dir), Path(metadata_dir)
    )
    if not source_dir.exists():
        return []
    destination.mkdir(parents=True, exist_ok=True)
    outcomes = []
    sources = sorted(
        source for source in source_dir.iterdir()
        if source.is_file() and source.suffix.lower() == ".txt"
    )
    for source in sources:
        try:
            text = source.read_text(encoding="utf-8")
            if not text.strip():
                outcomes.append({
                    "paper_id": source.stem,
                    "filename": source.name,
                    "status": "skipped",
                    "reason": "empty",
                })
                continue
            metadata_path = metadata_root / f"{source.stem}.json"
            paper_metadata = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.exists()
                else {"paper_id": source.stem, "title": source.stem}
            )
            records = [
                {
                    "chunk_id": f"{source.stem}_{index}",
                    "paper_id": str(paper_metadata.get("paper_id") or source.stem),
                    "source_file": source.name,
                    "chunk_number": index,
                    "chunk_size_words": len(chunk.split()),
                    "text": chunk,
                    "paper_metadata": paper_metadata,
                }
                for index, chunk in enumerate(chunk_text(text), start=1)
            ]
            target = destination / f"{source.stem}.json"
            target.write_text(
                json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            outcomes.append({
                "paper_id": source.stem,
                "filename": source.name,
                "status": "success",
                "chunks": len(records),
                "path": str(target),
            })
        except Exception as exc:
            outcomes.append({
                "paper_id": source.stem,
                "filename": source.name,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return outcomes


if __name__ == "__main__":
    print(process_files())
