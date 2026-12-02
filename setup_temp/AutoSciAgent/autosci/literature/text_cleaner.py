"""Normalize extracted paper text."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from autosci.literature.paths import CLEANED_TEXT_DIR, EXTRACTED_TEXT_DIR

INPUT_DIR = EXTRACTED_TEXT_DIR
OUTPUT_DIR = CLEANED_TEXT_DIR


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text).replace("\x00", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def process_text_files(
    input_dir: str | Path = INPUT_DIR,
    output_dir: str | Path = OUTPUT_DIR,
) -> list[dict[str, str]]:
    source_dir, destination = Path(input_dir), Path(output_dir)
    if not source_dir.exists():
        return []
    destination.mkdir(parents=True, exist_ok=True)
    outcomes = []
    text_files = sorted(
        path for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    )
    for source in text_files:
        try:
            cleaned = clean_text(source.read_text(encoding="utf-8"))
            if not cleaned:
                raise ValueError("Empty document after cleaning.")
            target = destination / source.name
            target.write_text(cleaned, encoding="utf-8")
            outcomes.append({"paper_id": source.stem, "status": "success", "path": str(target)})
        except (OSError, UnicodeError, ValueError) as exc:
            outcomes.append({
                "paper_id": source.stem,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return outcomes


if __name__ == "__main__":
    print(process_text_files())
