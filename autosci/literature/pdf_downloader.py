"""Download arXiv PDFs and persist paper metadata beside each document."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from autosci.literature.arxiv_fetcher import fetch_research_papers
from autosci.literature.paths import PAPERS_DIR

DOWNLOAD_DIR = PAPERS_DIR


def _safe_id(paper: dict[str, Any], index: int) -> str:
    identifier = str(paper.get("paper_id") or paper.get("id") or "")
    if not identifier:
        raise ValueError(f"Paper at index {index} is missing paper_id.")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", identifier).strip("._")
    if not safe:
        raise ValueError(f"Paper at index {index} has an unusable paper_id.")
    return safe


def download_papers(
    topic: str,
    papers: list[dict[str, Any]] | None = None,
    output_dir: str | Path = DOWNLOAD_DIR,
    http_session: Any = None,
) -> list[Path]:
    """Download PDFs, returning paths; metadata is saved in a sibling JSON file."""
    if http_session is None:
        import requests

        http_session = requests
    records = papers if papers is not None else fetch_research_papers(topic)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for index, paper in enumerate(records, start=1):
        paper_id = _safe_id(paper, index)
        pdf_url = str(paper.get("pdf_url") or "")
        if not pdf_url:
            continue
        filepath = directory / f"{paper_id}.pdf"
        metadata_path = directory / f"{paper_id}.json"
        if filepath.exists():
            if not metadata_path.exists():
                metadata_path.write_text(
                    json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            downloaded.append(filepath)
            continue
        try:
            response = http_session.get(pdf_url, timeout=60, stream=True)
            response.raise_for_status()
            content = response.content
            if not content.startswith(b"%PDF"):
                raise ValueError(f"Response for {paper_id} is not a PDF.")
            filepath.write_bytes(content)
            metadata_path.write_text(
                json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            filepath.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            raise
        downloaded.append(filepath)
    return downloaded


if __name__ == "__main__":
    print("Downloaded:", download_papers(input("Enter research topic: ")))
