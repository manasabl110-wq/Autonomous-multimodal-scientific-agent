"""Export retrieved source passages and distances as timestamped JSON."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autosci.literature.paths import RESEARCH_EXPORTS_DIR
from autosci.literature.research_interface import get_research_evidence


def retrieve_research(
    query: str,
    top_k: int = 5,
    **search_dependencies: Any,
) -> list[dict[str, Any]]:
    return get_research_evidence(
        query, top_k=top_k, **search_dependencies
    )["research_evidence"]


def export_research(
    query: str,
    evidence: list[dict[str, Any]],
    output_dir: str | Path = RESEARCH_EXPORTS_DIR,
) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", query.strip())[:48].strip("_") or "query"
    filepath = directory / f"{timestamp}_{slug}.json"
    payload = {
        "research_query": query,
        "total_results": len(evidence),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_evidence": evidence,
    }
    filepath.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return filepath


if __name__ == "__main__":
    query = input("Enter research question (or exit): ")
    if query.strip().lower() != "exit":
        print(export_research(query, retrieve_research(query)))
