"""Extract searchable text from downloaded PDFs."""

from __future__ import annotations

from pathlib import Path

from autosci.literature.paths import EXTRACTED_TEXT_DIR, PAPERS_DIR

PDF_DIR = PAPERS_DIR
OUTPUT_DIR = EXTRACTED_TEXT_DIR


def extract_text(pdf_path: str | Path) -> str:
    """Extract page text with PyMuPDF; OCR is not performed."""
    import pymupdf

    document = pymupdf.open(str(pdf_path))
    try:
        return "".join(
            f"\n\n--- Page {page_number} ---\n{page.get_text()}"
            for page_number, page in enumerate(document, start=1)
        )
    finally:
        document.close()


def process_pdfs(
    pdf_dir: str | Path = PDF_DIR,
    output_dir: str | Path = OUTPUT_DIR,
) -> list[dict[str, str]]:
    source_dir, destination = Path(pdf_dir), Path(output_dir)
    if not source_dir.exists():
        return []
    destination.mkdir(parents=True, exist_ok=True)
    outcomes = []
    pdf_files = sorted(
        path for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    for pdf_path in pdf_files:
        output_path = destination / f"{pdf_path.stem}.txt"
        try:
            text = extract_text(pdf_path)
            if not text.strip():
                raise ValueError("No readable text extracted.")
            output_path.write_text(text, encoding="utf-8")
            outcomes.append({"paper_id": pdf_path.stem, "status": "success", "path": str(output_path)})
        except Exception as exc:
            outcomes.append({
                "paper_id": pdf_path.stem,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
    return outcomes


if __name__ == "__main__":
    print(process_pdfs())
