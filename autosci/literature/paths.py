"""Project-relative paths for the literature processing pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"
EXTRACTED_TEXT_DIR = DATA_DIR / "extracted_text"
CLEANED_TEXT_DIR = DATA_DIR / "cleaned_text"
CHUNKS_DIR = DATA_DIR / "chunks"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
CHROMA_DIR = DATA_DIR / "chroma_db"
RESEARCH_EXPORTS_DIR = DATA_DIR / "research_exports"
COLLECTION_NAME = "research_papers"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
