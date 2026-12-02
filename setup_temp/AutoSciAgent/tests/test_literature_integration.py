"""Offline tests for literature imports, retrieval output, and Member 2 adaptation."""

from __future__ import annotations

import importlib
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from autosci.agents.schemas import ResearchPaperInput


class FakeModel:
    def encode(self, text):
        assert text == "query"
        return [0.25, 0.75]


class FakeCollection:
    def count(self):
        return 2

    def query(self, **kwargs):
        assert kwargs["n_results"] == 2
        return {
            "ids": [["2401.00001_1", "2401.00002_2"]],
            "documents": [["paper one passage", "paper two passage"]],
            "metadatas": [[
                {
                    "paper_id": "2401.00001",
                    "title": "First paper",
                    "abstract": "First abstract",
                    "published": "2024-01-03T00:00:00+00:00",
                    "url": "https://arxiv.org/abs/2401.00001",
                    "publication_status": "preprint",
                    "authors_json": '["Author A"]',
                    "chunk_number": 1,
                    "source_file": "2401.00001.txt",
                },
                {
                    "paper_id": "2401.00002",
                    "title": "Second paper",
                    "abstract": "Second abstract",
                    "published": "2024-02-04T00:00:00+00:00",
                    "url": "https://arxiv.org/abs/2401.00002",
                    "publication_status": "preprint",
                    "authors_json": '["Author B"]',
                    "chunk_number": 2,
                    "source_file": "2401.00002.txt",
                },
            ]],
            "distances": [[0.12, 0.34]],
        }


def test_importing_literature_modules_does_not_initialize_external_services(monkeypatch):
    blocked = {"chromadb", "sentence_transformers", "groq", "arxiv", "pymupdf"}
    original_import = __import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in blocked:
            raise AssertionError(f"External module imported eagerly: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded_import)
    modules = [
        "autosci.literature.arxiv_fetcher",
        "autosci.literature.pdf_downloader",
        "autosci.literature.pdf_parser",
        "autosci.literature.text_cleaner",
        "autosci.literature.text_chunker",
        "autosci.literature.embedding_generator",
        "autosci.literature.vector_database",
        "autosci.literature.semantic_search",
        "autosci.literature.research_interface",
        "autosci.literature.research_export",
        "autosci.literature.rag_pipeline",
        "autosci.literature.adapters",
    ]
    for module_name in modules:
        importlib.import_module(module_name)


def test_interface_returns_full_paper_and_chunk_metadata_without_services():
    from autosci.literature.research_interface import get_research_evidence

    result = get_research_evidence(
        "query", top_k=5, model=FakeModel(), collection=FakeCollection()
    )
    assert result["total_results"] == 2
    first = result["research_evidence"][0]
    assert first["paper_id"] == "2401.00001"
    assert first["chunk_id"] == first["source_id"] == "2401.00001_1"
    assert first["title"] == "First paper"
    assert first["abstract"] == "First abstract"
    assert first["published"].startswith("2024-01-03")
    assert first["authors"] == ["Author A"]
    assert first["chunk_number"] == 1
    assert first["distance_score"] == 0.12
    assert first["research_content"] == "paper one passage"


def test_adapter_groups_chunks_and_matches_member2_schema():
    from autosci.literature.adapters import retrieval_to_research_papers

    retrieval = {
        "research_query": "query",
        "total_results": 2,
        "research_evidence": [
            {
                "paper_id": "2401.00001",
                "chunk_id": "chunk-a",
                "title": "First paper",
                "abstract": "First abstract",
                "authors": ["Author A"],
                "published": "2024-01-03T00:00:00+00:00",
                "publication_status": "preprint",
                "url": "https://arxiv.org/abs/2401.00001",
                "chunk_number": 4,
                "source_file": "2401.00001.txt",
                "distance_score": 0.1,
                "research_content": "A relevant passage.",
            },
            {
                "paper_id": "2401.00001",
                "chunk_id": "chunk-b",
                "chunk_number": 5,
                "source_file": "2401.00001.txt",
                "distance_score": 0.2,
                "research_content": "A second passage.",
            },
        ],
    }
    papers = retrieval_to_research_papers(retrieval)
    assert len(papers) == 1
    paper = papers[0]
    assert isinstance(paper, ResearchPaperInput)
    assert paper.paper_id == "2401.00001"
    assert paper.year == 2024
    assert [chunk.source_id for chunk in paper.text_chunks] == ["chunk-a", "chunk-b"]
    assert [(chunk.source_id, chunk.text) for chunk in paper.text_chunks] == [
        ("chunk-a", "A relevant passage."),
        ("chunk-b", "A second passage."),
    ]
    assert paper.content_for_review().endswith("A second passage.")
    assert paper.metadata["retrieval_scores"][0]["distance_score"] == 0.1
    assert "not evidence support" in paper.metadata["retrieval_scores"][0]["interpretation"]
    assert paper.metadata["retrieved_chunks"] == [
        {
            "paper_id": "2401.00001",
            "chunk_id": "chunk-a",
            "source_id": "chunk-a",
            "chunk_number": 4,
            "source_file": "2401.00001.txt",
            "distance_score": 0.1,
            "interpretation": "retrieval distance; not evidence support",
        },
        {
            "paper_id": "2401.00001",
            "chunk_id": "chunk-b",
            "source_id": "chunk-b",
            "chunk_number": 5,
            "source_file": "2401.00001.txt",
            "distance_score": 0.2,
            "interpretation": "retrieval distance; not evidence support",
        },
    ]


def test_adapter_accepts_full_paper_metadata_and_empty_results():
    from autosci.literature.adapters import retrieval_to_research_papers

    papers = retrieval_to_research_papers(
        [{
            "paper_id": "2401.00001",
            "chunk_id": "c1",
            "source_file": "2401.00001.txt",
            "chunk_number": 1,
            "distance_score": 0.15,
            "text": "source passage",
        }],
        paper_metadata=[{
            "paper_id": "2401.00001",
            "title": "Canonical title",
            "summary": "Canonical abstract",
            "published": "2024-01-03",
            "pdf_url": "https://arxiv.org/pdf/2401.00001",
            "publisher_extra": "retained",
        }],
    )
    assert papers[0].title == "Canonical title"
    assert papers[0].abstract == "Canonical abstract"
    assert papers[0].metadata["published"] == "2024-01-03"
    assert papers[0].metadata["pdf_url"] == "https://arxiv.org/pdf/2401.00001"
    assert papers[0].metadata["publisher_extra"] == "retained"
    assert retrieval_to_research_papers({"research_evidence": []}) == []
    assert retrieval_to_research_papers([]) == []


def test_adapter_rejects_missing_or_unknown_paper_ids():
    from autosci.literature.adapters import retrieval_to_research_papers

    with pytest.raises(ValueError, match="canonical paper_id"):
        retrieval_to_research_papers([{"chunk_id": "c1", "text": "passage"}])
    with pytest.raises(ValueError, match="canonical paper_id"):
        retrieval_to_research_papers([{
            "paper_id": "Unknown",
            "chunk_id": "c1",
            "text": "passage",
        }])


def test_paper_ranker_supports_all_strategies_and_grouping():
    from autosci.literature.paper_ranker import rank_papers

    groups = {
        "paper-a": [0.4, 0.1, 0.3, 0.8],
        "paper-b": [0.2, 0.2],
        "paper-c": [0.5],
    }

    minimum = rank_papers(groups, "minimum")
    assert [item["paper_id"] for item in minimum] == ["paper-a", "paper-b", "paper-c"]
    assert [item["ranking_score"] for item in minimum] == [0.1, 0.2, 0.5]

    average = rank_papers(groups, "average")
    assert [item["paper_id"] for item in average] == ["paper-b", "paper-a", "paper-c"]
    assert average[0]["average_distance"] == 0.2

    top3 = rank_papers(groups, "top3_average")
    assert [item["paper_id"] for item in top3] == ["paper-b", "paper-a", "paper-c"]
    assert top3[1]["ranking_score"] == pytest.approx((0.1 + 0.3 + 0.4) / 3)


def test_paper_ranker_handles_ties_one_two_and_empty_chunks():
    from autosci.literature.paper_ranker import (
        rank_papers,
        rank_retrieved_chunks,
    )

    assert rank_papers({}, "average") == []
    assert rank_retrieved_chunks([], "top3_average") == []

    tied = rank_papers(
        {"paper-z": [0.1], "paper-a": [0.1], "paper-m": [0.1]},
        "top3_average",
    )
    assert [item["paper_id"] for item in tied] == ["paper-a", "paper-m", "paper-z"]
    assert [item["rank"] for item in tied] == [1, 2, 3]


def test_paper_ranker_rejects_invalid_and_preserves_provenance():
    from autosci.literature.paper_ranker import group_papers, rank_retrieved_chunks

    records = [
        {
            "paper_id": "paper-a",
            "chunk_id": "a1",
            "source_file": "a.txt",
            "chunk_number": 1,
            "distance_score": 0.4,
            "research_content": "A.",
        },
        {
            "paper_id": "paper-a",
            "chunk_id": "a2",
            "source_file": "a.txt",
            "chunk_number": 2,
            "distance_score": 0.2,
            "research_content": "B.",
        },
    ]
    ranked = rank_retrieved_chunks(records, "minimum")
    assert ranked[0]["paper_id"] == "paper-a"
    assert ranked[0]["chunks"] == records
    assert ranked[0]["chunks"] is not records

    for invalid_distance in (-0.1, float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="finite, non-negative"):
            group_papers([{**records[0], "distance_score": invalid_distance}])
    with pytest.raises(ValueError, match="canonical paper_id"):
        group_papers([{**records[0], "paper_id": "Unknown"}])
    with pytest.raises(ValueError, match="distance_score"):
        group_papers([{"paper_id": "paper-a"}])


def test_precision_at_k_relevant_nonrelevant_empty_and_invalid_k():
    from autosci.literature.retrieval_evaluation import precision_at_k

    assert precision_at_k(["A", "B", "C"], ["A", "B", "C"], 3) == 1.0
    assert precision_at_k(["A", "B", "C"], ["A", "C"], 3) == pytest.approx(2 / 3)
    assert precision_at_k(["A", "B"], ["C"], 2) == 0.0
    assert precision_at_k([], ["A"], 3) == 0.0
    assert precision_at_k(["A", "B"], ["A"], 5) == 0.5
    for invalid_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            precision_at_k(["A"], ["A"], invalid_k)


def test_reciprocal_rank_uses_full_ranking_including_no_relevant_result():
    from autosci.literature.retrieval_evaluation import reciprocal_rank

    assert reciprocal_rank(["A", "B"], ["A"]) == 1.0
    assert reciprocal_rank(["A", "B"], ["B"]) == 0.5
    assert reciprocal_rank(["A", "B", "C"], ["C"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["A", "B"], ["C"]) == 0.0
    assert reciprocal_rank([], ["A"]) == 0.0


def test_mrr_uses_full_ranking_and_counts_queries_without_relevant_result():
    from autosci.literature.retrieval_evaluation import evaluate_retrieval

    def mock_retrieve(query, top_k):
        assert top_k == 7
        if query == "below-k":
            return {
                "research_evidence": [
                    {"paper_id": "paper-1"},
                    {"paper_id": "paper-2"},
                    {"paper_id": "paper-3"},
                    {"paper_id": "paper-relevant"},
                ]
            }
        return {"research_evidence": [{"paper_id": "paper-x"}]}

    result = evaluate_retrieval(
        [
            {"query": "below-k", "relevant_papers": ["paper-relevant"]},
            {"query": "none", "relevant_papers": ["paper-missing"]},
        ],
        k=3,
        retrieval_depth=7,
        retriever=mock_retrieve,
    )

    assert result["retrieval_depth"] == 7
    assert result["mean_reciprocal_rank"] == pytest.approx((1 / 4 + 0.0) / 2)
    assert result["results"][0]["reciprocal_rank"] == 0.25
    assert result["results"][0]["precision_at_k"] == 0.0
    assert result["results"][1]["reciprocal_rank"] == 0.0


def test_evaluation_rejects_empty_dataset_and_invalid_depth():
    from autosci.literature.retrieval_evaluation import evaluate_retrieval

    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_retrieval([], k=5)
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retrieval(
            [{"query": "q", "relevant_papers": ["A"]}],
            k=5,
            retrieval_depth=0,
        )


def test_arxiv_fetcher_preserves_canonical_identity_without_network(monkeypatch):
    from autosci.literature.arxiv_fetcher import fetch_research_papers

    class FakeSearch:
        def __init__(self, **kwargs):
            assert kwargs["query"] == "topic"
            assert kwargs["max_results"] == 1

    fake_arxiv = SimpleNamespace(
        Search=FakeSearch,
        SortCriterion=SimpleNamespace(Relevance="relevance"),
    )
    monkeypatch.setitem(sys.modules, "arxiv", fake_arxiv)

    class FakeClient:
        def results(self, search):
            yield SimpleNamespace(
                get_short_id=lambda: "2401.00001v2",
                entry_id="https://arxiv.org/abs/2401.00001v2",
                title="A paper",
                authors=[SimpleNamespace(name="Author")],
                summary="Abstract",
                published=datetime(2024, 1, 3, tzinfo=timezone.utc),
                pdf_url="https://arxiv.org/pdf/2401.00001v2",
                journal_ref=None,
            )

    paper = fetch_research_papers(" topic ", max_results=1, client=FakeClient())[0]
    assert paper["paper_id"] == "2401.00001v2"
    assert paper["abstract"] == "Abstract"
    assert paper["year"] == 2024
    assert paper["publication_status"] == "preprint"


def test_evidence_validation_rejects_invalid_provenance():
    from autosci.literature.research_validation import validate_evidence_record

    assert validate_evidence_record({
        "chunk_id": "chunk-1",
        "paper_id": "2401.00001",
        "source_file": "2401.00001.txt",
        "chunk_number": 1,
        "distance_score": 0.12,
        "research_content": "Valid source passage.",
    }) == []

    invalid = validate_evidence_record({
        "chunk_id": "",
        "paper_id": "Unknown",
        "source_file": "",
        "chunk_number": 0,
        "distance_score": float("-inf"),
        "research_content": " ",
    })
    assert "Invalid chunk_id." in invalid
    assert "Missing metadata: paper_id" in invalid
    assert "Invalid source_file." in invalid
    assert "Invalid chunk_number." in invalid
    assert "Invalid distance_score." in invalid
    assert "Research content is empty or invalid." in invalid


def test_adapter_explicitly_rejects_missing_or_invalid_chunk_numbers():
    from autosci.literature.adapters import retrieval_to_research_papers

    base = {
        "paper_id": "2401.00001",
        "chunk_id": "chunk-1",
        "source_file": "2401.00001.txt",
        "distance_score": 0.15,
        "research_content": "Valid source passage.",
    }
    with pytest.raises(ValueError, match="Missing required field: chunk_number"):
        retrieval_to_research_papers([base])
    with pytest.raises(ValueError, match="Invalid chunk_number"):
        retrieval_to_research_papers([{**base, "chunk_number": 0}])


def test_chunker_continues_after_bad_metadata_and_accepts_uppercase_txt(tmp_path):
    from autosci.literature.text_chunker import process_files

    input_dir = tmp_path / "cleaned"
    metadata_dir = tmp_path / "papers"
    output_dir = tmp_path / "chunks"
    input_dir.mkdir()
    metadata_dir.mkdir()
    (input_dir / "a.txt").write_text("first paper", encoding="utf-8")
    (metadata_dir / "a.json").write_text("{invalid", encoding="utf-8")
    (input_dir / "b.TXT").write_text("second paper", encoding="utf-8")

    outcomes = process_files(input_dir, output_dir, metadata_dir)

    assert [item["status"] for item in outcomes] == ["failed", "success"]
    assert outcomes[0]["filename"] == "a.txt"
    assert "JSONDecodeError" in outcomes[0]["error"]
    assert outcomes[1]["filename"] == "b.TXT"
    assert (output_dir / "b.json").exists()


def test_embedding_generation_continues_after_bad_file_and_accepts_uppercase_json(
    tmp_path,
):
    from autosci.literature.embedding_generator import generate_embeddings

    input_dir = tmp_path / "chunks"
    output_dir = tmp_path / "embeddings"
    input_dir.mkdir()
    (input_dir / "a.json").write_text("{invalid", encoding="utf-8")
    (input_dir / "b.JSON").write_text(
        '[{"chunk_id":"b_1","paper_id":"2401.00001","chunk_number":1,'
        '"source_file":"b.TXT","text":"valid passage"}]',
        encoding="utf-8",
    )

    class Model:
        def encode(self, texts, **kwargs):
            assert texts == ["valid passage"]
            return [[0.1, 0.2]]

    outcomes = generate_embeddings(input_dir, output_dir, model=Model())

    assert [item["status"] for item in outcomes] == ["failed", "success"]
    assert outcomes[0]["filename"] == "a.json"
    assert "JSONDecodeError" in outcomes[0]["error"]
    assert outcomes[1]["filename"] == "b.JSON"
    assert outcomes[1]["chunks"] == 1
    assert (output_dir / "b.npz").exists()


def test_pdf_and_text_processors_accept_uppercase_extensions(tmp_path, monkeypatch):
    from autosci.literature import pdf_parser, text_cleaner

    pdf_dir = tmp_path / "pdfs"
    extracted_dir = tmp_path / "extracted"
    text_dir = tmp_path / "text"
    cleaned_dir = tmp_path / "cleaned"
    pdf_dir.mkdir()
    text_dir.mkdir()
    for name in ("lower.pdf", "upper.PDF"):
        (pdf_dir / name).write_bytes(b"mock pdf")
    for name in ("lower.txt", "upper.TXT"):
        (text_dir / name).write_text("some text", encoding="utf-8")
    monkeypatch.setattr(pdf_parser, "extract_text", lambda path: "extracted text")

    pdf_outcomes = pdf_parser.process_pdfs(pdf_dir, extracted_dir)
    text_outcomes = text_cleaner.process_text_files(text_dir, cleaned_dir)

    assert len(pdf_outcomes) == 2
    assert {item["paper_id"] for item in pdf_outcomes} == {"lower", "upper"}
    assert len(text_outcomes) == 2
    assert (cleaned_dir / "upper.TXT").exists()
