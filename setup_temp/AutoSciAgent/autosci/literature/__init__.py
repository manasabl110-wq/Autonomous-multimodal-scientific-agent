"""Literature retrieval and processing components.

External models, ChromaDB, network clients, and API keys are initialized only
when their corresponding operations are explicitly called.
"""

from autosci.literature.adapters import retrieval_to_research_papers
from autosci.literature.research_interface import get_research_evidence
from autosci.literature.research_validation import validate_evidence, validate_evidence_record
from autosci.literature.paper_ranker import (
    group_papers,
    rank_papers,
    rank_papers_by_average_distance,
    rank_retrieved_chunks,
)
from autosci.literature.retrieval_evaluation import (
    evaluate_retrieval,
    precision_at_k,
    reciprocal_rank,
)

__all__ = [
    "get_research_evidence",
    "retrieval_to_research_papers",
    "validate_evidence",
    "validate_evidence_record",
    "group_papers",
    "rank_papers",
    "rank_retrieved_chunks",
    "rank_papers_by_average_distance",
    "precision_at_k",
    "reciprocal_rank",
    "evaluate_retrieval",
]
