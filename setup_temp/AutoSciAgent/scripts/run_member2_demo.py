"""Run an offline Member 2 workflow using clearly synthetic sample papers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autosci.agents import ResearchCoordinator
from autosci.agents.hypothesis_generator import HypothesisGenerator
from autosci.agents.literature_reviewer import LiteratureReviewer


class _MockLLM:
    def __init__(self, response: dict) -> None:
        self.response = response

    def invoke(self, messages):
        return type("Response", (), {"content": json.dumps(self.response)})()


def _offline_coordinator() -> ResearchCoordinator:
    """Fixed mock outputs; deliberately labelled synthetic and not research claims."""
    review = {
        "topic": "sleep duration and learning (synthetic demo)",
        "paper_analyses": [{
            "paper_id": "SYNTH-PAPER-1",
            "research_objectives": ["Illustrate structured analysis only"],
            "findings": [{
                "claim": "Synthetic example only: longer sleep was associated with recall.",
                "paper_id": "SYNTH-PAPER-1",
                "source_id": "synthetic-chunk-1",
                "supporting_passage": "Synthetic demo passage; not a real paper.",
                "evidence_type": "reported_finding",
            }],
            "reported_limitations": [],
            "inferred_limitations": [],
        }],
        "comparative_summary": "Synthetic demonstration content; not a scientific literature review.",
        "gaps": [{
            "gap_id": "SYNTH-GAP-1",
            "description": "Synthetic gap used only to demonstrate the workflow.",
            "supporting_evidence": [{
                "claim": "Synthetic passage demonstrates traceable evidence.",
                "paper_id": "SYNTH-PAPER-1",
                "source_id": "synthetic-chunk-1",
                "evidence_type": "inference",
            }],
        }],
        "sufficient_evidence": True,
    }
    candidate = {
        "candidate_id": "SYNTH-H1",
        "statement": "In a synthetic study, the 8-hour group will score higher on a recall task than the 6-hour group.",
        "research_gap_id": "SYNTH-GAP-1",
        "rationale": "Synthetic example to demonstrate conversion and routing.",
        "supporting_evidence": [{
            "claim": "Synthetic demo passage; not a real paper.",
            "paper_id": "SYNTH-PAPER-1",
            "source_id": "synthetic-chunk-1",
            "supporting_passage": "Synthetic demo passage; not a real paper.",
            "evidence_type": "other",
        }],
        "independent_variables": ["assigned sleep duration"],
        "dependent_variables": ["recall score"],
        "control_variables": ["study material"],
        "expected_outcome": "The 8-hour group has a higher mean recall score.",
        "proposed_dataset": "A future controlled study; no dataset is included in this demo.",
        "baseline_methodology": "Compare 6-hour schedule with usual sleep.",
        "experimental_methodology": "Randomize eligible participants to 6- or 8-hour schedules.",
        "evaluation_metrics": ["mean difference", "confidence interval"],
        "confounding_factors": ["caffeine intake"],
        "falsification_criteria": "No positive between-group difference is observed.",
        "confidence": 0.3,
        "evidence_strength_explanation": "Synthetic mock evidence only.",
    }
    return ResearchCoordinator(
        reviewer=LiteratureReviewer(llm=_MockLLM(review)),
        generator=HypothesisGenerator(llm=_MockLLM({"candidates": [candidate]})),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="sleep duration and learning (synthetic demo)")
    args = parser.parse_args()
    papers = [{
        "paper_id": "SYNTH-PAPER-1",
        "title": "[SYNTHETIC DEMO — NOT A PUBLICATION]",
        "publication_status": "synthetic_demo",
        "abstract": "Synthetic demonstration content; not a genuine scientific paper.",
        "text_chunks": [{
            "source_id": "synthetic-chunk-1",
            "text": "Synthetic demo passage; not a real paper.",
        }],
    }]
    result = _offline_coordinator().run_detailed(
        args.topic, papers, session_id="offline-demo"
    )
    print("NOTICE: all sample paper text and outputs are synthetic demo data.")
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    print("\nShared Hypothesis objects for Member 3:")
    print(json.dumps(
        [hypothesis.__dict__ for hypothesis in result.selected_hypotheses()],
        indent=2,
    ))


if __name__ == "__main__":
    main()
