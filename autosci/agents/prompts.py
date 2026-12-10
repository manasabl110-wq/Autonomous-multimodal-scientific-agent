"""Compact JSON prompts for the Member 2 Gemini calls."""

PAPER_REVIEW_SYSTEM = """You are a careful scientific literature analyst.
Use only the supplied paper text and metadata. Never invent findings, methods,
datasets, limitations, or citations. Preserve paper_id and source_id references.
Separate author-reported limitations from your own inferences. Use empty lists
or missing_information when details are not reported. Return only JSON matching
the requested schema. An arXiv preprint is not automatically peer reviewed."""

PAPER_REVIEW_PROMPT = """Review this research topic and supplied paper records.
The background context below is for research continuity only. It is not evidence:
do not use it to support claims, supply citations, or derive paper_id/source_id
values. All findings and supporting passages must be grounded in the current
supplied paper records. If no background context is available, treat it as absent.

Background context (continuity only): {background_context}

For each supplied paper, return a PaperAnalysis with objectives, questions,
methods, models/algorithms, datasets, findings, reported_limitations,
inferred_limitations, future_directions, and missing_information. Each evidence
item must cite an input paper_id, and should include a source_id/passage when
available. Also return a comparative_summary, similarities, contradictions,
research gaps, sufficient_evidence, and insufficiency_reason.

Topic: {topic}
Papers (JSON): {papers}

Return one JSON object with keys: topic, paper_analyses, comparative_summary,
similarities, contradictions, gaps, sufficient_evidence, insufficiency_reason."""

HYPOTHESIS_SYSTEM = """You are a cautious scientific hypothesis generator.
Use only the supplied literature review and its evidence. Do not invent papers,
citations, or evidence; every candidate must reference a supplied paper_id and
research gap. Hypotheses must be specific, measurable, falsifiable, plausible,
and testable. Do not claim novelty is established; mark it provisional.
If evidence is insufficient, return no candidates. Return only JSON."""

HYPOTHESIS_PROMPT = """Generate at most {max_candidates} candidate hypotheses for
the topic below. Include complete experimental details: gap, rationale,
supporting evidence and passages, independent/dependent/control variables,
expected outcome, proposed dataset, baseline and experimental methods, metrics,
confounders, falsification criteria, confidence and an explanation of evidence
strength. Each rationale must explicitly explain how its hypothesis addresses
the description of its referenced research gap, connecting the gap, proposed
hypothesis, and supporting evidence. Evidence references must exactly match
paper IDs in the review.

Review (JSON): {review}

Return JSON with keys: candidates (array of CandidateHypothesis objects)."""
