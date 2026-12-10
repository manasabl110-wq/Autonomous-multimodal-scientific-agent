import streamlit as st

from autosci.literature.arxiv_fetcher import fetch_research_papers
from autosci.agents import ResearchCoordinator


def render_research_tab(settings):
    st.subheader("Research Discovery")
    st.caption("Find arXiv papers, review their evidence, identify research gaps, and generate hypotheses.")

    topic = st.text_input(
        "Research topic",
        placeholder="e.g. Multimodal scientific agents",
        key="research_topic",
    )
    max_results = st.number_input(
        "Maximum papers",
        min_value=1,
        max_value=10,
        value=5,
        key="research_max_results",
    )

    if st.button("Fetch research papers", key="fetch_research_papers"):
        if not topic.strip():
            st.warning("Enter a research topic first.")
        else:
            try:
                with st.spinner("Searching arXiv..."):
                    papers = fetch_research_papers(
                        topic.strip(),
                        max_results=int(max_results),
                    )

                # Give every abstract a traceable evidence-source ID.
                for paper in papers:
                    abstract = paper.get("abstract", "")
                    paper["text_chunks"] = (
                        [{
                            "source_id": f"{paper['paper_id']}:abstract",
                            "text": abstract,
                        }]
                        if abstract.strip()
                        else []
                    )

                st.session_state["research_papers"] = papers
                st.session_state["research_saved_topic"] = topic.strip()
                st.success(f"Retrieved {len(papers)} paper(s).")
            except Exception as exc:
                st.error(f"Paper retrieval failed: {exc}")

    papers = st.session_state.get("research_papers", [])
    saved_topic = st.session_state.get("research_saved_topic", "")

    if papers:
        st.markdown("### Retrieved papers")
        for index, paper in enumerate(papers, start=1):
            with st.expander(f"{index}. {paper.get('title', 'Untitled paper')}"):
                st.write("Authors:", ", ".join(paper.get("authors", [])))
                st.write("Year:", paper.get("year", "Unknown"))
                st.write("Source:", paper.get("publication_status", "Unknown"))
                st.write(paper.get("abstract", "No abstract available."))
                if paper.get("url"):
                    st.markdown(f"[Open paper]({paper['url']})")

        if not getattr(settings, "google_api_key", None):
            st.info(
                "Paper retrieval is available. AI literature review and "
                "hypothesis generation require GOOGLE_API_KEY in your local environment."
            )
        elif st.button(
            "Review papers and generate hypotheses",
            key="run_research_review",
        ):
            try:
                with st.spinner("Reviewing literature and generating hypotheses..."):
                    result = ResearchCoordinator().run_detailed(
                        saved_topic,
                        papers,
                    )

                st.markdown("### Research analysis")
                st.write("Status:", result.status)

                review = result.literature_review
                if review:
                    st.write("Sufficient evidence:", review.sufficient_evidence)
                    st.write("Comparative summary:", review.comparative_summary)
                    if review.insufficiency_reason:
                        st.warning(review.insufficiency_reason)

                    st.markdown("### Research gaps")
                    if review.gaps:
                        for gap in review.gaps:
                            st.write(f"**{gap.gap_id}:** {gap.description}")
                            st.caption(f"Evidence strength: {gap.evidence_strength}")
                    else:
                        st.info("No validated research gaps were returned.")

                st.markdown("### Generated hypotheses")
                if result.candidates:
                    evaluations = {
                        item.candidate_id: item
                        for item in result.evaluations
                    }
                    for candidate in result.candidates:
                        st.markdown(f"**{candidate.statement}**")
                        st.write("Rationale:", candidate.rationale)
                        evaluation = evaluations.get(candidate.candidate_id)
                        if evaluation:
                            st.write("Evaluation score:", evaluation.score)
                            st.write("Evaluation:", evaluation.rationale)
                        st.write(
                            "Selected:",
                            candidate.candidate_id in result.selected_candidate_ids,
                        )
                        st.divider()
                else:
                    st.info("No hypotheses were generated.")
                if result.error:
                    st.error(result.error)

            except Exception as exc:
                st.error(f"Research analysis failed: {exc}")
