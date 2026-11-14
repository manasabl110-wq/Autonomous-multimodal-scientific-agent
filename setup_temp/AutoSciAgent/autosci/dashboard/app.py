"""Minimal Streamlit page to try the Member 3 pipeline.

Run from the project root:   streamlit run autosci/dashboard/app.py
Member 4 will grow this into the full dashboard.
"""

import sys
from pathlib import Path

# Make "import autosci" work when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from autosci.code_execution import (
    CodeGenerator,
    DockerSandbox,
    ExperimentRunner,
    OfflineTemplateGenerator,
)
from autosci.models import Hypothesis

st.set_page_config(page_title="AutoSciAgent - Experiment Runner", layout="wide")
st.title("AutoSciAgent - Code Generation & Execution")

sandbox = DockerSandbox()
if not sandbox.is_available():
    st.error("Docker is not running. Start Docker Desktop and refresh this page.")
    st.stop()
if not sandbox.image_exists():
    st.warning("Sandbox image not built yet. Run: python scripts/build_sandbox_image.py")
    st.stop()

offline = st.sidebar.checkbox("Offline template (no Gemini needed)", value=False)
statement = st.text_area(
    "Hypothesis",
    "Students who sleep 8+ hours score higher on exams than students who sleep less than 6 hours.",
)

if st.button("Run experiment", type="primary"):
    generator = OfflineTemplateGenerator() if offline else CodeGenerator()
    runner = ExperimentRunner(generator=generator, sandbox=sandbox)
    with st.spinner("Generating, validating and running in Docker..."):
        record = runner.run_hypothesis(Hypothesis(id="H1", statement=statement))

    (st.success if record.status.value == "success" else st.error)(f"Status: {record.status.value}")
    if record.error:
        st.code(record.error)
    if record.final_results:
        st.subheader("Results")
        st.json(record.final_results)

    st.subheader("Attempts")
    durations = []
    for a in record.attempts:
        with st.expander(f"Attempt {a.attempt}", expanded=False):
            st.text(a.validation.summary())
            st.code(a.code, language="python")
            if a.execution:
                st.caption(f"{a.execution.status.value} in {a.execution.duration_seconds}s")
                durations.append({"attempt": a.attempt, "seconds": a.execution.duration_seconds})
    if durations:
        st.plotly_chart(px.bar(durations, x="attempt", y="seconds", title="Execution time per attempt"))
