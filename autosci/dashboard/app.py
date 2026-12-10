"""AutoSciAgent Member 4 dashboard.

Run from the project root:
    streamlit run autosci/dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from autosci.dashboard.research_tab import render_research_tab

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from autosci.config import get_settings
from autosci.evaluation.evaluator import evaluate_record, load_experiment_records
from autosci.evaluation.report_generator import build_markdown_report, record_to_csv_row
from autosci.agents.critic_agent import CriticAgent
from autosci.models import Hypothesis
from autosci.code_execution import (
    CodeGenerator,
    DockerSandbox,
    ExperimentRunner,
    OfflineTemplateGenerator,
)

st.set_page_config(page_title="AutoSciAgent | Research Workbench", page_icon="🧪", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 14px 16px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

settings = get_settings()
OUTPUT_ROOT = Path(settings.output_dir) / "experiments"

def status_value(value: Any) -> str:
    return getattr(value, "value", value if value is not None else "unknown")

def refresh_records():
    return load_experiment_records(OUTPUT_ROOT)

records = refresh_records()
st.title("🧪 AutoSciAgent")
st.caption("Autonomous Multimodal Scientific Discovery Agent · Experiment evaluation and monitoring")

with st.sidebar:
    st.header("Workspace")
    st.caption("Member 4 · Evaluation, Dashboard & Integration")
    if st.button("↻ Refresh experiment history", use_container_width=True):
        st.rerun()
    st.divider()
    st.caption(f"Records directory: `{OUTPUT_ROOT}`")
    st.caption(f"Configured attempts: {settings.max_code_attempts}")
    st.caption(f"Sandbox timeout: {settings.sandbox_timeout_seconds}s")

tab_overview, tab_runner, tab_history, tab_evaluation, tab_reports, tab_research = st.tabs(
    ["Overview", "Experiment Runner", "History", "Evaluation", "Reports", "Research Discovery"]
)

# ------------------------------ Overview -----------------------------------
with tab_overview:
    evaluations = [evaluate_record(r) for r in records]
    total = len(records)
    successful = sum(status_value(r.get("status")) == "success" for r in records)
    failed = sum(status_value(r.get("status")) in {"validation_failed", "execution_failed"} for r in records)
    aborted = sum(status_value(r.get("status")) == "aborted" for r in records)
    rate = (successful / total * 100) if total else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total experiments", total)
    c2.metric("Successful", successful)
    c3.metric("Failed", failed)
    c4.metric("Success rate", f"{rate:.1f}%")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Experiment status")
        if total:
            status_df = pd.DataFrame([
                {"Status": "Success", "Count": successful},
                {"Status": "Failed", "Count": failed},
                {"Status": "Aborted", "Count": aborted},
            ])
            st.plotly_chart(px.pie(status_df, names="Status", values="Count", hole=.55), use_container_width=True)
        else:
            st.info("No saved experiments yet. Run your first experiment in the Experiment Runner tab.")
    with right:
        st.subheader("Execution time by attempt")
        durations = []
        for rec in records:
            for attempt in rec.get("attempts", []):
                execution = attempt.get("execution") or {}
                if execution.get("duration_seconds") is not None:
                    durations.append({
                        "Hypothesis": rec.get("hypothesis", {}).get("id", "Unknown"),
                        "Attempt": attempt.get("attempt", 0),
                        "Seconds": execution.get("duration_seconds", 0),
                    })
        if durations:
            st.plotly_chart(px.bar(pd.DataFrame(durations), x="Hypothesis", y="Seconds",
                                   color="Attempt", barmode="group"), use_container_width=True)
        else:
            st.info("Execution timing will appear after experiments have run.")

    st.subheader("Recent experiments")
    if records:
        recent_rows = []
        for rec in records[-10:][::-1]:
            h = rec.get("hypothesis") or {}
            recent_rows.append({
                "Hypothesis ID": h.get("id", "—"),
                "Statement": h.get("statement", "—"),
                "Status": status_value(rec.get("status")),
                "Attempts": len(rec.get("attempts", [])),
            })
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
    else:
        st.info("There is no history to show yet.")

# --------------------------- Experiment Runner ------------------------------
with tab_runner:
    st.subheader("Run a scientific hypothesis")
    with st.form("run_experiment_form"):
        hypothesis_id = st.text_input("Hypothesis ID", value=f"H{len(records) + 1}")
        statement = st.text_area(
            "Hypothesis statement",
            placeholder="Example: Students who sleep 8+ hours score higher on exams than students who sleep less than 6 hours.",
            height=110,
        )
        rationale = st.text_area("Rationale (optional)", height=70)
        expected = st.text_input("Expected outcome (optional)")
        dataset_hint = st.text_area("Dataset / data-location hint (optional)", height=70)
        offline = st.checkbox("Use offline template generator (no Gemini API call)", value=False)
        submitted = st.form_submit_button("Generate, validate and run", type="primary", use_container_width=True)

    if submitted:
        if not hypothesis_id.strip() or not statement.strip():
            st.error("Enter both a hypothesis ID and a hypothesis statement.")
        else:
            try:
                sandbox = DockerSandbox(settings=settings)
                if not sandbox.is_available():
                    st.error("Docker is not running. Start Docker Desktop, then retry.")
                elif not sandbox.image_exists():
                    st.error("Sandbox image is missing. Build it using the project's documented build script.")
                else:
                    generator = OfflineTemplateGenerator() if offline else CodeGenerator(settings=settings)
                    runner = ExperimentRunner(generator=generator, sandbox=sandbox, settings=settings)
                    hypothesis = Hypothesis(
                        id=hypothesis_id.strip(),
                        statement=statement.strip(),
                        rationale=rationale.strip(),
                        expected_outcome=expected.strip(),
                    )
                    with st.spinner("Generating code → validating → executing in Docker..."):
                        record = runner.run_hypothesis(hypothesis, dataset_hint=dataset_hint.strip())
                    st.session_state["last_record"] = record.to_dict()
                    st.success(f"Experiment finished: {record.status.value}")
                    if record.error:
                        st.warning(record.error)
                    st.rerun()
            except Exception as exc:
                st.exception(exc)

    last = st.session_state.get("last_record")
    if last:
        st.divider()
        st.subheader(f"Latest run · {last.get('hypothesis', {}).get('id', '')}")
        st.write(last.get("hypothesis", {}).get("statement", ""))
        st.write(f"**Status:** {last.get('status', 'unknown')}")
        if last.get("final_results") is not None:
            st.json(last["final_results"])
        for attempt in last.get("attempts", []):
            with st.expander(f"Attempt {attempt.get('attempt')} · {((attempt.get('execution') or {}).get('status') or 'not executed')}"):
                st.code(attempt.get("code", ""), language="python")
                validation = attempt.get("validation") or {}
                st.write("Validation:", "Valid" if validation.get("is_valid") else "Issues found")
                if validation.get("issues"):
                    st.json(validation["issues"])
                execution = attempt.get("execution") or {}
                if execution:
                    st.caption(f"Exit code: {execution.get('exit_code')} · Duration: {execution.get('duration_seconds', 0)} sec")
                    if execution.get("stderr"):
                        st.code(execution["stderr"])

# -------------------------------- History -----------------------------------
with tab_history:
    st.subheader("Saved experiment records")
    if records:
        statuses = sorted({status_value(r.get("status")) for r in records})
        chosen_status = st.selectbox("Filter by status", ["All"] + statuses)
        filtered = [r for r in records if chosen_status == "All" or status_value(r.get("status")) == chosen_status]
        search = st.text_input("Search hypothesis ID or statement")
        if search.strip():
            q = search.casefold()
            filtered = [r for r in filtered if q in str((r.get("hypothesis") or {}).get("id", "")).casefold()
                        or q in str((r.get("hypothesis") or {}).get("statement", "")).casefold()]
        for rec in filtered[::-1]:
            h = rec.get("hypothesis") or {}
            label = f"{h.get('id', 'Unknown')} · {status_value(rec.get('status'))}"
            with st.expander(label):
                st.write(h.get("statement", ""))
                st.caption(f"Attempts: {len(rec.get('attempts', []))} · Output folder: {rec.get('output_dir') or 'Not recorded'}")
                if rec.get("error"):
                    st.error(rec["error"])
                if rec.get("final_results") is not None:
                    st.json(rec["final_results"])
                st.json(rec)
    else:
        st.info("No record.json files found in the configured output directory.")

# ------------------------------- Evaluation --------------------------------
with tab_evaluation:
    st.subheader("Statistical evaluation")
    if not records:
        st.info("Run an experiment first. Evaluation will read its actual final_results.")
    else:
        options = []
        by_label = {}
        for i, rec in enumerate(records):
            h = rec.get("hypothesis") or {}
            label = f"{h.get('id', 'Unknown')} — {status_value(rec.get('status'))} (#{i+1})"
            options.append(label)
            by_label[label] = rec
        selected = st.selectbox("Choose experiment", options)
        rec = by_label[selected]
        result = evaluate_record(rec)
        if result["available"]:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("p-value", result.get("p_value_display", "Not supplied"))
            m2.metric("Effect size", result.get("effect_size_display", "Not supplied"))
            m3.metric("Test statistic", result.get("statistic_display", "Not supplied"))
            m4.metric("Sample size", result.get("sample_size_display", "Not supplied"))
            support = result.get("supports_hypothesis")
            if support is True:
                st.success("The experiment result marks the hypothesis as supported.")
            elif support is False:
                st.warning("The experiment result marks the hypothesis as not supported.")
            else:
                st.info("The record does not contain a supports_hypothesis value.")
            st.markdown(result["interpretation"])
            st.caption("Interpretation is based only on fields actually present in final_results; it does not establish causation.")
            with st.expander("Raw statistical results"):
                st.json(result["raw"])
        else:
            st.warning("This experiment has no final_results. It may have failed, been aborted, or produced no parsed result line.")
            st.write(result["interpretation"])
        # Statistical evaluation quality checks
        st.markdown("#### Statistical Data Quality Checks")

        quality_checks = result.get("quality_checks", [])

        if quality_checks:
            for check in quality_checks:
                if check["level"] == "error":
                    st.error(check["message"])
                else:
                    st.warning(check["message"])
        else:
            st.success("No statistical data quality issues detected.")

        # Independent Critic Agent Review
        st.divider()
        st.markdown("### 🤖 Independent Critic Agent Review")

        try:
            critic_result = CriticAgent().review(rec)

            c1, c2, c3 = st.columns(3)
            c1.metric("Critic Verdict", critic_result["verdict"])
            c2.metric("Errors", critic_result["errors"])
            c3.metric("Warnings", critic_result["warnings"])

            if critic_result["verdict"] == "PASS":
                st.success("Critic review passed.")
            elif critic_result["verdict"] == "REJECT":
                st.error("Critic review rejected this experiment.")
            else:
                st.warning("Critic review requires further attention.")

            for finding in critic_result["findings"]:
                if finding["level"] == "error":
                    st.error(finding["message"])
                else:
                    st.warning(finding["message"])

            with st.expander("Complete Critic Review Output"):
                st.json(critic_result)

        except Exception as exc:
            st.error(f"Critic Agent review failed: {exc}")
        st.markdown("#### Validation and execution quality")
        attempts = rec.get("attempts", [])
        quality_rows = []
        for a in attempts:
            val = a.get("validation") or {}
            exe = a.get("execution") or {}
            quality_rows.append({
                "Attempt": a.get("attempt"),
                "Validation valid": val.get("is_valid", False),
                "Validation errors": sum(x.get("level") == "error" for x in val.get("issues", [])),
                "Warnings": sum(x.get("level") == "warning" for x in val.get("issues", [])),
                "Execution": status_value(exe.get("status")) if exe else "Not run",
                "Duration (s)": exe.get("duration_seconds") if exe else None,
            })
        st.dataframe(pd.DataFrame(quality_rows), use_container_width=True, hide_index=True)

# -------------------------------- Reports -----------------------------------
with tab_reports:
    st.subheader("Export research results")
    if not records:
        st.info("No experiments are available to export.")
    else:
        report_records = records
        st.download_button(
            "Download all records (JSON)",
            data=json.dumps(report_records, indent=2, ensure_ascii=False),
            file_name="autosci_experiment_records.json",
            mime="application/json",
            use_container_width=True,
        )
        csv_rows = [record_to_csv_row(r) for r in report_records]
        st.download_button(
            "Download experiment summary (CSV)",
            data=pd.DataFrame(csv_rows).to_csv(index=False),
            file_name="autosci_experiment_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
        selected_index = st.selectbox(
            "Choose an experiment for a detailed report",
            range(len(report_records)),
            format_func=lambda i: f"{(report_records[i].get('hypothesis') or {}).get('id', 'Unknown')} — {status_value(report_records[i].get('status'))}",
        )
        selected_record = report_records[selected_index]
        report_text = build_markdown_report(selected_record)
        st.download_button(
            "Download detailed report (Markdown)",
            data=report_text,
            file_name=f"{(selected_record.get('hypothesis') or {}).get('id', 'experiment')}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        with st.expander("Preview detailed report"):
            st.markdown(report_text)
with tab_research:
    render_research_tab(settings)
