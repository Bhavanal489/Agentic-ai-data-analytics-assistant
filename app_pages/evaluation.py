"""Evaluation Report page: Deterministic SQL ground-truth checks and optional Live AI benchmarks."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agents.graph import run_analytics_workflow
from agents.prompts import DEMO_QUERIES
from config import get_gemini_api_key, get_gemini_model
from scripts.evaluate_agent import run_deterministic_sql_evaluation

st.caption(
    "Measures SQL correctness against independent Pandas ground truth, unsafe SQL rejection, and data-quality detection. Deterministic and Live AI metrics are tracked separately."
)

# Section 1: Deterministic Evaluation Suite
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("1. Deterministic SQL, Security & Data-Quality Evaluation")
        if st.button("Run deterministic evaluation (16 questions)", icon=":material/play_arrow:", type="primary"):
            with st.spinner("Running 16 analytical questions, 10 unsafe SQL checks, and DQ profiling..."):
                st.session_state.eval_report = run_deterministic_sql_evaluation()

    report = st.session_state.get("eval_report")
    if report is None:
        st.info("Click **Run deterministic evaluation** to verify all 16 ground-truth questions and security checks.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5, gap="small")
        c1.metric(
            "SQL Correctness",
            f"{report['passed_questions']}/{report['total_questions']} ({report['sql_correctness_pct']}%)",
            border=True,
        )
        c2.metric("Execution Success", f"{report['execution_success_pct']}%", border=True)
        c3.metric("Avg Latency", f"{report['avg_duration_ms']:.1f} ms", border=True)
        c4.metric(
            "Unsafe SQL Rejected",
            f"{report['unsafe_sql_rejected']}/{report['unsafe_sql_total']} ({report['unsafe_rejection_pct']}%)",
            border=True,
        )
        c5.metric(
            "DQ Detection",
            "PASS" if report["dq_detection_passed"] else "FAIL",
            border=True,
        )

        eval_df = pd.DataFrame(report["question_results"])[
            ["id", "question", "expected", "actual", "status", "duration_ms"]
        ]
        st.dataframe(
            eval_df,
            width="stretch",
            hide_index=True,
            alt="Results of 16 deterministic analytical evaluation questions compared to Pandas ground truth",
        )
        st.download_button(
            "Download evaluation report CSV",
            data=eval_df.to_csv(index=False).encode("utf-8"),
            file_name="deterministic_evaluation_report.csv",
            mime="text/csv",
            icon=":material/download:",
        )

# Section 2: Optional Live AI Evaluation (separate from deterministic SQL results)
with st.container(border=True):
    st.subheader("2. Live Gemini AI Evaluation (Optional)")
    api_key = get_gemini_api_key(st.session_state.get("api_key_override"))
    model_name = get_gemini_model(st.session_state.get("model_override"))

    if not api_key:
        st.info(
            "Configure `GEMINI_API_KEY` in Settings to benchmark live LLM SQL generation on sample questions.",
            icon=":material/key:",
        )
    else:
        st.caption(f"Configured model: `{model_name}` · Runs a compact 5-question live AI benchmark to stay within free-tier rate limits.")
        if st.button("Run 5-question Live AI benchmark", icon=":material/auto_awesome:"):
            sample_qs = [q["question"] for q in DEMO_QUERIES if q["intent"] == "sql_analytics"][:5]
            live_rows = []
            with st.spinner("Benchmarking Live Gemini workflow..."):
                for q in sample_qs:
                    resp = run_analytics_workflow(
                        question=q,
                        api_key_override=api_key,
                        model_override=model_name,
                    )
                    live_rows.append(
                        {
                            "Question": q,
                            "Mode Used": resp.mode,
                            "Status": resp.execution_status,
                            "SQL Valid": resp.sql_validation_status,
                            "Rows": resp.row_count,
                            "Retries": resp.retry_count,
                            "Duration (ms)": resp.duration_ms,
                            "Error": resp.error_message,
                        }
                    )
            st.dataframe(
                pd.DataFrame(live_rows),
                width="stretch",
                hide_index=True,
                alt="Live Gemini AI benchmark results",
            )
