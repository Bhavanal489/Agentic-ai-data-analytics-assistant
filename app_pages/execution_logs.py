"""Agent Execution Logs page: LangGraph trace observability without sensitive keys."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from services.history_service import fetch_agent_logs

st.caption(
    "Detailed LangGraph execution traces: selected agents, workflow nodes, tool calls, retry counts, and errors. API keys are never logged."
)

logs_df = fetch_agent_logs(limit=200)

if logs_df.empty:
    st.info(
        "No agent execution traces logged yet. Run a question in AI Analytics Assistant to inspect LangGraph execution details.",
        icon=":material/terminal:",
    )
else:
    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.metric("Total Runs", f"{len(logs_df):,}", border=True)
    ok_rate = (logs_df["execution_status"] == "success").mean() * 100.0
    m2.metric("Success Rate", f"{ok_rate:.1f}%", border=True)
    m3.metric("Avg Duration", f"{logs_df['duration_ms'].mean():.1f} ms", border=True)
    m4.metric("Total Retries", f"{int(logs_df['retry_count'].sum())}", border=True)

    formatted_rows = []
    for _, r in logs_df.iterrows():
        nodes = json.loads(r["workflow_nodes_json"] or "[]")
        tools = json.loads(r["tool_calls_json"] or "[]")
        formatted_rows.append(
            {
                "ID": r["id"],
                "Timestamp": r["created_at"],
                "Mode": r["mode"],
                "Selected Agent": r["selected_agent"],
                "Intent": r["intent"],
                "Nodes Executed": " → ".join(nodes),
                "Tools Called": ", ".join(tools),
                "Status": r["execution_status"],
                "Retries": r["retry_count"],
                "Duration (ms)": r["duration_ms"],
                "Error": r["error_message"] or "",
            }
        )

    trace_df = pd.DataFrame(formatted_rows)
    st.dataframe(
        trace_df,
        width="stretch",
        hide_index=True,
        alt="LangGraph agent execution trace log table",
    )

    st.download_button(
        "Export execution logs CSV",
        data=trace_df.to_csv(index=False).encode("utf-8"),
        file_name="agent_execution_logs.csv",
        mime="text/csv",
        icon=":material/download:",
    )
