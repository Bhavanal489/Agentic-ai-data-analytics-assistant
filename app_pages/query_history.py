"""Query History page: Persisted SQLite history of user questions, SQL, and outcomes."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from services.history_service import clear_history_and_logs, fetch_query_history

st.caption("Persisted record of natural-language questions, generated SQL queries, results, and timings stored in SQLite.")

history_df = fetch_query_history(limit=200)

with st.container(horizontal=True, vertical_alignment="center"):
    status_filter = st.segmented_control(
        "Filter by status",
        options=["All", "success", "failed"],
        default="All",
        key="qh_status_filter",
    )
    if st.button("Clear history & logs", icon=":material/delete:", type="tertiary"):
        clear_history_and_logs()
        st.rerun()

if history_df.empty:
    st.info(
        "No assistant queries recorded yet. Ask a question in AI Analytics Assistant to see persisted history here.",
        icon=":material/history:",
    )
else:
    filtered = (
        history_df
        if status_filter == "All" or not status_filter
        else history_df[history_df["execution_status"] == status_filter]
    )

    display_cols = [
        "id",
        "created_at",
        "question",
        "mode",
        "selected_agent",
        "execution_status",
        "row_count",
        "duration_ms",
    ]
    st.dataframe(
        filtered[display_cols],
        width="stretch",
        hide_index=True,
        alt="Persisted query history records",
    )

    st.download_button(
        "Export query history CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="query_history.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    if not filtered.empty:
        selected_id = st.selectbox(
            "Inspect query record details",
            options=filtered["id"].tolist(),
            format_func=lambda qid: f"#{qid}: {filtered.loc[filtered['id'] == qid, 'question'].iloc[0][:80]}",
        )
        row = filtered[filtered["id"] == selected_id].iloc[0]
        with st.container(border=True):
            st.markdown(f"**Question:** {row['question']}")
            st.markdown(
                f"**Agent:** `{row['selected_agent']}` · **Mode:** `{row['mode']}` · "
                f"**Status:** `{row['execution_status']}` · **Duration:** `{row['duration_ms']:.1f} ms`"
            )
            if row["generated_sql"]:
                st.code(row["generated_sql"], language="sql")
            if row["explanation"]:
                st.markdown("**Explanation:**")
                st.markdown(row["explanation"])
            if row["error_message"]:
                st.error(row["error_message"])
            if row["result_preview_json"]:
                try:
                    preview_rows = json.loads(row["result_preview_json"])
                    if preview_rows:
                        st.markdown("**Stored result preview (up to 10 rows):**")
                        st.dataframe(
                            pd.DataFrame(preview_rows),
                            width="stretch",
                            hide_index=True,
                            alt=f"Result preview for query #{selected_id}",
                        )
                except Exception:
                    pass
