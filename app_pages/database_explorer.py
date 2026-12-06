"""Database Explorer page: Inspect SQLite schemas, PK/FK constraints, and run read-only SQL."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import MAX_QUERY_ROWS, QUERY_TIMEOUT_SECONDS
from tools.schema_tool import get_table_schema, list_tables
from tools.sql_executor import execute_readonly_sql

st.caption(
    "Inspect live SQLite tables, columns, primary/foreign keys, preview records, and run validated read-only SELECT queries."
)

tables = list_tables(include_quality_test=True, include_internal=False)

col_left, col_right = st.columns([1.0, 1.4], gap="medium")

with col_left:
    with st.container(border=True):
        st.subheader("Tables & schema")
        selected_tbl = st.selectbox("Select table", options=tables, key="explorer_tbl")
        schema = get_table_schema(selected_tbl)
        st.caption(
            f"Source: `{schema.source_type}` · Rows: `{schema.row_count:,}` · Columns: `{len(schema.columns)}`"
        )
        if schema.description:
            st.markdown(schema.description)

        col_df = pd.DataFrame(
            [
                {
                    "Column": c.name,
                    "Type": c.data_type,
                    "PK": "Yes" if c.primary_key else "",
                    "Nullable": "Yes" if c.nullable else "No",
                }
                for c in schema.columns
            ]
        )
        st.dataframe(
            col_df,
            width="stretch",
            hide_index=True,
            alt=f"Schema columns and primary keys for {selected_tbl}",
        )

        if schema.foreign_keys:
            st.markdown("**Foreign keys**")
            fk_df = pd.DataFrame(
                [
                    {
                        "Column": fk.from_column,
                        "References Table": fk.to_table,
                        "References Column": fk.to_column,
                    }
                    for fk in schema.foreign_keys
                ]
            )
            st.dataframe(
                fk_df,
                width="stretch",
                hide_index=True,
                alt=f"Foreign key relationships for {selected_tbl}",
            )

with col_right:
    with st.container(border=True):
        st.subheader(f"Record preview: `{selected_tbl}`")
        preview_limit = st.slider("Preview rows", min_value=5, max_value=100, value=20, step=5)
        safe_ident = selected_tbl.replace('"', '""')
        prev_res = execute_readonly_sql(
            f'SELECT * FROM "{safe_ident}" LIMIT {preview_limit};',
            max_rows=preview_limit,
        )
        if prev_res.success:
            prev_df = pd.DataFrame(prev_res.rows)
            st.dataframe(
                prev_df,
                width="stretch",
                hide_index=True,
                height=340,
                alt=f"First {preview_limit} rows of table {selected_tbl}",
            )
        else:
            st.error(prev_res.error_message)

# Read-Only SQL Console
with st.container(border=True):
    st.subheader("Safe read-only SQL console")
    st.caption(
        f"Enforced by SQLGlot AST validation + SQLite query_only mode (max {MAX_QUERY_ROWS} rows, {QUERY_TIMEOUT_SECONDS}s timeout)."
    )
    default_sql = f'SELECT * FROM "{selected_tbl}" LIMIT 25;'
    sql_input = st.text_area(
        "SQL query (SELECT / WITH only)",
        value=default_sql,
        height=130,
        key="explorer_sql_editor",
    )

    if st.button("Run read-only SQL", icon=":material/play_arrow:", type="primary"):
        exec_res = execute_readonly_sql(
            sql_input,
            max_rows=MAX_QUERY_ROWS,
            timeout_seconds=QUERY_TIMEOUT_SECONDS,
        )
        if exec_res.success:
            st.success(
                f"Executed in {exec_res.duration_ms:.2f} ms · Returned {exec_res.row_count} row(s)"
                + (" (truncated to row limit)" if exec_res.truncated else "")
            )
            res_df = pd.DataFrame(exec_res.rows)
            if not res_df.empty:
                st.dataframe(
                    res_df,
                    width="stretch",
                    hide_index=True,
                    alt="SQL console query result table",
                )
                st.download_button(
                    "Download query result CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="sql_explorer_results.csv",
                    mime="text/csv",
                    icon=":material/download:",
                )
            else:
                st.info("Query succeeded and returned 0 rows.")
        else:
            st.error(exec_res.error_message, title="SQL validation / execution blocked")
