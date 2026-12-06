"""Data Quality page: Deterministic Pandas data-quality profiling and CSV export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import QUALITY_TEST_TABLE
from tools.profiling_tool import analyze_table_quality, quality_report_to_dataframe
from tools.schema_tool import list_tables
from tools.visualization_tool import PALETTE, apply_light_theme

st.caption(
    "Uses deterministic Pandas operations to detect missing values, duplicates, invalid negatives, type mismatches, and IQR outliers without altering source tables."
)

tables = list_tables(include_quality_test=True, include_internal=False)
default_idx = tables.index(QUALITY_TEST_TABLE) if QUALITY_TEST_TABLE in tables else 0

selected_table = st.selectbox(
    "Select dataset table to inspect",
    options=tables,
    index=default_idx,
    help="Select 'dq_imperfect_orders' to test intentional missing values, duplicates, negative numbers, outliers, and type mismatches.",
)

if selected_table == QUALITY_TEST_TABLE:
    st.info(
        "Inspecting the dedicated imperfect test dataset (`dq_imperfect_orders`). The 6 core synthetic tables remain clean and separate.",
        icon=":material/science:",
    )

report = analyze_table_quality(selected_table)
report_df = quality_report_to_dataframe(report)

# KPI Summary Cards
k1, k2, k3, k4, k5 = st.columns(5, gap="small")
k1.metric("Total Rows", f"{report.total_rows:,}", border=True)
k2.metric("Total Columns", f"{report.total_columns}", border=True)
k3.metric("Completeness", f"{report.overall_completeness_pct:.1f}%", border=True)
k4.metric("Duplicate Rows", f"{report.duplicate_rows:,}", border=True)
k5.metric(
    "Invalid / Outliers",
    f"{report.total_invalid_values + report.total_outliers:,}",
    border=True,
)

# Summary Notes
with st.container(border=True):
    st.markdown("**Key data-quality findings**")
    for note in report.summary_notes:
        st.markdown(f"- {note}")

# Charts Row
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        fig_comp = px.bar(
            report_df,
            x="Column",
            y="Completeness (%)",
            color_discrete_sequence=[PALETTE[0]],
        )
        fig_comp.update_yaxes(range=[0, 105])
        apply_light_theme(fig_comp, title="Column Completeness (%)")
        st.plotly_chart(
            fig_comp,
            width="stretch",
            alt=f"Column completeness percentages for {selected_table}",
        )

with c2:
    with st.container(border=True):
        issue_melt = report_df.melt(
            id_vars=["Column"],
            value_vars=[
                "Missing",
                "Invalid Numeric",
                "Negative Values",
                "Type/Format Mismatches",
                "Outliers (IQR)",
            ],
            var_name="Issue Type",
            value_name="Count",
        )
        fig_issues = px.bar(
            issue_melt,
            x="Column",
            y="Count",
            color="Issue Type",
            barmode="stack",
            color_discrete_sequence=PALETTE,
        )
        apply_light_theme(fig_issues, title="Detected Anomalies by Column")
        st.plotly_chart(
            fig_issues,
            width="stretch",
            alt=f"Detected missing, invalid, negative, mismatched, and outlier counts per column for {selected_table}",
        )

# Detailed Column Report Table & Export
with st.container(border=True):
    st.subheader("Column-level quality report")
    st.dataframe(
        report_df,
        width="stretch",
        hide_index=True,
        alt=f"Column-level data quality metrics for {selected_table}",
    )
    csv_data = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download quality report CSV",
        data=csv_data,
        file_name=f"{selected_table}_quality_report.csv",
        mime="text/csv",
        icon=":material/download:",
    )
