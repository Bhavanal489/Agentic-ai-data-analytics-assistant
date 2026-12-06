"""Shared Streamlit UI rendering helpers for charts, badges, and assistant traces."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from models import AssistantResponse, ChartSpec
from tools.visualization_tool import PALETTE, apply_light_theme, build_plotly_figure


def format_inr(value: float | int) -> str:
    """Format numeric currency cleanly."""
    return f"₹{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"₹{value:,.0f}"


def render_assistant_response_card(resp: AssistantResponse, key_prefix: str) -> None:
    """Render structured agent trace, SQL, data table, chart, and explanation."""
    # Status & metadata bar
    mode_label = "Live AI (Gemini)" if resp.mode == "live_ai" else "Demo Mode"
    status_badge = (
        ":green-badge[:material/check_circle: Success]"
        if resp.execution_status == "success"
        else ":red-badge[:material/error: Failed]"
    )
    st.markdown(
        f"**Agent:** `{resp.selected_agent}` · **Mode:** `{mode_label}` · "
        f"**Duration:** `{resp.duration_ms:.1f} ms` · {status_badge}"
    )

    if resp.error_message and resp.execution_status == "failed":
        st.error(resp.error_message, title="Execution issue")

    # Main business explanation
    if resp.explanation:
        st.markdown(resp.explanation)

    # Visualization from actual query results
    df = pd.DataFrame(resp.result_rows)
    if not df.empty and resp.chart_spec.chart_type != "none":
        fig = build_plotly_figure(df, resp.chart_spec)
        if fig is not None:
            st.plotly_chart(
                fig,
                width="stretch",
                key=f"{key_prefix}_chart",
                alt=resp.chart_spec.title or f"Chart for {resp.question}",
            )

    # Supporting SQL & Data Table in clean tabs / containers
    if resp.generated_sql or not df.empty:
        col_left, col_right = st.columns([1.2, 1.0], gap="medium")
        with col_left:
            if not df.empty:
                st.caption(f"Query result table ({resp.row_count} row(s))")
                st.dataframe(
                    df,
                    width="stretch",
                    hide_index=True,
                    height=min(320, 44 + 35 * len(df)),
                    alt=f"Result table for {resp.question}",
                )
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results CSV",
                    data=csv_bytes,
                    file_name="query_results.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key=f"{key_prefix}_dl",
                )
        with col_right:
            if resp.generated_sql:
                st.caption(
                    f"Generated SQL · Validation: `{resp.sql_validation_status}` · "
                    f"Execution: `{resp.query_execution_status}`"
                )
                st.code(resp.generated_sql, language="sql")

    # Agent trace & limitations expander
    with st.expander("Agent workflow trace & details", expanded=False):
        st.markdown(f"- **Intent:** `{resp.intent}`")
        st.markdown(
            f"- **Tables inspected:** {', '.join(f'`{t}`' for t in resp.tables_inspected) or 'None'}"
        )
        st.markdown(
            f"- **Workflow nodes executed:** {' → '.join(f'`{n}`' for n in resp.workflow_nodes)}"
        )
        st.markdown(
            f"- **Tools invoked:** {', '.join(f'`{t}`' for t in resp.tool_calls) or 'None'}"
        )
        st.markdown(f"- **Retry count:** `{resp.retry_count}`")
        if resp.sql_validation_error:
            st.markdown(f"- **SQL validation error:** {resp.sql_validation_error}")
        if resp.limitations:
            st.markdown("- **Limitations & notes:**")
            for lim in resp.limitations:
                st.markdown(f"  - {lim}")


def build_overview_line_chart(df: pd.DataFrame, x: str, y: str, title: str):
    """Build a light-theme Plotly line chart for dashboard time series."""
    fig = px.line(df, x=x, y=y, markers=True, color_discrete_sequence=[PALETTE[0]])
    return apply_light_theme(fig, title=title)


def build_overview_bar_chart(df: pd.DataFrame, x: str, y: str, title: str, color: str | None = None):
    """Build a light-theme Plotly bar chart."""
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        color_discrete_sequence=PALETTE,
    )
    return apply_light_theme(fig, title=title)


def build_overview_pie_chart(df: pd.DataFrame, names: str, values: str, title: str):
    """Build a light-theme Plotly donut chart."""
    fig = px.pie(
        df,
        names=names,
        values=values,
        hole=0.45,
        color_discrete_sequence=PALETTE,
    )
    return apply_light_theme(fig, title=title)
