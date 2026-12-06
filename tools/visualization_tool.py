"""Plotly chart recommendation and light-theme figure generation from actual query results."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from models import ChartSpec

PALETTE = [
    "#2563EB",
    "#0D9488",
    "#7C3AED",
    "#D97706",
    "#DC2626",
    "#0891B2",
    "#4F46E5",
    "#059669",
]


def recommend_chart_spec(df: pd.DataFrame, question: str = "") -> ChartSpec:
    """Recommend the best Plotly visualization for a non-empty query result DataFrame."""
    if df.empty or len(df) < 2 or len(df.columns) < 2:
        return ChartSpec(
            chart_type="none",
            rationale="Result has fewer than 2 rows or columns; best displayed as KPI/table.",
        )

    q_lower = question.lower()
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric_cols = [c for c in df.columns if c not in numeric_cols]

    if not numeric_cols:
        return ChartSpec(
            chart_type="none",
            rationale="No numeric column available for charting.",
        )

    # Identify likely time/date dimension
    time_cols = [
        c
        for c in df.columns
        if any(tok in c.lower() for tok in ("month", "date", "year", "week", "day", "period"))
    ]

    # Pick primary metric column (prefer revenue/sales/amount/count/orders)
    y_col = numeric_cols[0]
    for pref in ("revenue", "sales", "payment", "value", "amount", "orders", "count", "pct", "percentage"):
        matched = [c for c in numeric_cols if pref in c.lower()]
        if matched:
            y_col = matched[0]
            break

    # Time series -> line chart
    if time_cols:
        x_col = time_cols[0]
        color_col = None
        other_cats = [c for c in non_numeric_cols if c != x_col]
        if other_cats and df[other_cats[0]].nunique() <= 8:
            color_col = other_cats[0]
        return ChartSpec(
            chart_type="line",
            title=f"{y_col.replace('_', ' ').title()} Over {x_col.replace('_', ' ').title()}",
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            rationale="Time dimension detected; line chart highlights trend.",
        )

    # Categorical + numeric
    if non_numeric_cols:
        x_col = non_numeric_cols[0]
        n_cats = df[x_col].nunique()
        if (
            any(tok in q_lower for tok in ("percentage", "share", "distribution", "proportion", "status"))
            and 2 <= n_cats <= 7
        ):
            return ChartSpec(
                chart_type="pie",
                title=f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}",
                x_col=x_col,
                y_col=y_col,
                rationale="Compact categorical share; pie/donut chart fits proportion view.",
            )
        return ChartSpec(
            chart_type="bar",
            title=f"{y_col.replace('_', ' ').title()} by {x_col.replace('_', ' ').title()}",
            x_col=x_col,
            y_col=y_col,
            rationale="Categorical comparison; bar chart clearly ranks values.",
        )

    # Two numeric columns -> scatter
    if len(numeric_cols) >= 2:
        return ChartSpec(
            chart_type="scatter",
            title=f"{numeric_cols[1].replace('_', ' ').title()} vs {numeric_cols[0].replace('_', ' ').title()}",
            x_col=numeric_cols[0],
            y_col=numeric_cols[1],
            rationale="Two numeric metrics detected; scatter plot shows relationship.",
        )

    return ChartSpec(chart_type="none", rationale="Tabular view is most appropriate.")


def apply_light_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply clean SaaS light-theme styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        margin=dict(l=40, r=24, t=48, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_color="#0F172A"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", tickfont=dict(color="#475569"))
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#E2E8F0", tickfont=dict(color="#475569"))
    return fig


def build_plotly_figure(df: pd.DataFrame, spec: ChartSpec) -> go.Figure | None:
    """Generate a Plotly figure from actual query results according to ChartSpec."""
    if df.empty or spec.chart_type == "none" or not spec.x_col or not spec.y_col:
        return None
    if spec.x_col not in df.columns or spec.y_col not in df.columns:
        return None

    plot_df = df.head(30).copy()

    if spec.chart_type == "line":
        fig = px.line(
            plot_df,
            x=spec.x_col,
            y=spec.y_col,
            color=spec.color_col if spec.color_col in plot_df.columns else None,
            markers=True,
            color_discrete_sequence=PALETTE,
        )
    elif spec.chart_type == "bar":
        fig = px.bar(
            plot_df,
            x=spec.x_col,
            y=spec.y_col,
            color=spec.color_col if spec.color_col in plot_df.columns else None,
            color_discrete_sequence=PALETTE,
        )
    elif spec.chart_type == "pie":
        fig = px.pie(
            plot_df,
            names=spec.x_col,
            values=spec.y_col,
            hole=0.42,
            color_discrete_sequence=PALETTE,
        )
    elif spec.chart_type == "scatter":
        fig = px.scatter(
            plot_df,
            x=spec.x_col,
            y=spec.y_col,
            color=spec.color_col if spec.color_col in plot_df.columns else None,
            color_discrete_sequence=PALETTE,
        )
    else:
        return None

    return apply_light_theme(fig, title=spec.title)
