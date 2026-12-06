"""Data Analyst, Visualization, AI Explanation, and Response Generator nodes."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd

from agents.llm_client import call_gemini
from agents.prompts import EXPLANATION_SYSTEM_PROMPT
from agents.state import AnalyticsAgentState
from models import AssistantResponse, ChartSpec
from tools.visualization_tool import recommend_chart_spec


def data_analysis_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Compute deterministic KPIs, totals, averages, and trends from actual result rows."""
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("data_analysis")
    tools = list(state.get("tool_calls", []))

    rows = state.get("result_rows", [])
    quality_report = state.get("quality_report")

    if quality_report:
        summary = {
            "dataset_name": quality_report["dataset_name"],
            "total_rows": quality_report["total_rows"],
            "total_columns": quality_report["total_columns"],
            "duplicate_rows": quality_report["duplicate_rows"],
            "overall_completeness_pct": quality_report["overall_completeness_pct"],
            "total_missing_cells": quality_report["total_missing_cells"],
            "total_invalid_values": quality_report["total_invalid_values"],
            "total_outliers": quality_report["total_outliers"],
            "summary_notes": quality_report["summary_notes"],
        }
        tools.append("data_analyst.summarize_quality_metrics")
        return {
            **state,
            "analysis_summary": summary,
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    df = pd.DataFrame(rows)
    if df.empty:
        return {
            **state,
            "analysis_summary": {"row_count": 0, "metrics": {}},
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    metrics: dict[str, Any] = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        metrics[col] = {
            "sum": round(float(series.sum()), 2),
            "mean": round(float(series.mean()), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
        }

    # Identify top row & share if categorical + numeric
    non_numeric = [c for c in df.columns if c not in numeric_cols]
    highlights: list[str] = []
    if non_numeric and numeric_cols and len(df) > 1:
        label_col = non_numeric[0]
        val_col = numeric_cols[-1]
        for pref in ("revenue", "sales", "value", "orders", "order_count", "percentage"):
            match = [c for c in numeric_cols if pref in c.lower()]
            if match:
                val_col = match[0]
                break
        sorted_df = df.sort_values(by=val_col, ascending=False)
        top_row = sorted_df.iloc[0]
        bottom_row = sorted_df.iloc[-1]
        total_val = float(df[val_col].sum()) if pd.api.types.is_numeric_dtype(df[val_col]) else 0.0
        top_share = round((float(top_row[val_col]) / total_val) * 100.0, 2) if total_val > 0 else 0.0
        highlights.append(
            f"Highest {val_col}: {top_row[label_col]} ({top_row[val_col]:,.2f}"
            + (f", {top_share}% of result total)" if top_share > 0 and "pct" not in val_col.lower() else ")")
        )
        highlights.append(f"Lowest {val_col}: {bottom_row[label_col]} ({bottom_row[val_col]:,.2f})")

    tools.append("data_analyst.compute_pandas_kpis")
    return {
        **state,
        "analysis_summary": {
            "row_count": int(len(df)),
            "columns": list(df.columns),
            "metrics": metrics,
            "highlights": highlights,
        },
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def visualization_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Recommend an appropriate Plotly ChartSpec for the actual query/quality result."""
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("visualization")
    tools = list(state.get("tool_calls", []))

    rows = state.get("result_rows", [])
    df = pd.DataFrame(rows)

    if state.get("quality_report") and not df.empty:
        spec = ChartSpec(
            chart_type="bar",
            title=f"Column Completeness (%) — {state['quality_report']['dataset_name']}",
            x_col="Column",
            y_col="Completeness (%)",
            rationale="Bar chart compares completeness percentage across every column.",
        )
    else:
        spec = recommend_chart_spec(df, question=state.get("question", ""))

    tools.append("visualization_tool.recommend_chart_spec")
    return {
        **state,
        "chart_spec": spec.model_dump(),
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def _build_deterministic_explanation(state: AnalyticsAgentState) -> str:
    """Generate a grounded, non-fabricated explanation from computed summary statistics."""
    quality = state.get("quality_report")
    if quality:
        notes = " ".join(quality.get("summary_notes", []))
        return (
            f"**Data Quality Summary for `{quality['dataset_name']}`**\n\n"
            f"- **Rows / Columns:** {quality['total_rows']:,} rows across {quality['total_columns']} columns.\n"
            f"- **Overall Completeness:** {quality['overall_completeness_pct']}% ({quality['total_missing_cells']} missing cells).\n"
            f"- **Duplicates & Integrity:** {quality['duplicate_rows']} duplicate row(s), "
            f"{quality['total_invalid_values']} invalid/inconsistent value(s), and {quality['total_outliers']} IQR outlier(s).\n"
            f"- **Findings:** {notes}"
        )

    rows = state.get("result_rows", [])
    if not rows:
        return "The SQL query executed successfully against SQLite, but no matching records were found for your criteria."

    summary = state.get("analysis_summary", {})
    highlights = summary.get("highlights", [])
    metrics = summary.get("metrics", {})

    if len(rows) == 1:
        kv_items = [f"**{k.replace('_', ' ').title()}:** {v:,.2f}" if isinstance(v, float) else f"**{k.replace('_', ' ').title()}:** {v:,}" if isinstance(v, int) else f"**{k.replace('_', ' ').title()}:** {v}" for k, v in rows[0].items()]
        return "Query returned 1 summary record from SQLite:\n\n- " + "\n- ".join(kv_items)

    lines = [f"Analyzed **{len(rows)}** returned record(s) from the SQLite database:"]
    for h in highlights:
        lines.append(f"- {h}")
    for col, stats in list(metrics.items())[:2]:
        lines.append(
            f"- **{col.replace('_', ' ').title()}** ranges from `{stats['min']:,.2f}` to `{stats['max']:,.2f}` (mean `{stats['mean']:,.2f}`, sum `{stats['sum']:,.2f}`)."
        )
    return "\n".join(lines)


def ai_explanation_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Generate natural-language explanation (Gemini in Live AI mode, deterministic in Demo Mode)."""
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("ai_explanation")
    tools = list(state.get("tool_calls", []))

    mode = state.get("mode", "demo_mode")
    deterministic_text = _build_deterministic_explanation(state)

    if mode == "live_ai" and state.get("api_key"):
        sample_rows = state.get("result_rows", [])[:15]
        user_prompt = (
            f"User Question: {state['question']}\n\n"
            f"Selected Agent: {state.get('selected_agent')}\n"
            f"Executed SQL:\n{state.get('generated_sql', 'N/A (Pandas Data Quality)')}\n\n"
            f"Deterministic Summary:\n{json.dumps(state.get('analysis_summary', {}), default=str)}\n\n"
            f"Sample Result Rows (up to 15):\n{json.dumps(sample_rows, default=str)}\n\n"
            "Write a clear, concise business explanation grounded strictly in these results."
        )
        llm_res = call_gemini(
            system_prompt=EXPLANATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            api_key=state["api_key"],
            model_name=state.get("model_name", "gemini-2.5-flash"),
            temperature=0.2,
        )
        tools.append("gemini_llm.explain_results")
        if llm_res.success:
            return {
                **state,
                "explanation": llm_res.content,
                "workflow_nodes": nodes,
                "tool_calls": tools,
            }

        limitations = list(state.get("limitations", []))
        limitations.append(
            f"AI explanation fallback used ({llm_res.error_message}); showing deterministic summary computed from actual query results."
        )
        return {
            **state,
            "explanation": deterministic_text,
            "limitations": limitations,
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    return {
        **state,
        "explanation": deterministic_text,
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def response_generator_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Assemble final structured AssistantResponse and record execution duration."""
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("response_generator")

    start_time = float(state.get("start_time", time.perf_counter()))
    duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    limitations = list(state.get("limitations", []))
    if state.get("mode") == "demo_mode":
        limitations.append("Running in Demo Mode (deterministic SQL & rule-based explanation without Gemini API).")

    status = state.get("execution_status", "failed")
    explanation = state.get("explanation", "")
    if status == "failed" and not explanation:
        explanation = f"Unable to complete request: {state.get('error_message', 'Unknown error.')}"

    chart_dict = state.get("chart_spec") or {}
    chart_spec = ChartSpec(**chart_dict) if chart_dict else ChartSpec()

    resp = AssistantResponse(
        question=state["question"],
        mode="live_ai" if state.get("mode") == "live_ai" else "demo_mode",
        selected_agent=state.get("selected_agent", "SQL Analyst Agent"),
        intent=state.get("intent", "sql_analytics"),
        execution_status="success" if status == "success" else ("partial" if status == "partial" else "failed"),
        tables_inspected=state.get("tables_inspected", []),
        generated_sql=state.get("generated_sql", ""),
        sql_validation_status=state.get("sql_validation_status", "not_applicable"),
        sql_validation_error=state.get("sql_validation_error", ""),
        query_execution_status=state.get("query_execution_status", "not_applicable"),
        result_columns=state.get("result_columns", []),
        result_rows=state.get("result_rows", []),
        row_count=int(state.get("row_count", 0)),
        truncated=bool(state.get("truncated", False)),
        analysis_summary=state.get("analysis_summary", {}),
        chart_spec=chart_spec,
        explanation=explanation,
        limitations=limitations,
        workflow_nodes=nodes,
        tool_calls=state.get("tool_calls", []),
        retry_count=int(state.get("retry_count", 0)),
        error_message=state.get("error_message", ""),
        duration_ms=duration_ms,
        quality_report=state.get("quality_report"),
    )

    return {
        **state,
        "duration_ms": duration_ms,
        "workflow_nodes": nodes,
        "final_response": resp.model_dump(),
    }
