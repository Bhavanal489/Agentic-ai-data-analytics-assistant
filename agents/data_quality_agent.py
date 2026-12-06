"""Data Quality Agent node powered by deterministic Pandas profiling."""

from __future__ import annotations

from agents.state import AnalyticsAgentState
from config import DB_PATH, QUALITY_TEST_TABLE
from tools.profiling_tool import analyze_table_quality, quality_report_to_dataframe
from tools.schema_tool import list_tables


def _pick_target_table(question: str, available_tables: list[str], explicit_table: str = "") -> str:
    """Select the target table mentioned in the question, or default appropriately."""
    if explicit_table and explicit_table in available_tables:
        return explicit_table

    q_lower = question.lower()
    # Prefer exact table name mention (longest name first to match order_items before orders)
    for tbl in sorted(available_tables, key=len, reverse=True):
        if tbl.lower() in q_lower:
            return tbl

    # For general missing/duplicate test questions, inspect the dedicated imperfect dataset if available
    if QUALITY_TEST_TABLE in available_tables:
        return QUALITY_TEST_TABLE
    return available_tables[0] if available_tables else ""


def data_quality_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Run deterministic Pandas data-quality analysis on the selected table."""
    db_path = state.get("db_path", str(DB_PATH))
    question = state["question"]
    explicit_table = state.get("target_table", "")

    nodes = list(state.get("workflow_nodes", []))
    nodes.append("pandas_analysis")
    tools = list(state.get("tool_calls", []))

    available_tables = list_tables(db_path=db_path, include_quality_test=True, include_internal=False)
    target = _pick_target_table(question, available_tables, explicit_table=explicit_table)

    if not target:
        return {
            **state,
            "sql_validation_status": "not_applicable",
            "query_execution_status": "not_applicable",
            "error_message": "No tables found in the database to profile.",
            "execution_status": "failed",
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    report = analyze_table_quality(target, db_path=db_path)
    tools.append("profiling_tool.analyze_table_quality")

    report_df = quality_report_to_dataframe(report)
    rows = report_df.to_dict(orient="records")
    cols = list(report_df.columns)

    limitations = list(state.get("limitations", []))
    if target == QUALITY_TEST_TABLE:
        limitations.append(
            f"Profiled the separate '{QUALITY_TEST_TABLE}' dataset designed for data-quality testing; the 6 core synthetic tables remain clean."
        )

    return {
        **state,
        "tables_inspected": [target],
        "generated_sql": "",
        "sql_validation_status": "not_applicable",
        "query_execution_status": "not_applicable",
        "result_columns": cols,
        "result_rows": rows,
        "row_count": len(rows),
        "truncated": False,
        "quality_report": report.model_dump(),
        "limitations": limitations,
        "execution_status": "success",
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }
