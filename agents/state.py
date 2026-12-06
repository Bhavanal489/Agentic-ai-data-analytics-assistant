"""Shared LangGraph state schema for the multi-agent analytics workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class AnalyticsAgentState(TypedDict, total=False):
    """Shared state passed between LangGraph nodes."""

    # Input configuration
    question: str
    db_path: str
    mode: str  # "live_ai" or "demo_mode"
    api_key: str
    model_name: str
    target_table: str

    # Routing & schema context
    intent: str  # "sql_analytics" or "data_quality"
    selected_agent: str
    tables_inspected: list[str]
    schema_context: str
    doc_context: str

    # SQL generation, validation & execution
    generated_sql: str
    sql_validation_status: str  # "valid", "invalid", "not_applicable"
    sql_validation_error: str
    query_execution_status: str  # "success", "failed", "not_applicable"
    result_columns: list[str]
    result_rows: list[dict[str, Any]]
    row_count: int
    truncated: bool

    # Data quality & analytics outputs
    quality_report: dict[str, Any] | None
    analysis_summary: dict[str, Any]
    chart_spec: dict[str, Any]
    explanation: str
    limitations: list[str]

    # Observability & retry control
    workflow_nodes: list[str]
    tool_calls: list[str]
    retry_count: int
    max_retries: int
    error_message: str
    execution_status: str  # "success", "failed", "partial"
    start_time: float
    duration_ms: float
    final_response: dict[str, Any]
