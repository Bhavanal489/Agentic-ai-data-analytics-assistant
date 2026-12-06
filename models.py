"""Pydantic models and typed data structures shared across the application."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ColumnSchema(BaseModel):
    """Metadata describing a single database column."""

    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    default_value: str | None = None


class ForeignKeySchema(BaseModel):
    """Metadata describing a foreign-key relationship."""

    from_column: str
    to_table: str
    to_column: str


class TableSchema(BaseModel):
    """Metadata describing a database table."""

    table_name: str
    row_count: int = 0
    source_type: str = "synthetic"
    description: str = ""
    columns: list[ColumnSchema] = Field(default_factory=list)
    foreign_keys: list[ForeignKeySchema] = Field(default_factory=list)


class SQLValidationResult(BaseModel):
    """Result of SQLGlot AST parsing and safety validation."""

    is_valid: bool
    normalized_sql: str = ""
    statement_type: str = ""
    referenced_tables: list[str] = Field(default_factory=list)
    error_message: str = ""
    limit_applied: bool = False


class SQLExecutionResult(BaseModel):
    """Result of executing a validated read-only SQL query."""

    success: bool
    sql: str = ""
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    duration_ms: float = 0.0
    error_message: str = ""


class ColumnQualityReport(BaseModel):
    """Data-quality summary for a single column."""

    column_name: str
    inferred_dtype: str
    non_null_count: int
    missing_count: int
    completeness_pct: float
    unique_count: int
    invalid_numeric_count: int = 0
    negative_value_count: int = 0
    outlier_count: int = 0
    inconsistent_type_count: int = 0
    sample_issues: list[str] = Field(default_factory=list)


class DatasetQualityReport(BaseModel):
    """Complete data-quality report for a table or DataFrame."""

    dataset_name: str
    total_rows: int
    total_columns: int
    duplicate_rows: int
    overall_completeness_pct: float
    total_missing_cells: int
    total_invalid_values: int
    total_outliers: int
    columns: list[ColumnQualityReport] = Field(default_factory=list)
    summary_notes: list[str] = Field(default_factory=list)


class ChartSpec(BaseModel):
    """Specification for an interactive Plotly chart."""

    chart_type: Literal["bar", "line", "pie", "scatter", "none"] = "none"
    title: str = ""
    x_col: str | None = None
    y_col: str | None = None
    color_col: str | None = None
    rationale: str = ""


class AssistantResponse(BaseModel):
    """Structured final output returned by the LangGraph workflow."""

    question: str
    mode: Literal["live_ai", "demo_mode"]
    selected_agent: str
    intent: str
    execution_status: Literal["success", "failed", "partial"]
    tables_inspected: list[str] = Field(default_factory=list)
    generated_sql: str = ""
    sql_validation_status: str = "not_applicable"
    sql_validation_error: str = ""
    query_execution_status: str = "not_applicable"
    result_columns: list[str] = Field(default_factory=list)
    result_rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    analysis_summary: dict[str, Any] = Field(default_factory=dict)
    chart_spec: ChartSpec = Field(default_factory=ChartSpec)
    explanation: str = ""
    limitations: list[str] = Field(default_factory=list)
    workflow_nodes: list[str] = Field(default_factory=list)
    tool_calls: list[str] = Field(default_factory=list)
    retry_count: int = 0
    error_message: str = ""
    duration_ms: float = 0.0
    quality_report: dict[str, Any] | None = None
