"""Strictly read-only SQLite query execution with timeout and row caps."""

from __future__ import annotations

import time
from pathlib import Path

from config import DB_PATH, MAX_QUERY_ROWS, QUERY_TIMEOUT_SECONDS
from database import ro_session
from models import SQLExecutionResult
from tools.schema_tool import list_tables
from tools.sql_validator import validate_sql


def execute_readonly_sql(
    sql: str,
    db_path: Path | str = DB_PATH,
    max_rows: int = MAX_QUERY_ROWS,
    timeout_seconds: int = QUERY_TIMEOUT_SECONDS,
    check_table_existence: bool = True,
    allow_internal_tables: bool = False,
) -> SQLExecutionResult:
    """Validate and safely execute a read-only SQL query against SQLite."""
    allowed_tables: set[str] | None = None
    if check_table_existence:
        try:
            allowed_tables = set(
                list_tables(
                    db_path=db_path,
                    include_quality_test=True,
                    include_internal=allow_internal_tables,
                )
            )
        except Exception as exc:
            return SQLExecutionResult(
                success=False,
                sql=sql,
                error_message=f"Database inspection failed: {exc}",
            )

    validation = validate_sql(
        sql,
        max_rows=max_rows,
        allowed_tables=allowed_tables,
        allow_internal_tables=allow_internal_tables,
    )
    if not validation.is_valid:
        return SQLExecutionResult(
            success=False,
            sql=sql,
            error_message=validation.error_message,
        )

    display_sql = validation.normalized_sql
    # Probe up to max_rows + 1 when the validator injected/clamped LIMIT so truncation is detected accurately
    exec_sql = display_sql
    if validation.limit_applied:
        probe_validation = validate_sql(
            sql,
            max_rows=max_rows + 1,
            allowed_tables=allowed_tables,
            allow_internal_tables=allow_internal_tables,
        )
        if probe_validation.is_valid:
            exec_sql = probe_validation.normalized_sql
    start = time.perf_counter()

    try:
        with ro_session(db_path, timeout_seconds=timeout_seconds) as conn:
            deadline = time.monotonic() + float(timeout_seconds)

            def _progress_check() -> int:
                return 1 if time.monotonic() > deadline else 0

            conn.set_progress_handler(_progress_check, 10000)
            try:
                cursor = conn.execute(exec_sql)
                columns = [desc[0] for desc in (cursor.description or [])]
                fetched = cursor.fetchmany(max_rows + 1)
                truncated = len(fetched) > max_rows
                if truncated:
                    fetched = fetched[:max_rows]
                rows = [dict(zip(columns, tuple(row))) for row in fetched]
            finally:
                conn.set_progress_handler(None, 0)

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return SQLExecutionResult(
            success=True,
            sql=display_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            duration_ms=duration_ms,
        )
    except Exception as exc:
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        msg = str(exc)
        if "interrupted" in msg.lower():
            msg = f"Query exceeded the {timeout_seconds}s execution timeout."
        return SQLExecutionResult(
            success=False,
            sql=display_sql,
            duration_ms=duration_ms,
            error_message=msg,
        )
