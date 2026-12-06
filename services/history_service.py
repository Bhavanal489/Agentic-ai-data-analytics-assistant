"""SQLite persistence for query history and LangGraph agent execution logs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import DB_PATH, INTERNAL_TABLE_PREFIX
from database import ro_session, rw_session
from models import AssistantResponse


def record_assistant_execution(
    response: AssistantResponse,
    db_path: Path | str = DB_PATH,
) -> None:
    """Persist query history and structured agent execution trace to SQLite (no secrets)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    preview_json = json.dumps(response.result_rows[:10], default=str)
    nodes_json = json.dumps(response.workflow_nodes)
    tools_json = json.dumps(response.tool_calls)

    with rw_session(db_path) as conn:
        conn.execute(
            f"""
            INSERT INTO {INTERNAL_TABLE_PREFIX}query_history
                (created_at, question, mode, selected_agent, generated_sql, execution_status, row_count, result_preview_json, explanation, error_message, duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                now_iso,
                response.question,
                response.mode,
                response.selected_agent,
                response.generated_sql,
                response.execution_status,
                int(response.row_count),
                preview_json,
                response.explanation,
                response.error_message,
                float(response.duration_ms),
            ),
        )

        conn.execute(
            f"""
            INSERT INTO {INTERNAL_TABLE_PREFIX}agent_logs
                (created_at, question, mode, selected_agent, intent, workflow_nodes_json, tool_calls_json, execution_status, retry_count, error_message, duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                now_iso,
                response.question,
                response.mode,
                response.selected_agent,
                response.intent,
                nodes_json,
                tools_json,
                response.execution_status,
                int(response.retry_count),
                response.error_message,
                float(response.duration_ms),
            ),
        )


def fetch_query_history(limit: int = 200, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return recent query history records ordered newest first."""
    with ro_session(db_path) as conn:
        return pd.read_sql_query(
            f"""
            SELECT
                id, created_at, question, mode, selected_agent,
                generated_sql, execution_status, row_count,
                result_preview_json, explanation, error_message, duration_ms
            FROM {INTERNAL_TABLE_PREFIX}query_history
            ORDER BY id DESC
            LIMIT ?;
            """,
            conn,
            params=[limit],
        )


def fetch_agent_logs(limit: int = 200, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Return recent LangGraph agent execution trace logs ordered newest first."""
    with ro_session(db_path) as conn:
        return pd.read_sql_query(
            f"""
            SELECT
                id, created_at, question, mode, selected_agent, intent,
                workflow_nodes_json, tool_calls_json, execution_status,
                retry_count, error_message, duration_ms
            FROM {INTERNAL_TABLE_PREFIX}agent_logs
            ORDER BY id DESC
            LIMIT ?;
            """,
            conn,
            params=[limit],
        )


def clear_history_and_logs(db_path: Path | str = DB_PATH) -> None:
    """Clear persisted query history and agent execution logs."""
    with rw_session(db_path) as conn:
        conn.execute(f"DELETE FROM {INTERNAL_TABLE_PREFIX}query_history;")
        conn.execute(f"DELETE FROM {INTERNAL_TABLE_PREFIX}agent_logs;")
