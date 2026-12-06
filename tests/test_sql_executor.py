"""Tests for strictly read-only SQLite execution, row caps, and error handling."""

from __future__ import annotations

import sqlite3
import pytest

from database import get_ro_connection
from tools.sql_executor import execute_readonly_sql


def test_execute_valid_query(test_env):
    res = execute_readonly_sql("SELECT COUNT(*) AS cnt FROM orders;", db_path=test_env["db_path"])
    assert res.success
    assert res.row_count == 1
    assert res.rows[0]["cnt"] >= 1000


def test_execute_blocks_write_statements(test_env):
    res = execute_readonly_sql("DELETE FROM orders;", db_path=test_env["db_path"])
    assert not res.success
    assert res.error_message


def test_execute_missing_table(test_env):
    res = execute_readonly_sql("SELECT * FROM non_existent_table;", db_path=test_env["db_path"])
    assert not res.success
    assert "non_existent_table" in res.error_message.lower()


def test_execute_empty_result(test_env):
    res = execute_readonly_sql(
        "SELECT * FROM orders WHERE order_id = 'NO_SUCH_ORDER';",
        db_path=test_env["db_path"],
    )
    assert res.success
    assert res.row_count == 0


def test_execute_row_limit_truncation(test_env):
    res = execute_readonly_sql(
        "SELECT order_id FROM orders;",
        db_path=test_env["db_path"],
        max_rows=25,
    )
    assert res.success
    assert res.row_count == 25
    assert res.truncated


def test_sqlite_ro_connection_blocks_writes_even_without_validator(test_env):
    conn = get_ro_connection(test_env["db_path"])
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM orders;")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DROP TABLE customers;")
    finally:
        conn.close()
