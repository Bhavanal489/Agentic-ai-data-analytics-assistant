"""Tests for SQLGlot AST parsing and read-only SQL security enforcement."""

from __future__ import annotations

import pytest

from tools.sql_validator import validate_sql


@pytest.mark.parametrize(
    "safe_sql",
    [
        "SELECT COUNT(*) FROM orders;",
        "SELECT p.category, SUM(oi.quantity * oi.unit_price) AS rev FROM order_items oi JOIN products p ON oi.product_id = p.product_id GROUP BY p.category",
        "WITH cte AS (SELECT order_id, customer_id FROM orders WHERE order_status != 'cancelled') SELECT COUNT(*) FROM cte",
        "SELECT city FROM customers UNION SELECT city FROM sellers",
        "SELECT * FROM orders WHERE order_status != 'delete' LIMIT 10",
    ],
)
def test_valid_readonly_queries_pass(safe_sql: str):
    res = validate_sql(safe_sql, allowed_tables={"orders", "order_items", "products", "customers", "sellers"})
    assert res.is_valid, f"Expected valid SQL, got error: {res.error_message}"
    assert "LIMIT" in res.normalized_sql.upper()


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "INSERT INTO customers VALUES ('1', 'A', 'B', 'C', '2025-01-01');",
        "UPDATE orders SET order_status = 'cancelled';",
        "DELETE FROM orders WHERE order_id = 'ORD_00001';",
        "DROP TABLE orders;",
        "ALTER TABLE customers ADD COLUMN age INT;",
        "CREATE TABLE malicious (id INT);",
        "ATTACH DATABASE 'evil.db' AS evil;",
        "DETACH DATABASE evil;",
        "PRAGMA table_info(orders);",
        "PRAGMA query_only = OFF;",
        "SELECT * FROM orders; DROP TABLE orders;",
        "SELECT * FROM sqlite_master;",
        "SELECT * FROM _app_query_history;",
        "",
        "SELEC * FORM orders;",
    ],
)
def test_unsafe_or_invalid_queries_rejected(unsafe_sql: str):
    res = validate_sql(unsafe_sql)
    assert not res.is_valid, f"Unsafe SQL unexpectedly passed: {unsafe_sql}"
    assert res.error_message
