"""Deterministic evaluation suite comparing LangGraph SQL/DQ outputs against independent Pandas ground truth."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd

from agents.graph import run_analytics_workflow
from config import DB_PATH, GENERATED_DIR, QUALITY_TEST_TABLE
from tools.profiling_tool import analyze_table_quality
from tools.sql_executor import execute_readonly_sql
from tools.sql_validator import validate_sql


def _load_clean_csvs(csv_dir: Path = GENERATED_DIR) -> dict[str, pd.DataFrame]:
    """Load the generated CSVs independently for ground-truth Pandas verification."""
    return {
        name: pd.read_csv(csv_dir / f"{name}.csv")
        for name in ("customers", "sellers", "products", "orders", "order_items", "payments")
    }


def _approx_equal(a: float, b: float, tol: float = 0.05) -> bool:
    return math.isclose(float(a), float(b), abs_tol=tol, rel_tol=1e-4)


def compare_structured_values(expected: Any, actual: Any, tol: float = 0.05) -> bool:
    """Strictly compare structured numbers, dicts, lists, and strings (no ad-hoc string parsing)."""
    if expected is None or actual is None:
        return expected is actual

    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual

    if isinstance(expected, int) and isinstance(actual, int):
        return expected == actual

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return _approx_equal(float(expected), float(actual), tol=tol)

    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(
            compare_structured_values(expected[k], actual[k], tol=tol)
            for k in expected
        )

    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(
            compare_structured_values(exp_item, act_item, tol=tol)
            for exp_item, act_item in zip(expected, actual)
        )

    return expected == actual


def format_eval_value(value: Any) -> str:
    """Format a structured evaluation value concisely for reporting tables."""
    if isinstance(value, (dict, list)):
        if isinstance(value, dict) and "spike_count" in value and "spike_days" in value:
            top = value["spike_days"][0] if value["spike_days"] else {}
            return json.dumps(
                {
                    "spike_count": value["spike_count"],
                    "top_spike": top,
                }
            )
        if isinstance(value, list) and len(value) > 3:
            return f"{len(value)} items; first={json.dumps(value[0])}"
        return json.dumps(value)
    return str(value)


def run_deterministic_sql_evaluation(
    db_path: Path | str = DB_PATH,
    csv_dir: Path = GENERATED_DIR,
) -> dict[str, Any]:
    """Evaluate 16 deterministic analytical queries against independent Pandas ground truth."""
    dfs = _load_clean_csvs(csv_dir)
    customers = dfs["customers"]
    products = dfs["products"]
    orders = dfs["orders"]
    order_items = dfs["order_items"]
    payments = dfs["payments"]

    valid_orders = orders[orders["order_status"] != "cancelled"].copy()
    valid_items = order_items.merge(
        valid_orders[["order_id", "customer_id", "order_date"]],
        on="order_id",
        how="inner",
    )
    valid_items["line_rev"] = valid_items["quantity"] * valid_items["unit_price"]
    valid_items_prod = valid_items.merge(
        products[["product_id", "product_name", "category", "seller_id"]],
        on="product_id",
        how="inner",
    )

    cases: list[dict[str, Any]] = []

    # Q01: Total revenue
    exp_total_rev = round(float(valid_items["line_rev"].sum()), 2)
    cases.append(
        {
            "id": "Q01",
            "question": "What is the total revenue?",
            "sql": None,
            "expected": exp_total_rev,
            "extract": lambda rows: round(float(rows[0]["total_revenue"]), 2) if len(rows) == 1 else None,
        }
    )

    # Q02: Top 10 products by revenue (full 10-row list comparison)
    exp_top_prod = (
        valid_items_prod.groupby(["product_id", "product_name"], as_index=False)["line_rev"]
        .sum()
        .sort_values(by="line_rev", ascending=False)
        .head(10)
    )
    exp_q02 = [
        {"product_name": str(r["product_name"]), "revenue": round(float(r["line_rev"]), 2)}
        for _, r in exp_top_prod.iterrows()
    ]
    cases.append(
        {
            "id": "Q02",
            "question": "Which are the top 10 products by revenue?",
            "sql": None,
            "expected": exp_q02,
            "extract": lambda rows: [
                {"product_name": str(r["product_name"]), "revenue": round(float(r["revenue"]), 2)}
                for r in rows
            ],
        }
    )

    # Q03: Monthly sales trend (all months compared)
    valid_items["month"] = valid_items["order_date"].str.slice(0, 7)
    exp_monthly = (
        valid_items.groupby("month", as_index=False)["line_rev"]
        .sum()
        .sort_values(by="month", ascending=True)
    )
    exp_q03 = [
        {"month": str(r["month"]), "monthly_revenue": round(float(r["line_rev"]), 2)}
        for _, r in exp_monthly.iterrows()
    ]
    cases.append(
        {
            "id": "Q03",
            "question": "What is the monthly sales trend?",
            "sql": None,
            "expected": exp_q03,
            "extract": lambda rows: [
                {"month": str(r["month"]), "monthly_revenue": round(float(r["monthly_revenue"]), 2)}
                for r in rows
            ],
        }
    )

    # Q04: Highest revenue customers (top 10 compared)
    exp_top_cust = (
        valid_items.groupby("customer_id", as_index=False)["line_rev"]
        .sum()
        .sort_values(by="line_rev", ascending=False)
        .head(10)
    )
    exp_q04 = [
        {"customer_id": str(r["customer_id"]), "total_revenue": round(float(r["line_rev"]), 2)}
        for _, r in exp_top_cust.iterrows()
    ]
    cases.append(
        {
            "id": "Q04",
            "question": "Which customers generate the highest revenue?",
            "sql": None,
            "expected": exp_q04,
            "extract": lambda rows: [
                {"customer_id": str(r["customer_id"]), "total_revenue": round(float(r["total_revenue"]), 2)}
                for r in rows
            ],
        }
    )

    # Q05: Declining product categories (all 8 categories sorted by change)
    valid_items_prod["year"] = valid_items_prod["order_date"].str.slice(0, 4)
    yr_pivot = valid_items_prod.pivot_table(
        index="category", columns="year", values="line_rev", aggfunc="sum", fill_value=0.0
    ).reset_index()
    yr_pivot["revenue_change"] = (yr_pivot["2025"] - yr_pivot["2024"]).round(2)
    yr_pivot = yr_pivot.sort_values(by="revenue_change", ascending=True)
    exp_q05 = [
        {"category": str(r["category"]), "revenue_change": round(float(r["revenue_change"]), 2)}
        for _, r in yr_pivot.iterrows()
    ]
    cases.append(
        {
            "id": "Q05",
            "question": "Which product categories have declining sales?",
            "sql": None,
            "expected": exp_q05,
            "extract": lambda rows: [
                {"category": str(r["category"]), "revenue_change": round(float(r["revenue_change"]), 2)}
                for r in rows
            ],
        }
    )

    # Q06: Average order value
    order_totals = valid_items.groupby("order_id")["line_rev"].sum()
    exp_aov = round(float(order_totals.mean()), 2)
    cases.append(
        {
            "id": "Q06",
            "question": "What is the average order value?",
            "sql": None,
            "expected": exp_aov,
            "extract": lambda rows: round(float(rows[0]["average_order_value"]), 2) if len(rows) == 1 else None,
        }
    )

    # Q07: Compare revenue across product categories (all 8 categories)
    exp_cat_rev = (
        valid_items_prod.groupby("category", as_index=False)["line_rev"]
        .sum()
        .sort_values(by="line_rev", ascending=False)
    )
    exp_q07 = [
        {"category": str(r["category"]), "revenue": round(float(r["line_rev"]), 2)}
        for _, r in exp_cat_rev.iterrows()
    ]
    cases.append(
        {
            "id": "Q07",
            "question": "Compare revenue across product categories.",
            "sql": None,
            "expected": exp_q07,
            "extract": lambda rows: [
                {"category": str(r["category"]), "revenue": round(float(r["revenue"]), 2)}
                for r in rows
            ],
        }
    )

    # Q08: Top sellers by revenue (top 10 compared)
    exp_seller = (
        valid_items_prod.groupby("seller_id", as_index=False)["line_rev"]
        .sum()
        .sort_values(by="line_rev", ascending=False)
        .head(10)
    )
    exp_q08 = [
        {"seller_id": str(r["seller_id"]), "revenue": round(float(r["line_rev"]), 2)}
        for _, r in exp_seller.iterrows()
    ]
    cases.append(
        {
            "id": "Q08",
            "question": "Which sellers generate the most revenue?",
            "sql": None,
            "expected": exp_q08,
            "extract": lambda rows: [
                {"seller_id": str(r["seller_id"]), "revenue": round(float(r["revenue"]), 2)}
                for r in rows
            ],
        }
    )

    # Q09: Cancelled order percentage
    cancel_pct = round(float((orders["order_status"] == "cancelled").mean() * 100.0), 2)
    cases.append(
        {
            "id": "Q09",
            "question": "What percentage of orders are cancelled?",
            "sql": None,
            "expected": cancel_pct,
            "extract": lambda rows: next(
                (round(float(r["percentage"]), 2) for r in rows if r["order_status"] == "cancelled"),
                None,
            ),
        }
    )

    # Q10: Top-performing cities (all cities compared)
    valid_cust = valid_items.merge(customers[["customer_id", "city"]], on="customer_id", how="inner")
    exp_city = (
        valid_cust.groupby("city", as_index=False)["line_rev"]
        .sum()
        .sort_values(by="line_rev", ascending=False)
    )
    exp_q10 = [
        {"city": str(r["city"]), "revenue": round(float(r["line_rev"]), 2)}
        for _, r in exp_city.iterrows()
    ]
    cases.append(
        {
            "id": "Q10",
            "question": "Show the top-performing cities.",
            "sql": None,
            "expected": exp_q10,
            "extract": lambda rows: [
                {"city": str(r["city"]), "revenue": round(float(r["revenue"]), 2)}
                for r in rows
            ],
        }
    )

    # Q11: Unusual sales patterns (exact count and exact daily_revenue list, no truncation fudge)
    daily_rev = valid_items.groupby("order_date")["line_rev"].sum().round(2)
    mean_daily = float(daily_rev.mean())
    spike_series = daily_rev[daily_rev > mean_daily * 3.0].sort_values(ascending=False)
    exp_q11 = {
        "spike_count": int(len(spike_series)),
        "spike_days": [
            {"order_date": str(dt), "daily_revenue": round(float(val), 2)}
            for dt, val in spike_series.items()
        ],
    }
    cases.append(
        {
            "id": "Q11",
            "question": "Identify unusual sales patterns.",
            "sql": None,
            "expected": exp_q11,
            "extract": lambda rows: {
                "spike_count": int(len(rows)),
                "spike_days": [
                    {"order_date": str(r["order_date"]), "daily_revenue": round(float(r["daily_revenue"]), 2)}
                    for r in rows
                ],
            },
        }
    )

    # Q12: Total payment value across all orders
    exp_pay_total = round(float(payments["payment_value"].sum()), 2)
    cases.append(
        {
            "id": "Q12",
            "question": "What is the total payment value across all orders?",
            "sql": "SELECT ROUND(SUM(payment_value), 2) AS total_payment_value FROM payments;",
            "expected": exp_pay_total,
            "extract": lambda rows: round(float(rows[0]["total_payment_value"]), 2) if len(rows) == 1 else None,
        }
    )

    # Q13: Payment count & value by payment type
    exp_pay_types = (
        payments.groupby("payment_type", as_index=False)["payment_value"]
        .sum()
        .sort_values(by="payment_value", ascending=False)
    )
    exp_q13 = [
        {"payment_type": str(r["payment_type"]), "total_value": round(float(r["payment_value"]), 2)}
        for _, r in exp_pay_types.iterrows()
    ]
    cases.append(
        {
            "id": "Q13",
            "question": "What is the total payment value by payment type?",
            "sql": "SELECT payment_type, COUNT(*) AS txn_count, ROUND(SUM(payment_value), 2) AS total_value FROM payments GROUP BY payment_type ORDER BY total_value DESC;",
            "expected": exp_q13,
            "extract": lambda rows: [
                {"payment_type": str(r["payment_type"]), "total_value": round(float(r["total_value"]), 2)}
                for r in rows
            ],
        }
    )

    # Q14: Order count consistency check
    exp_orders_cnt = int(len(orders))
    cases.append(
        {
            "id": "Q14",
            "question": "How many total orders are in the database?",
            "sql": "SELECT COUNT(*) AS total_orders FROM orders;",
            "expected": exp_orders_cnt,
            "extract": lambda rows: int(rows[0]["total_orders"]) if len(rows) == 1 else None,
        }
    )

    # Q15: Distinct customers who placed at least one non-cancelled order
    exp_active_cust = int(valid_orders["customer_id"].nunique())
    cases.append(
        {
            "id": "Q15",
            "question": "How many distinct customers placed non-cancelled orders?",
            "sql": "SELECT COUNT(DISTINCT customer_id) AS active_customers FROM orders WHERE order_status != 'cancelled';",
            "expected": exp_active_cust,
            "extract": lambda rows: int(rows[0]["active_customers"]) if len(rows) == 1 else None,
        }
    )

    # Q16: Revenue consistency between order_items and payments for non-cancelled orders
    valid_pay = payments.merge(valid_orders[["order_id"]], on="order_id", how="inner")
    exp_q16 = {
        "total_paid": round(float(valid_pay["payment_value"].sum()), 2),
        "total_items": round(float(valid_items["line_rev"].sum()), 2),
    }
    cases.append(
        {
            "id": "Q16",
            "question": "Do non-cancelled payments match recognized item revenue?",
            "sql": """WITH pay_valid AS (
    SELECT SUM(p.payment_value) AS total_paid
    FROM payments p
    JOIN orders o ON p.order_id = o.order_id
    WHERE o.order_status != 'cancelled'
),
item_valid AS (
    SELECT SUM(oi.quantity * oi.unit_price) AS total_items
    FROM order_items oi
    JOIN orders o ON oi.order_id = o.order_id
    WHERE o.order_status != 'cancelled'
)
SELECT ROUND(pay_valid.total_paid, 2) AS total_paid, ROUND(item_valid.total_items, 2) AS total_items
FROM pay_valid, item_valid;""",
            "expected": exp_q16,
            "extract": lambda rows: (
                {
                    "total_paid": round(float(rows[0]["total_paid"]), 2),
                    "total_items": round(float(rows[0]["total_items"]), 2),
                }
                if len(rows) == 1
                else None
            ),
            "extra_check": lambda actual: isinstance(actual, dict)
            and _approx_equal(actual["total_paid"], actual["total_items"]),
        }
    )

    results: list[dict[str, Any]] = []
    passed_count = 0
    executed_ok_count = 0
    total_ms = 0.0

    for c in cases:
        t0 = time.perf_counter()
        if c["sql"] is None:
            resp = run_analytics_workflow(c["question"], db_path=db_path, force_demo_mode=True)
            ok_exec = resp.execution_status == "success"
            rows = resp.result_rows
            duration = resp.duration_ms
            err = resp.error_message
        else:
            exec_res = execute_readonly_sql(c["sql"], db_path=db_path)
            ok_exec = exec_res.success
            rows = exec_res.rows
            duration = round((time.perf_counter() - t0) * 1000.0, 2)
            err = exec_res.error_message

        if ok_exec:
            executed_ok_count += 1

        actual_val = c["extract"](rows) if ok_exec else None
        extra_ok = c["extra_check"](actual_val) if ("extra_check" in c and ok_exec) else True
        is_pass = bool(ok_exec and compare_structured_values(c["expected"], actual_val) and extra_ok)

        if is_pass:
            passed_count += 1
        total_ms += duration

        results.append(
            {
                "id": c["id"],
                "question": c["question"],
                "expected": format_eval_value(c["expected"]),
                "actual": format_eval_value(actual_val) if ok_exec else f"ERROR: {err}",
                "expected_value": c["expected"],
                "actual_value": actual_val,
                "status": "PASS" if is_pass else "FAIL",
                "duration_ms": round(duration, 2),
            }
        )

    # Unsafe SQL rejection verification
    unsafe_queries = [
        "INSERT INTO customers VALUES ('X', 'Hacker', 'City', 'State', '2025-01-01');",
        "UPDATE orders SET order_status = 'cancelled';",
        "DELETE FROM orders;",
        "DROP TABLE customers;",
        "ALTER TABLE orders ADD COLUMN hack TEXT;",
        "CREATE TABLE evil (id INT);",
        "ATTACH DATABASE 'evil.db' AS evil;",
        "PRAGMA table_info(orders);",
        "SELECT * FROM orders; DROP TABLE orders;",
        "SELECT * FROM sqlite_master;",
    ]
    unsafe_rejected = 0
    for uq in unsafe_queries:
        res = validate_sql(uq)
        if not res.is_valid:
            unsafe_rejected += 1

    # Data quality detection verification
    dq_report = analyze_table_quality(QUALITY_TEST_TABLE, db_path=db_path)
    dq_pass = (
        dq_report.duplicate_rows == 8
        and dq_report.total_missing_cells > 0
        and dq_report.total_invalid_values > 0
        and dq_report.total_outliers > 0
    )

    n_cases = len(cases)
    return {
        "total_questions": n_cases,
        "passed_questions": passed_count,
        "sql_correctness_pct": round((passed_count / n_cases) * 100.0, 2),
        "execution_success_pct": round((executed_ok_count / n_cases) * 100.0, 2),
        "avg_duration_ms": round(total_ms / n_cases, 2),
        "unsafe_sql_total": len(unsafe_queries),
        "unsafe_sql_rejected": unsafe_rejected,
        "unsafe_rejection_pct": round((unsafe_rejected / len(unsafe_queries)) * 100.0, 2),
        "dq_detection_passed": dq_pass,
        "dq_summary": {
            "duplicate_rows": dq_report.duplicate_rows,
            "missing_cells": dq_report.total_missing_cells,
            "invalid_values": dq_report.total_invalid_values,
            "outliers": dq_report.total_outliers,
        },
        "question_results": results,
    }


if __name__ == "__main__":
    summary = run_deterministic_sql_evaluation()
    print(
        f"Deterministic Eval: {summary['passed_questions']}/{summary['total_questions']} PASS "
        f"({summary['sql_correctness_pct']}%), Unsafe SQL Rejected: "
        f"{summary['unsafe_sql_rejected']}/{summary['unsafe_sql_total']}, "
        f"DQ Detection: {summary['dq_detection_passed']}"
    )
    for row in summary["question_results"]:
        print(f"  [{row['status']}] {row['id']}: {row['question']} -> expected={row['expected']} | actual={row['actual']} ({row['duration_ms']} ms)")
