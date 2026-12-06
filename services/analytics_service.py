"""SQL-backed business analytics service for the interactive Overview Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import DB_PATH
from database import ro_session


def get_filter_options(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Fetch distinct filter dimensions directly from SQLite."""
    with ro_session(db_path) as conn:
        date_row = conn.execute(
            "SELECT MIN(order_date) AS min_d, MAX(order_date) AS max_d FROM orders;"
        ).fetchone()
        categories = [
            r["category"]
            for r in conn.execute("SELECT DISTINCT category FROM products ORDER BY category;").fetchall()
        ]
        statuses = [
            r["order_status"]
            for r in conn.execute("SELECT DISTINCT order_status FROM orders ORDER BY order_status;").fetchall()
        ]
        cities = [
            r["city"]
            for r in conn.execute("SELECT DISTINCT city FROM customers ORDER BY city;").fetchall()
        ]

    return {
        "min_date": date_row["min_d"] if date_row and date_row["min_d"] else "2024-01-01",
        "max_date": date_row["max_d"] if date_row and date_row["max_d"] else "2025-12-31",
        "categories": categories,
        "statuses": statuses,
        "cities": cities,
    }


def _build_where_clause(
    start_date: str | None,
    end_date: str | None,
    categories: list[str] | None,
    statuses: list[str] | None,
    cities: list[str] | None,
    include_category_join: bool = False,
) -> tuple[str, list[Any]]:
    """Construct parameterized SQL WHERE conditions from active dashboard filters."""
    clauses: list[str] = []
    params: list[Any] = []

    if start_date:
        clauses.append("o.order_date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("o.order_date <= ?")
        params.append(end_date)
    if statuses:
        placeholders = ", ".join(["?"] * len(statuses))
        clauses.append(f"o.order_status IN ({placeholders})")
        params.extend(statuses)
    if cities:
        placeholders = ", ".join(["?"] * len(cities))
        clauses.append(f"c.city IN ({placeholders})")
        params.extend(cities)
    if include_category_join and categories:
        placeholders = ", ".join(["?"] * len(categories))
        clauses.append(f"p.category IN ({placeholders})")
        params.extend(categories)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def get_dashboard_kpis(
    start_date: str | None = None,
    end_date: str | None = None,
    categories: list[str] | None = None,
    statuses: list[str] | None = None,
    cities: list[str] | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Compute core e-commerce KPIs from actual SQL queries honoring active filters."""
    where_items, params_items = _build_where_clause(
        start_date, end_date, categories, statuses, cities, include_category_join=True
    )
    rev_extra = (
        " AND o.order_status != 'cancelled'"
        if not statuses
        else ""
    )
    where_rev = (
        f"{where_items}{rev_extra}"
        if where_items
        else ("WHERE o.order_status != 'cancelled'" if not statuses else "")
    )

    with ro_session(db_path) as conn:
        # Order & revenue metrics (item-level joined cleanly without payment fan-out)
        item_sql = f"""
            SELECT
                COUNT(DISTINCT o.order_id) AS matching_orders,
                COUNT(DISTINCT o.customer_id) AS active_customers,
                COALESCE(SUM(CASE WHEN o.order_status != 'cancelled' THEN oi.quantity * oi.unit_price ELSE 0 END), 0.0) AS total_revenue,
                COUNT(DISTINCT CASE WHEN o.order_status != 'cancelled' THEN o.order_id END) AS revenue_orders,
                COALESCE(SUM(oi.quantity), 0) AS units_sold
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            {where_items};
        """
        row = conn.execute(item_sql, params_items).fetchone()

        # Total payment value computed separately via filtered distinct order_ids to prevent double counting
        pay_sql = f"""
            WITH filtered_orders AS (
                SELECT DISTINCT o.order_id
                FROM orders o
                JOIN customers c ON o.customer_id = c.customer_id
                JOIN order_items oi ON o.order_id = oi.order_id
                JOIN products p ON oi.product_id = p.product_id
                {where_rev}
            )
            SELECT COALESCE(SUM(pay.payment_value), 0.0) AS total_payment_value
            FROM payments pay
            JOIN filtered_orders fo ON pay.order_id = fo.order_id;
        """
        pay_row = conn.execute(pay_sql, params_items).fetchone()

        total_customers = int(conn.execute("SELECT COUNT(*) AS cnt FROM customers;").fetchone()["cnt"])
        total_products = int(conn.execute("SELECT COUNT(*) AS cnt FROM products;").fetchone()["cnt"])
        total_sellers = int(conn.execute("SELECT COUNT(*) AS cnt FROM sellers;").fetchone()["cnt"])

    matching_orders = int(row["matching_orders"] or 0)
    revenue_orders = int(row["revenue_orders"] or 0)
    total_revenue = round(float(row["total_revenue"] or 0.0), 2)
    avg_order_value = round(total_revenue / revenue_orders, 2) if revenue_orders > 0 else 0.0
    total_payment_value = round(float(pay_row["total_payment_value"] or 0.0), 2)

    return {
        "total_orders": matching_orders,
        "total_revenue": total_revenue,
        "total_customers": total_customers,
        "active_customers": int(row["active_customers"] or 0),
        "total_products": total_products,
        "total_sellers": total_sellers,
        "avg_order_value": avg_order_value,
        "total_payment_value": total_payment_value,
        "units_sold": int(row["units_sold"] or 0),
    }


def get_dashboard_charts_data(
    start_date: str | None = None,
    end_date: str | None = None,
    categories: list[str] | None = None,
    statuses: list[str] | None = None,
    cities: list[str] | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, pd.DataFrame]:
    """Fetch filtered DataFrames for all Overview Dashboard charts via SQL."""
    where_sql, params = _build_where_clause(
        start_date, end_date, categories, statuses, cities, include_category_join=True
    )
    non_cancelled_cond = "o.order_status != 'cancelled'"
    rev_where = f"{where_sql} AND {non_cancelled_cond}" if where_sql else f"WHERE {non_cancelled_cond}"

    with ro_session(db_path) as conn:
        monthly_df = pd.read_sql_query(
            f"""
            SELECT
                strftime('%Y-%m', o.order_date) AS month,
                ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue,
                COUNT(DISTINCT o.order_id) AS orders
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            {rev_where}
            GROUP BY strftime('%Y-%m', o.order_date)
            ORDER BY month;
            """,
            conn,
            params=params,
        )

        category_df = pd.read_sql_query(
            f"""
            SELECT
                p.category,
                ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue,
                SUM(oi.quantity) AS units_sold
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            {rev_where}
            GROUP BY p.category
            ORDER BY revenue DESC;
            """,
            conn,
            params=params,
        )

        top_products_df = pd.read_sql_query(
            f"""
            SELECT
                p.product_name,
                p.category,
                ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue,
                SUM(oi.quantity) AS units_sold
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            {rev_where}
            GROUP BY p.product_id, p.product_name, p.category
            ORDER BY revenue DESC
            LIMIT 10;
            """,
            conn,
            params=params,
        )

        city_df = pd.read_sql_query(
            f"""
            SELECT
                c.city,
                COUNT(DISTINCT c.customer_id) AS customers,
                COUNT(DISTINCT o.order_id) AS orders,
                ROUND(SUM(CASE WHEN o.order_status != 'cancelled' THEN oi.quantity * oi.unit_price ELSE 0 END), 2) AS revenue
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            {where_sql}
            GROUP BY c.city
            ORDER BY revenue DESC;
            """,
            conn,
            params=params,
        )

        status_df = pd.read_sql_query(
            f"""
            SELECT
                o.order_status,
                COUNT(DISTINCT o.order_id) AS order_count
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            {where_sql}
            GROUP BY o.order_status
            ORDER BY order_count DESC;
            """,
            conn,
            params=params,
        )

    return {
        "monthly_revenue": monthly_df,
        "category_revenue": category_df,
        "top_products": top_products_df,
        "city_distribution": city_df,
        "status_distribution": status_df,
    }
