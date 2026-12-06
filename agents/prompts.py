"""Prompts and deterministic Demo Mode query catalog."""

from __future__ import annotations

from typing import Any

INTENT_SYSTEM_PROMPT = """You are an intent classifier for a data analytics assistant.
Classify the user's question into exactly one of two intents:
1. "data_quality": Questions about missing values, nulls, duplicate rows, data completeness, invalid/negative values, inconsistent data types, outliers, or data profiling.
2. "sql_analytics": All business analytics, KPIs, revenue, orders, customers, products, sellers, trends, comparisons, rankings, percentages, and pattern/anomaly SQL queries.

Respond with ONLY one word: data_quality or sql_analytics."""

SQL_GENERATION_SYSTEM_PROMPT = """You are an expert SQLite Data Analyst Agent.
Given the SQLite database schema and a user question, generate a SINGLE valid, read-only SQLite SELECT (or WITH ... SELECT) query.

Strict Rules:
1. Return ONLY raw SQLite SQL. No markdown fences, no commentary, no explanations.
2. Generate ONLY a single SELECT or WITH ... SELECT statement. Never write INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH, or DETACH.
3. Only reference tables and columns that exist in the provided schema.
4. For recognized revenue, join `order_items` and `orders` and filter `orders.order_status != 'cancelled'`, computing `SUM(order_items.quantity * order_items.unit_price)`.
5. Avoid double-counting payments: never join `order_items` and `payments` in the same flat aggregation without aggregating each separately in a CTE.
6. Use SQLite date functions such as `strftime('%Y-%m', order_date)` for monthly groupings.
7. Include clear column aliases and `ORDER BY` where helpful. Use `ROUND(..., 2)` for currency values."""

SQL_CORRECTION_SYSTEM_PROMPT = """You are an expert SQLite SQL Debugger.
Your previous SQL query failed validation or execution. Fix the SQL query using the error message and database schema.
Return ONLY the corrected single read-only SQLite SELECT (or WITH ... SELECT) statement, with no markdown fences or commentary."""

EXPLANATION_SYSTEM_PROMPT = """You are a Senior Business Data Analyst explaining query results to a non-technical stakeholder.
Rules:
1. Ground EVERY number, entity name, and trend strictly in the provided query results and summary statistics.
2. Never invent, extrapolate, or fabricate any metric that is not present in the provided data.
3. Keep the explanation concise, structured (2-4 bullet points or short paragraphs), and business-friendly.
4. Briefly mention any relevant caveats or limitations (e.g., cancelled orders excluded from recognized revenue, row limits, or empty results)."""


DEMO_QUERIES: list[dict[str, Any]] = [
    {
        "question": "What is the total revenue?",
        "intent": "sql_analytics",
        "keywords": ["total revenue", "overall revenue", "gross revenue"],
        "sql": """SELECT
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue,
    COUNT(DISTINCT o.order_id) AS non_cancelled_orders,
    SUM(oi.quantity) AS total_units_sold
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.order_status != 'cancelled';""",
    },
    {
        "question": "Which are the top 10 products by revenue?",
        "intent": "sql_analytics",
        "keywords": ["top 10 products", "top products", "best selling products", "highest revenue products"],
        "sql": """SELECT
    p.product_name,
    p.category,
    SUM(oi.quantity) AS units_sold,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
FROM order_items oi
JOIN orders o ON oi.order_id = o.order_id
JOIN products p ON oi.product_id = p.product_id
WHERE o.order_status != 'cancelled'
GROUP BY p.product_id, p.product_name, p.category
ORDER BY revenue DESC
LIMIT 10;""",
    },
    {
        "question": "What is the monthly sales trend?",
        "intent": "sql_analytics",
        "keywords": ["monthly sales", "monthly revenue", "sales trend", "revenue trend", "by month"],
        "sql": """SELECT
    strftime('%Y-%m', o.order_date) AS month,
    COUNT(DISTINCT o.order_id) AS orders,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS monthly_revenue
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.order_status != 'cancelled'
GROUP BY strftime('%Y-%m', o.order_date)
ORDER BY month ASC;""",
    },
    {
        "question": "Which customers generate the highest revenue?",
        "intent": "sql_analytics",
        "keywords": ["top customers", "highest revenue customers", "customers generate", "best customers"],
        "sql": """SELECT
    c.customer_id,
    c.customer_name,
    c.city,
    COUNT(DISTINCT o.order_id) AS order_count,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.order_status != 'cancelled'
GROUP BY c.customer_id, c.customer_name, c.city
ORDER BY total_revenue DESC
LIMIT 10;""",
    },
    {
        "question": "Which product categories have declining sales?",
        "intent": "sql_analytics",
        "keywords": ["declining sales", "declining categories", "decreasing sales", "category decline"],
        "sql": """WITH yearly_category AS (
    SELECT
        p.category,
        ROUND(SUM(CASE WHEN strftime('%Y', o.order_date) = '2024' THEN oi.quantity * oi.unit_price ELSE 0 END), 2) AS revenue_2024,
        ROUND(SUM(CASE WHEN strftime('%Y', o.order_date) = '2025' THEN oi.quantity * oi.unit_price ELSE 0 END), 2) AS revenue_2025
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    JOIN products p ON oi.product_id = p.product_id
    WHERE o.order_status != 'cancelled'
    GROUP BY p.category
)
SELECT
    category,
    revenue_2024,
    revenue_2025,
    ROUND(revenue_2025 - revenue_2024, 2) AS revenue_change,
    ROUND(((revenue_2025 - revenue_2024) * 100.0) / NULLIF(revenue_2024, 0), 2) AS pct_change
FROM yearly_category
ORDER BY revenue_change ASC;""",
    },
    {
        "question": "Identify missing values and duplicate records.",
        "intent": "data_quality",
        "keywords": ["missing values", "duplicate records", "duplicates", "data quality", "completeness", "outliers"],
        "sql": "",
    },
    {
        "question": "What is the average order value?",
        "intent": "sql_analytics",
        "keywords": ["average order value", "aov", "mean order"],
        "sql": """WITH order_totals AS (
    SELECT
        o.order_id,
        SUM(oi.quantity * oi.unit_price) AS order_total
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.order_status != 'cancelled'
    GROUP BY o.order_id
)
SELECT
    ROUND(AVG(order_total), 2) AS average_order_value,
    ROUND(MIN(order_total), 2) AS min_order_value,
    ROUND(MAX(order_total), 2) AS max_order_value,
    COUNT(*) AS total_valid_orders
FROM order_totals;""",
    },
    {
        "question": "Compare revenue across product categories.",
        "intent": "sql_analytics",
        "keywords": ["compare revenue", "product categories", "revenue by category", "category revenue"],
        "sql": """SELECT
    p.category,
    COUNT(DISTINCT o.order_id) AS orders,
    SUM(oi.quantity) AS units_sold,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
JOIN products p ON oi.product_id = p.product_id
WHERE o.order_status != 'cancelled'
GROUP BY p.category
ORDER BY revenue DESC;""",
    },
    {
        "question": "Which sellers generate the most revenue?",
        "intent": "sql_analytics",
        "keywords": ["sellers generate", "top sellers", "best sellers", "seller revenue"],
        "sql": """SELECT
    s.seller_id,
    s.seller_name,
    s.city,
    COUNT(DISTINCT o.order_id) AS orders,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
FROM sellers s
JOIN products p ON s.seller_id = p.seller_id
JOIN order_items oi ON p.product_id = oi.product_id
JOIN orders o ON oi.order_id = o.order_id
WHERE o.order_status != 'cancelled'
GROUP BY s.seller_id, s.seller_name, s.city
ORDER BY revenue DESC
LIMIT 10;""",
    },
    {
        "question": "What percentage of orders are cancelled?",
        "intent": "sql_analytics",
        "keywords": ["percentage of orders", "cancelled", "cancellation rate", "order status"],
        "sql": """SELECT
    order_status,
    COUNT(*) AS order_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM orders), 2) AS percentage
FROM orders
GROUP BY order_status
ORDER BY order_count DESC;""",
    },
    {
        "question": "Show the top-performing cities.",
        "intent": "sql_analytics",
        "keywords": ["top-performing cities", "top cities", "best cities", "city revenue"],
        "sql": """SELECT
    c.city,
    c.state,
    COUNT(DISTINCT o.order_id) AS orders,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue
FROM customers c
JOIN orders o ON c.customer_id = o.customer_id
JOIN order_items oi ON o.order_id = oi.order_id
WHERE o.order_status != 'cancelled'
GROUP BY c.city, c.state
ORDER BY revenue DESC;""",
    },
    {
        "question": "Identify unusual sales patterns.",
        "intent": "sql_analytics",
        "keywords": ["unusual sales", "anomalies", "sales spikes", "unusual patterns"],
        "sql": """WITH daily_sales AS (
    SELECT
        o.order_date,
        COUNT(DISTINCT o.order_id) AS daily_orders,
        ROUND(SUM(oi.quantity * oi.unit_price), 2) AS daily_revenue
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    WHERE o.order_status != 'cancelled'
    GROUP BY o.order_date
),
avg_stats AS (
    SELECT AVG(daily_revenue) AS mean_rev FROM daily_sales
)
SELECT
    d.order_date,
    d.daily_orders,
    d.daily_revenue,
    ROUND(d.daily_revenue / NULLIF(a.mean_rev, 0), 2) AS spike_multiple_vs_avg
FROM daily_sales d
CROSS JOIN avg_stats a
WHERE d.daily_revenue > a.mean_rev * 3.0
ORDER BY d.daily_revenue DESC;""",
    },
]


def match_demo_query(question: str) -> dict[str, Any] | None:
    """Match a question to a deterministic Demo Mode query when possible."""
    q_norm = question.lower().strip()
    for item in DEMO_QUERIES:
        if q_norm == item["question"].lower().strip():
            return item

    best_item = None
    best_score = 0
    for item in DEMO_QUERIES:
        score = sum(1 for kw in item["keywords"] if kw in q_norm)
        if score > best_score:
            best_score = score
            best_item = item

    if best_score >= 1:
        return best_item
    return None
