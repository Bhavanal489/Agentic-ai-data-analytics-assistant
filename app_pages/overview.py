"""Overview page: Interactive SQL-driven e-commerce analytics dashboard."""

from __future__ import annotations

from datetime import date

import streamlit as st

from services.analytics_service import (
    get_dashboard_charts_data,
    get_dashboard_kpis,
    get_filter_options,
)
from ui_helpers import (
    build_overview_bar_chart,
    build_overview_line_chart,
    build_overview_pie_chart,
    format_inr,
)

st.caption(
    "Synthetic demonstration e-commerce dataset · All KPIs and charts below are computed live from SQLite SQL queries."
)

opts = get_filter_options()
min_d = date.fromisoformat(opts["min_date"])
max_d = date.fromisoformat(opts["max_date"])

# Interactive filter bar
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.0, 1.2], gap="small")
    with f1:
        date_range = st.date_input(
            "Order date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key="overview_dates",
        )
    with f2:
        selected_categories = st.multiselect(
            "Product categories",
            options=opts["categories"],
            default=[],
            placeholder="All categories",
            key="overview_categories",
        )
    with f3:
        selected_statuses = st.multiselect(
            "Order status",
            options=opts["statuses"],
            default=[],
            placeholder="All statuses",
            key="overview_statuses",
        )
    with f4:
        selected_cities = st.multiselect(
            "Customer cities",
            options=opts["cities"],
            default=[],
            placeholder="All cities",
            key="overview_cities",
        )

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_str, end_str = date_range[0].isoformat(), date_range[1].isoformat()
else:
    start_str, end_str = min_d.isoformat(), max_d.isoformat()

kpis = get_dashboard_kpis(
    start_date=start_str,
    end_date=end_str,
    categories=selected_categories or None,
    statuses=selected_statuses or None,
    cities=selected_cities or None,
)
charts_data = get_dashboard_charts_data(
    start_date=start_str,
    end_date=end_str,
    categories=selected_categories or None,
    statuses=selected_statuses or None,
    cities=selected_cities or None,
)

# Top KPI row
row1 = st.columns(4, gap="small")
with row1[0]:
    st.metric(
        "Total Revenue",
        format_inr(kpis["total_revenue"]),
        border=True,
        help="Recognized revenue from non-cancelled order items (quantity × unit_price).",
    )
with row1[1]:
    st.metric(
        "Total Orders",
        f"{kpis['total_orders']:,}",
        border=True,
        help="Count of distinct orders matching current filters.",
    )
with row1[2]:
    st.metric(
        "Average Order Value",
        format_inr(kpis["avg_order_value"]),
        border=True,
        help="Recognized revenue divided by non-cancelled orders.",
    )
with row1[3]:
    st.metric(
        "Total Payment Value",
        format_inr(kpis["total_payment_value"]),
        border=True,
        help="Sum of payment transactions for filtered orders (computed separately to avoid double-counting).",
    )

# Second KPI row
row2 = st.columns(3, gap="small")
with row2[0]:
    st.metric(
        "Customers (Active / Total)",
        f"{kpis['active_customers']:,} / {kpis['total_customers']:,}",
        border=True,
    )
with row2[1]:
    st.metric("Catalog Products", f"{kpis['total_products']:,}", border=True)
with row2[2]:
    st.metric("Active Sellers", f"{kpis['total_sellers']:,}", border=True)

# Charts Grid - Row 1
c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        monthly_df = charts_data["monthly_revenue"]
        if monthly_df.empty:
            st.info("No monthly revenue records match the selected filters.")
        else:
            fig = build_overview_line_chart(
                monthly_df, x="month", y="revenue", title="Monthly Revenue Trend"
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Monthly revenue trend across selected date range",
            )

with c2:
    with st.container(border=True):
        cat_df = charts_data["category_revenue"]
        if cat_df.empty:
            st.info("No category revenue records match the selected filters.")
        else:
            fig = build_overview_bar_chart(
                cat_df, x="category", y="revenue", title="Revenue by Product Category"
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Revenue comparison across product categories",
            )

# Charts Grid - Row 2
c3, c4 = st.columns(2, gap="medium")
with c3:
    with st.container(border=True):
        top_prod_df = charts_data["top_products"]
        if top_prod_df.empty:
            st.info("No product sales records match the selected filters.")
        else:
            fig = build_overview_bar_chart(
                top_prod_df,
                x="product_name",
                y="revenue",
                color="category",
                title="Top 10 Selling Products by Revenue",
            )
            fig.update_xaxes(tickangle=-30)
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Top 10 selling products ranked by revenue",
            )

with c4:
    with st.container(border=True):
        status_df = charts_data["status_distribution"]
        if status_df.empty:
            st.info("No order status records match the selected filters.")
        else:
            fig = build_overview_pie_chart(
                status_df,
                names="order_status",
                values="order_count",
                title="Order Status Distribution",
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Share of orders by status such as delivered, shipped, processing, and cancelled",
            )

# City Distribution Table & Chart
with st.container(border=True):
    city_df = charts_data["city_distribution"]
    if city_df.empty:
        st.info("No customer city records match the selected filters.")
    else:
        col_chart, col_tbl = st.columns([1.3, 1.0], gap="medium")
        with col_chart:
            fig = build_overview_bar_chart(
                city_df, x="city", y="revenue", title="Customer Revenue & Distribution by City"
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt="Customer revenue distribution across cities",
            )
        with col_tbl:
            st.markdown("**City performance breakdown**")
            st.dataframe(
                city_df,
                width="stretch",
                hide_index=True,
                height=340,
                alt="City breakdown showing customer count, orders, and revenue",
            )
