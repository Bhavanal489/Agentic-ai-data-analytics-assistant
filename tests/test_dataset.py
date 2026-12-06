"""Tests for synthetic dataset generation, primary keys, foreign keys, and revenue consistency."""

from __future__ import annotations

import pandas as pd

from config import SYNTHETIC_TABLES
from scripts.generate_dataset import generate_clean_dataframes, generate_imperfect_dataframe


def test_synthetic_tables_and_counts():
    dfs = generate_clean_dataframes(seed=42)
    assert set(dfs.keys()) == set(SYNTHETIC_TABLES)
    assert len(dfs["orders"]) >= 1000
    assert len(dfs["customers"]) >= 300
    assert len(dfs["sellers"]) >= 25
    assert len(dfs["products"]) >= 50
    assert len(dfs["order_items"]) >= len(dfs["orders"])
    assert len(dfs["payments"]) >= len(dfs["orders"])


def test_primary_key_uniqueness():
    dfs = generate_clean_dataframes(seed=42)
    pk_map = {
        "customers": "customer_id",
        "sellers": "seller_id",
        "products": "product_id",
        "orders": "order_id",
        "order_items": "order_item_id",
        "payments": "payment_id",
    }
    for tbl, pk in pk_map.items():
        assert dfs[tbl][pk].is_unique, f"Duplicate primary keys in {tbl}.{pk}"
        assert not dfs[tbl][pk].isna().any(), f"Null primary keys in {tbl}.{pk}"


def test_foreign_key_integrity():
    dfs = generate_clean_dataframes(seed=42)
    assert set(dfs["products"]["seller_id"]).issubset(set(dfs["sellers"]["seller_id"]))
    assert set(dfs["orders"]["customer_id"]).issubset(set(dfs["customers"]["customer_id"]))
    assert set(dfs["order_items"]["order_id"]).issubset(set(dfs["orders"]["order_id"]))
    assert set(dfs["order_items"]["product_id"]).issubset(set(dfs["products"]["product_id"]))
    assert set(dfs["payments"]["order_id"]).issubset(set(dfs["orders"]["order_id"]))


def test_revenue_and_payment_consistency():
    dfs = generate_clean_dataframes(seed=42)
    items = dfs["order_items"].copy()
    items["line_total"] = items["quantity"] * items["unit_price"]
    order_item_totals = items.groupby("order_id")["line_total"].sum().round(2)
    payment_totals = dfs["payments"].groupby("order_id")["payment_value"].sum().round(2)
    diff = (order_item_totals - payment_totals).abs().max()
    assert diff < 0.05


def test_imperfect_dataset_contains_defects():
    df = generate_imperfect_dataframe(seed=42)
    assert int(df.duplicated().sum()) == 8
    assert int(df.isna().sum().sum()) > 0
