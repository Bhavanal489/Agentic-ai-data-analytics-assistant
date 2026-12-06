"""Tests for database initialization, schema inspection, CSV upload, and analytics service."""

from __future__ import annotations

import pandas as pd

from config import QUALITY_TEST_TABLE, SYNTHETIC_TABLES
from database import (
    ensure_database_initialized,
    get_ro_connection,
    get_rw_connection,
    get_sqlalchemy_engine,
    is_database_populated,
)
from services.analytics_service import get_dashboard_charts_data, get_dashboard_kpis
from services.dataset_service import (
    delete_uploaded_table,
    import_dataframe_to_sqlite,
    parse_csv_bytes,
    sanitize_table_name,
    validate_csv_upload,
)
from services.doc_retrieval_service import retrieve_relevant_doc_context, save_reference_document
from tools.schema_tool import get_table_schema, list_tables


def test_database_populated_and_idempotent(test_env):
    db_path = test_env["db_path"]
    assert is_database_populated(db_path)
    freshly_created = ensure_database_initialized(db_path)
    assert freshly_created is False


def test_schema_inspection_and_fks(test_env):
    db_path = test_env["db_path"]
    tables = list_tables(db_path=db_path, include_quality_test=True)
    for tbl in SYNTHETIC_TABLES:
        assert tbl in tables
    assert QUALITY_TEST_TABLE in tables

    orders_schema = get_table_schema("orders", db_path=db_path)
    assert orders_schema.row_count >= 1000
    assert any(c.primary_key and c.name == "order_id" for c in orders_schema.columns)
    assert any(fk.to_table == "customers" for fk in orders_schema.foreign_keys)


def test_csv_upload_and_overwrite_protection(test_env):
    db_path = test_env["db_path"]
    bad_ok, _ = validate_csv_upload("bad.txt", b"a,b\n1,2")
    assert not bad_ok

    empty_ok, _ = validate_csv_upload("empty.csv", b"")
    assert not empty_ok

    csv_bytes = b"region,sales\nNorth,100\nSouth,200\n"
    ok, _ = validate_csv_upload("regional_sales.csv", csv_bytes)
    assert ok
    df = parse_csv_bytes(csv_bytes)

    safe_name = sanitize_table_name("regional sales 2025!.csv")
    assert safe_name == "regional_sales_2025"

    # Prevent overwriting built-in synthetic tables
    res_reserved, _ = import_dataframe_to_sqlite(df, "orders", "orders.csv", db_path=db_path)
    assert not res_reserved

    # First import succeeds
    res1, _ = import_dataframe_to_sqlite(df, safe_name, "regional.csv", db_path=db_path)
    assert res1

    # Duplicate import without overwrite=True fails
    res2, _ = import_dataframe_to_sqlite(df, safe_name, "regional.csv", overwrite=False, db_path=db_path)
    assert not res2

    # Delete uploaded table succeeds
    del_ok, _ = delete_uploaded_table(safe_name, db_path=db_path)
    assert del_ok


def test_dashboard_kpis_and_filters(test_env):
    db_path = test_env["db_path"]
    kpis = get_dashboard_kpis(db_path=db_path)
    assert kpis["total_orders"] >= 1000
    assert kpis["total_revenue"] > 0
    assert kpis["avg_order_value"] > 0

    filtered_kpis = get_dashboard_kpis(categories=["Electronics"], db_path=db_path)
    assert 0 < filtered_kpis["total_revenue"] < kpis["total_revenue"]

    charts = get_dashboard_charts_data(db_path=db_path)
    assert not charts["monthly_revenue"].empty
    assert not charts["category_revenue"].empty


def test_document_retrieval(test_env):
    db_path = test_env["db_path"]
    save_reference_document(
        title="Shipping SLA Guide",
        filename="shipping_notes.md",
        content="Recognized revenue excludes cancelled orders and counts delivered, shipped, and processing orders.",
        db_path=db_path,
    )
    ctx = retrieve_relevant_doc_context("How is recognized revenue calculated for cancelled orders?", db_path=db_path)
    assert "Shipping SLA Guide" in ctx


def test_primary_keys_not_null_and_foreign_keys_enabled(test_env):
    db_path = test_env["db_path"]

    # Every synthetic table PK must be NOT NULL in SQLite PRAGMA table_info
    for tbl in SYNTHETIC_TABLES:
        schema = get_table_schema(tbl, db_path=db_path)
        pk_cols = [c for c in schema.columns if c.primary_key]
        assert len(pk_cols) == 1
        assert pk_cols[0].nullable is False, f"{tbl}.{pk_cols[0].name} should be NOT NULL"

    # Foreign keys must be enabled on RW, RO, and SQLAlchemy connections
    rw_conn = get_rw_connection(db_path)
    try:
        assert rw_conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
    finally:
        rw_conn.close()

    ro_conn = get_ro_connection(db_path)
    try:
        assert ro_conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        assert ro_conn.execute("PRAGMA query_only;").fetchone()[0] == 1
    finally:
        ro_conn.close()

    engine = get_sqlalchemy_engine(db_path)
    with engine.connect() as sa_conn:
        fk_val = sa_conn.exec_driver_sql("PRAGMA foreign_keys;").scalar()
        assert fk_val == 1
    engine.dispose()
