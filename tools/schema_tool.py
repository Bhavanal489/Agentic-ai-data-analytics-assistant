"""Database schema inspection and prompt-formatting utilities."""

from __future__ import annotations

from pathlib import Path

from config import DB_PATH, INTERNAL_TABLE_PREFIX, QUALITY_TEST_TABLE
from database import ro_session
from models import ColumnSchema, ForeignKeySchema, TableSchema


def list_tables(
    db_path: Path | str = DB_PATH,
    include_quality_test: bool = True,
    include_internal: bool = False,
) -> list[str]:
    """Return sorted table names from SQLite, filtering internal or quality-test tables as requested."""
    with ro_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
            """
        ).fetchall()

    tables: list[str] = []
    for row in rows:
        name = str(row["name"])
        if not include_internal and name.startswith(INTERNAL_TABLE_PREFIX):
            continue
        if not include_quality_test and name == QUALITY_TEST_TABLE:
            continue
        tables.append(name)
    return tables


def get_table_metadata_map(db_path: Path | str = DB_PATH) -> dict[str, dict[str, str]]:
    """Return source_type and description metadata keyed by table_name."""
    with ro_session(db_path) as conn:
        tbl_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?;",
            (f"{INTERNAL_TABLE_PREFIX}dataset_metadata",),
        ).fetchone()
        if not tbl_exists:
            return {}
        rows = conn.execute(
            f"SELECT table_name, source_type, description, original_filename, created_at FROM {INTERNAL_TABLE_PREFIX}dataset_metadata;"
        ).fetchall()
    return {
        str(r["table_name"]): {
            "source_type": str(r["source_type"] or "unknown"),
            "description": str(r["description"] or ""),
            "original_filename": str(r["original_filename"] or ""),
            "created_at": str(r["created_at"] or ""),
        }
        for r in rows
    }


def get_table_schema(table_name: str, db_path: Path | str = DB_PATH) -> TableSchema:
    """Inspect columns, primary keys, foreign keys, and row count for a SQLite table."""
    meta_map = get_table_metadata_map(db_path)
    with ro_session(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?;",
            (table_name,),
        ).fetchone()
        if not exists:
            raise ValueError(f"Table '{table_name}' does not exist in the database.")

        safe_ident = table_name.replace('"', '""')
        col_rows = conn.execute(f'PRAGMA table_info("{safe_ident}");').fetchall()
        fk_rows = conn.execute(f'PRAGMA foreign_key_list("{safe_ident}");').fetchall()
        row_count = int(conn.execute(f'SELECT COUNT(*) AS cnt FROM "{safe_ident}";').fetchone()["cnt"])

    columns = [
        ColumnSchema(
            name=str(c["name"]),
            data_type=str(c["type"] or "TEXT"),
            nullable=(int(c["notnull"]) == 0),
            primary_key=(int(c["pk"]) > 0),
            default_value=(str(c["dflt_value"]) if c["dflt_value"] is not None else None),
        )
        for c in col_rows
    ]
    fks = [
        ForeignKeySchema(
            from_column=str(fk["from"]),
            to_table=str(fk["table"]),
            to_column=str(fk["to"]),
        )
        for fk in fk_rows
    ]
    meta = meta_map.get(table_name, {})
    return TableSchema(
        table_name=table_name,
        row_count=row_count,
        source_type=meta.get("source_type", "user_uploaded" if table_name not in ("customers", "sellers", "products", "orders", "order_items", "payments") else "synthetic"),
        description=meta.get("description", ""),
        columns=columns,
        foreign_keys=fks,
    )


def get_database_schema_summary(
    db_path: Path | str = DB_PATH,
    include_quality_test: bool = False,
) -> list[TableSchema]:
    """Return full schema metadata for all active analytics tables."""
    tables = list_tables(
        db_path=db_path,
        include_quality_test=include_quality_test,
        include_internal=False,
    )
    return [get_table_schema(tbl, db_path=db_path) for tbl in tables]


def format_schema_for_prompt(schemas: list[TableSchema], doc_context: str = "") -> str:
    """Format database schemas and optional uploaded documentation into an LLM-ready context string."""
    lines: list[str] = ["SQLite Database Schema:"]
    for table in schemas:
        col_defs = []
        for col in table.columns:
            pk_tag = " PRIMARY KEY" if col.primary_key else ""
            col_defs.append(f"{col.name} {col.data_type}{pk_tag}")
        lines.append(f"- Table `{table.table_name}` ({table.row_count} rows): " + ", ".join(col_defs))
        if table.foreign_keys:
            fk_strs = [f"{fk.from_column} -> {fk.to_table}.{fk.to_column}" for fk in table.foreign_keys]
            lines.append(f"  Foreign Keys: {', '.join(fk_strs)}")
        if table.description:
            lines.append(f"  Note: {table.description}")

    lines.append("")
    lines.append("Business Rules for E-Commerce Analytics:")
    lines.append("- Recognized revenue comes from order_items joined with orders WHERE orders.order_status != 'cancelled': SUM(order_items.quantity * order_items.unit_price).")
    lines.append("- Do NOT join order_items and payments in the same flat aggregation without pre-aggregating, to avoid double-counting.")
    lines.append("- For monthly trends, use strftime('%Y-%m', orders.order_date) AS month.")

    if doc_context.strip():
        lines.append("")
        lines.append("Additional Uploaded Reference Documentation:")
        lines.append(doc_context.strip())

    return "\n".join(lines)
