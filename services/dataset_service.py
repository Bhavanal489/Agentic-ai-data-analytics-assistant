"""Dataset upload, validation, profiling, CSV-to-SQLite import, and metadata services."""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DB_PATH,
    INTERNAL_TABLE_PREFIX,
    MAX_UPLOAD_SIZE_MB,
    QUALITY_TEST_TABLE,
    SYNTHETIC_TABLES,
    UPLOADS_DIR,
)
from database import rw_session
from models import DatasetQualityReport
from tools.profiling_tool import analyze_dataframe_quality
from tools.schema_tool import get_table_metadata_map, list_tables


def sanitize_table_name(raw_name: str) -> str:
    """Convert an arbitrary filename or label into a safe SQLite table identifier."""
    stem = Path(raw_name).stem.lower().strip()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    if not cleaned:
        cleaned = "uploaded_dataset"
    if cleaned[0].isdigit():
        cleaned = f"tbl_{cleaned}"
    if cleaned.startswith("sqlite_") or cleaned.startswith(INTERNAL_TABLE_PREFIX):
        cleaned = f"user_{cleaned}"
    return cleaned[:64]


def validate_csv_upload(filename: str, raw_bytes: bytes) -> tuple[bool, str]:
    """Validate uploaded file extension, size, and parseability."""
    if not filename.lower().endswith(".csv"):
        return False, f"Invalid file type for '{filename}'. Only .csv files are supported."
    size_mb = len(raw_bytes) / (1024.0 * 1024.0)
    if len(raw_bytes) == 0:
        return False, f"File '{filename}' is empty."
    if size_mb > MAX_UPLOAD_SIZE_MB:
        return False, f"File '{filename}' ({size_mb:.1f} MB) exceeds the {MAX_UPLOAD_SIZE_MB} MB limit."
    return True, "Valid CSV file."


def parse_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes into a DataFrame with UTF-8 / Latin-1 fallback and clean column names."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")

    if df.empty and len(df.columns) == 0:
        raise ValueError("CSV contains no columns.")

    # Normalize duplicate or blank column names safely
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for idx, col in enumerate(df.columns):
        base = re.sub(r"[^a-zA-Z0-9_]+", "_", str(col).strip()).strip("_") or f"col_{idx+1}"
        count = seen.get(base.lower(), 0)
        seen[base.lower()] = count + 1
        new_cols.append(base if count == 0 else f"{base}_{count}")
    df.columns = new_cols
    return df


def profile_uploaded_dataframe(df: pd.DataFrame, name: str) -> DatasetQualityReport:
    """Run deterministic Pandas quality profiling on an uploaded DataFrame."""
    return analyze_dataframe_quality(df, dataset_name=name)


def table_exists(table_name: str, db_path: Path | str = DB_PATH) -> bool:
    """Return True if a table already exists in SQLite."""
    existing = {t.lower() for t in list_tables(db_path=db_path, include_quality_test=True, include_internal=True)}
    return table_name.lower() in existing


def import_dataframe_to_sqlite(
    df: pd.DataFrame,
    table_name: str,
    original_filename: str,
    description: str = "",
    overwrite: bool = False,
    db_path: Path | str = DB_PATH,
) -> tuple[bool, str]:
    """Import a validated DataFrame into SQLite as a user-uploaded table."""
    safe_name = sanitize_table_name(table_name)
    if safe_name in SYNTHETIC_TABLES or safe_name == QUALITY_TEST_TABLE:
        return (
            False,
            f"Table name '{safe_name}' is reserved for the built-in demonstration dataset. Please choose a different table name.",
        )

    if table_exists(safe_name, db_path=db_path) and not overwrite:
        return (
            False,
            f"Table '{safe_name}' already exists. Enable overwrite confirmation to replace it.",
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    safe_ident = safe_name.replace('"', '""')

    try:
        # Save CSV backup in uploads directory
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(UPLOADS_DIR / f"{safe_name}.csv", index=False)

        with rw_session(db_path) as conn:
            if overwrite:
                conn.execute(f'DROP TABLE IF EXISTS "{safe_ident}";')
            df.to_sql(safe_name, conn, if_exists="replace", index=False)
            conn.execute(
                f"""
                INSERT INTO {INTERNAL_TABLE_PREFIX}dataset_metadata
                    (table_name, source_type, original_filename, row_count, column_count, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(table_name) DO UPDATE SET
                    source_type=excluded.source_type,
                    original_filename=excluded.original_filename,
                    row_count=excluded.row_count,
                    column_count=excluded.column_count,
                    description=excluded.description,
                    updated_at=excluded.updated_at;
                """,
                (
                    safe_name,
                    "user_uploaded",
                    original_filename,
                    int(len(df)),
                    int(len(df.columns)),
                    description or f"User-uploaded CSV ({original_filename}).",
                    now_iso,
                    now_iso,
                ),
            )
        return True, f"Successfully imported {len(df):,} rows and {len(df.columns)} columns into table '{safe_name}'."
    except Exception as exc:
        return False, f"Failed to import '{safe_name}': {exc}"


def list_datasets_with_metadata(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    """Return metadata records for all synthetic, quality-test, and user-uploaded tables."""
    tables = list_tables(db_path=db_path, include_quality_test=True, include_internal=False)
    meta_map = get_table_metadata_map(db_path=db_path)
    records: list[dict[str, Any]] = []

    from tools.schema_tool import get_table_schema

    for tbl in tables:
        schema = get_table_schema(tbl, db_path=db_path)
        meta = meta_map.get(tbl, {})
        records.append(
            {
                "table_name": tbl,
                "source_type": meta.get("source_type", schema.source_type),
                "original_filename": meta.get("original_filename", ""),
                "row_count": schema.row_count,
                "column_count": len(schema.columns),
                "description": meta.get("description", ""),
                "created_at": meta.get("created_at", ""),
            }
        )
    return records


def delete_uploaded_table(table_name: str, db_path: Path | str = DB_PATH) -> tuple[bool, str]:
    """Delete a user-uploaded table (never synthetic tables)."""
    if table_name in SYNTHETIC_TABLES or table_name == QUALITY_TEST_TABLE:
        return False, "Built-in synthetic tables cannot be deleted directly. Use Regenerate instead."
    if table_name.startswith(INTERNAL_TABLE_PREFIX):
        return False, "Internal system tables cannot be deleted."

    safe_ident = table_name.replace('"', '""')
    with rw_session(db_path) as conn:
        conn.execute(f'DROP TABLE IF EXISTS "{safe_ident}";')
        conn.execute(
            f"DELETE FROM {INTERNAL_TABLE_PREFIX}dataset_metadata WHERE table_name = ?;",
            (table_name,),
        )
    return True, f"Deleted uploaded table '{table_name}'."
