"""SQLite database connection management, schema initialization, and lifecycle helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from config import DB_PATH, INTERNAL_TABLE_PREFIX, SYNTHETIC_TABLES


def get_rw_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Open a read-write SQLite connection with foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_ro_connection(
    db_path: Path | str = DB_PATH,
    timeout_seconds: int = 10,
) -> sqlite3.Connection:
    """Open a strictly read-only SQLite connection in query-only mode."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Database file does not exist: {path}")
    uri = f"{path.as_uri()}?mode=ro"
    conn = sqlite3.connect(
        uri,
        uri=True,
        timeout=float(timeout_seconds),
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def get_sqlalchemy_engine(db_path: Path | str = DB_PATH) -> Engine:
    """Return a SQLAlchemy engine pointing to the SQLite database with foreign keys enabled."""
    path = Path(db_path).resolve()
    engine = create_engine(f"sqlite:///{path.as_posix()}", future=True)

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        cursor.close()

    return engine


@contextmanager
def rw_session(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager for read-write SQLite transactions."""
    conn = get_rw_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def ro_session(
    db_path: Path | str = DB_PATH,
    timeout_seconds: int = 10,
) -> Iterator[sqlite3.Connection]:
    """Context manager for strictly read-only SQLite queries."""
    conn = get_ro_connection(db_path, timeout_seconds=timeout_seconds)
    try:
        yield conn
    finally:
        conn.close()


def init_app_metadata_tables(db_path: Path | str = DB_PATH) -> None:
    """Create internal persistence tables for history, logs, dataset metadata, and docs."""
    with rw_session(db_path) as conn:
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS {INTERNAL_TABLE_PREFIX}query_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                mode TEXT NOT NULL,
                selected_agent TEXT NOT NULL,
                generated_sql TEXT,
                execution_status TEXT NOT NULL,
                row_count INTEGER DEFAULT 0,
                result_preview_json TEXT,
                explanation TEXT,
                error_message TEXT,
                duration_ms REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS {INTERNAL_TABLE_PREFIX}agent_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                mode TEXT NOT NULL,
                selected_agent TEXT NOT NULL,
                intent TEXT,
                workflow_nodes_json TEXT NOT NULL,
                tool_calls_json TEXT NOT NULL,
                execution_status TEXT NOT NULL,
                retry_count INTEGER DEFAULT 0,
                error_message TEXT,
                duration_ms REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS {INTERNAL_TABLE_PREFIX}dataset_metadata (
                table_name TEXT PRIMARY KEY NOT NULL,
                source_type TEXT NOT NULL,
                original_filename TEXT,
                row_count INTEGER DEFAULT 0,
                column_count INTEGER DEFAULT 0,
                description TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS {INTERNAL_TABLE_PREFIX}documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                filename TEXT NOT NULL,
                content TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            );
            """
        )


def is_database_populated(db_path: Path | str = DB_PATH) -> bool:
    """Check whether the SQLite database exists and contains all 6 synthetic tables with rows."""
    path = Path(db_path)
    if not path.exists() or path.stat().st_size == 0:
        return False

    try:
        with ro_session(path) as conn:
            existing = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table';"
                ).fetchall()
            }
            for table in SYNTHETIC_TABLES:
                if table not in existing:
                    return False
                cnt = conn.execute(f'SELECT COUNT(*) AS cnt FROM "{table}";').fetchone()["cnt"]
                if cnt == 0:
                    return False
                col_info = conn.execute(f'PRAGMA table_info("{table}");').fetchall()
                if any(int(col["pk"]) > 0 and int(col["notnull"]) == 0 for col in col_info):
                    return False
        return True
    except sqlite3.Error:
        return False


def ensure_database_initialized(db_path: Path | str = DB_PATH) -> bool:
    """Initialize app metadata tables and generate synthetic dataset on first launch if needed.

    Returns True if synthetic data was freshly generated, False if already present.
    """
    init_app_metadata_tables(db_path)
    if is_database_populated(db_path):
        return False

    from scripts.generate_dataset import generate_and_load_all

    generate_and_load_all(db_path=db_path)
    return True
