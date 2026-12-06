"""Shared pytest fixtures providing isolated temporary SQLite databases."""

from __future__ import annotations

from pathlib import Path
import pytest

from scripts.generate_dataset import generate_and_load_all


@pytest.fixture(scope="session")
def test_env(tmp_path_factory) -> dict[str, Path]:
    """Generate a complete synthetic DB + CSVs in a temporary directory for tests."""
    root = tmp_path_factory.mktemp("analytics_test")
    db_path = root / "test_ecommerce.db"
    csv_dir = root / "generated"
    imperfect_csv = csv_dir / "dq_imperfect_orders.csv"
    generate_and_load_all(
        seed=42,
        db_path=db_path,
        output_dir=csv_dir,
        imperfect_path=imperfect_csv,
    )
    return {
        "root": root,
        "db_path": db_path,
        "csv_dir": csv_dir,
        "imperfect_csv": imperfect_csv,
    }
