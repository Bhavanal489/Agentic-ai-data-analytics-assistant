"""Tests for deterministic Pandas data-quality profiling."""

from __future__ import annotations

import pandas as pd

from config import QUALITY_TEST_TABLE
from tools.profiling_tool import analyze_dataframe_quality, analyze_table_quality


def test_clean_table_quality(test_env):
    report = analyze_table_quality("customers", db_path=test_env["db_path"])
    assert report.total_rows >= 300
    assert report.duplicate_rows == 0
    assert report.total_missing_cells == 0
    assert report.overall_completeness_pct == 100.0


def test_imperfect_table_quality_detection(test_env):
    report = analyze_table_quality(QUALITY_TEST_TABLE, db_path=test_env["db_path"])
    assert report.duplicate_rows == 8
    assert report.total_missing_cells > 0
    assert report.total_invalid_values > 0
    assert report.total_outliers > 0
    assert report.overall_completeness_pct < 100.0


def test_custom_dataframe_quality_checks():
    df = pd.DataFrame(
        {
            "id": [1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "amount": [100, 120, 120, -50, "N/A", "abc", 110, 115, 105, 130, 125, 118, 99999],
        }
    )
    report = analyze_dataframe_quality(df, "custom_df")
    assert report.duplicate_rows == 1
    amt_col = next(c for c in report.columns if c.column_name == "amount")
    assert amt_col.missing_count == 1
    assert amt_col.invalid_numeric_count == 1
    assert amt_col.negative_value_count == 1
    assert amt_col.outlier_count >= 1
