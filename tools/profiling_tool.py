"""Pandas-powered deterministic data-quality profiling and anomaly detection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import DB_PATH
from database import ro_session
from models import ColumnQualityReport, DatasetQualityReport

MISSING_SENTINELS = {"", "na", "n/a", "null", "none", "nan", "missing", "-"}
NON_NEGATIVE_HINTS = (
    "price",
    "unit_price",
    "amount",
    "payment_value",
    "revenue",
    "qty",
    "quantity",
    "count",
    "total",
    "age",
    "discount",
)
DATE_HINTS = ("date", "timestamp", "created_at", "updated_at", "signup")


def _is_missing_series(series: pd.Series) -> pd.Series:
    """Detect both true nulls and common string missing sentinels."""
    null_mask = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        normalized = series.astype(str).str.strip().str.lower()
        sentinel_mask = normalized.isin(MISSING_SENTINELS) & ~null_mask
        return null_mask | sentinel_mask
    return null_mask


def _infer_semantic_type(col_name: str, non_null: pd.Series) -> tuple[str, pd.Series | None, int]:
    """Infer semantic dtype and count values that fail parsing for that inferred type."""
    if len(non_null) == 0:
        return "empty", None, 0

    if pd.api.types.is_numeric_dtype(non_null):
        return str(non_null.dtype), pd.to_numeric(non_null, errors="coerce"), 0

    as_str = non_null.astype(str).str.strip()
    numeric_attempt = pd.to_numeric(as_str, errors="coerce")
    numeric_ratio = float(numeric_attempt.notna().mean())
    if numeric_ratio >= 0.70:
        inconsistent = int(numeric_attempt.isna().sum())
        return "numeric (mixed)", numeric_attempt, inconsistent

    col_lower = col_name.lower()
    if any(hint in col_lower for hint in DATE_HINTS):
        date_attempt = pd.to_datetime(as_str, errors="coerce", format="mixed")
        inconsistent = int(date_attempt.isna().sum())
        return "datetime", None, inconsistent

    # Check if values look mostly like ISO dates even without hint
    iso_like = as_str.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}").mean()
    if iso_like >= 0.70:
        date_attempt = pd.to_datetime(as_str, errors="coerce", format="mixed")
        inconsistent = int(date_attempt.isna().sum())
        return "datetime", None, inconsistent

    return "text", None, 0


def analyze_dataframe_quality(df: pd.DataFrame, dataset_name: str) -> DatasetQualityReport:
    """Perform deterministic column-level and row-level data-quality analysis using Pandas."""
    total_rows = int(len(df))
    total_columns = int(len(df.columns))

    if total_rows == 0 or total_columns == 0:
        return DatasetQualityReport(
            dataset_name=dataset_name,
            total_rows=total_rows,
            total_columns=total_columns,
            duplicate_rows=0,
            overall_completeness_pct=100.0 if total_rows == 0 else 0.0,
            total_missing_cells=0,
            total_invalid_values=0,
            total_outliers=0,
            columns=[],
            summary_notes=["Dataset has no rows or columns to profile."],
        )

    duplicate_rows = int(df.duplicated().sum())
    col_reports: list[ColumnQualityReport] = []
    total_missing_cells = 0
    total_invalid_values = 0
    total_outliers = 0

    for col in df.columns:
        series = df[col]
        missing_mask = _is_missing_series(series)
        missing_count = int(missing_mask.sum())
        non_null_count = total_rows - missing_count
        completeness_pct = round((non_null_count / total_rows) * 100.0, 2)
        total_missing_cells += missing_count

        non_null_series = series[~missing_mask]
        unique_count = int(non_null_series.nunique(dropna=True))

        inferred_dtype, numeric_series, inconsistent_count = _infer_semantic_type(
            str(col), non_null_series
        )

        invalid_numeric_count = inconsistent_count if inferred_dtype.startswith("numeric") else 0
        negative_value_count = 0
        outlier_count = 0
        sample_issues: list[str] = []

        if missing_count > 0:
            sample_issues.append(f"{missing_count} missing value(s)")
        if inconsistent_count > 0:
            bad_mask = (
                pd.to_numeric(non_null_series.astype(str).str.strip(), errors="coerce").isna()
                if inferred_dtype.startswith("numeric")
                else pd.to_datetime(non_null_series.astype(str).str.strip(), errors="coerce", format="mixed").isna()
            )
            bad_examples = non_null_series[bad_mask].astype(str).unique()[:3].tolist()
            sample_issues.append(f"{inconsistent_count} inconsistent value(s): {bad_examples}")

        if numeric_series is not None:
            valid_nums = numeric_series.dropna()
            col_lower = str(col).lower()
            is_non_neg_col = any(h in col_lower for h in NON_NEGATIVE_HINTS)
            neg_vals = valid_nums[valid_nums < 0]
            if len(neg_vals) > 0 and is_non_neg_col:
                negative_value_count = int(len(neg_vals))
                sample_issues.append(
                    f"{negative_value_count} negative value(s) in non-negative column"
                )
            elif len(neg_vals) > 0:
                negative_value_count = int(len(neg_vals))

            # IQR outlier detection for distributions with sufficient variance
            if len(valid_nums) >= 10 and valid_nums.nunique() >= 5:
                q1 = float(valid_nums.quantile(0.25))
                q3 = float(valid_nums.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outliers = valid_nums[(valid_nums < lower) | (valid_nums > upper)]
                    outlier_count = int(len(outliers))
                    if outlier_count > 0:
                        sample_issues.append(f"{outlier_count} IQR outlier(s)")

        col_invalid_total = invalid_numeric_count + negative_value_count + (
            inconsistent_count if inferred_dtype == "datetime" else 0
        )
        total_invalid_values += col_invalid_total
        total_outliers += outlier_count

        col_reports.append(
            ColumnQualityReport(
                column_name=str(col),
                inferred_dtype=inferred_dtype,
                non_null_count=non_null_count,
                missing_count=missing_count,
                completeness_pct=completeness_pct,
                unique_count=unique_count,
                invalid_numeric_count=invalid_numeric_count,
                negative_value_count=negative_value_count,
                outlier_count=outlier_count,
                inconsistent_type_count=inconsistent_count,
                sample_issues=sample_issues,
            )
        )

    total_cells = total_rows * total_columns
    overall_completeness = round(((total_cells - total_missing_cells) / total_cells) * 100.0, 2)

    notes: list[str] = []
    if duplicate_rows > 0:
        notes.append(f"Found {duplicate_rows} exact duplicate row(s).")
    if total_missing_cells > 0:
        notes.append(f"Detected {total_missing_cells} missing cell(s) across {total_columns} columns.")
    if total_invalid_values > 0:
        notes.append(f"Detected {total_invalid_values} invalid/inconsistent value(s).")
    if total_outliers > 0:
        notes.append(f"Detected {total_outliers} statistical outlier(s) via IQR.")
    if not notes:
        notes.append("No missing values, duplicates, invalid types, or IQR outliers detected.")

    return DatasetQualityReport(
        dataset_name=dataset_name,
        total_rows=total_rows,
        total_columns=total_columns,
        duplicate_rows=duplicate_rows,
        overall_completeness_pct=overall_completeness,
        total_missing_cells=total_missing_cells,
        total_invalid_values=total_invalid_values,
        total_outliers=total_outliers,
        columns=col_reports,
        summary_notes=notes,
    )


def analyze_table_quality(table_name: str, db_path: Path | str = DB_PATH) -> DatasetQualityReport:
    """Load a SQLite table into Pandas and compute its deterministic data-quality report."""
    safe_ident = table_name.replace('"', '""')
    with ro_session(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?;",
            (table_name,),
        ).fetchone()
        if not exists:
            raise ValueError(f"Table '{table_name}' does not exist.")
        df = pd.read_sql_query(f'SELECT * FROM "{safe_ident}";', conn)
    return analyze_dataframe_quality(df, dataset_name=table_name)


def quality_report_to_dataframe(report: DatasetQualityReport) -> pd.DataFrame:
    """Convert column-level quality metrics to a clean DataFrame for UI display and CSV export."""
    rows: list[dict[str, Any]] = []
    for c in report.columns:
        rows.append(
            {
                "Column": c.column_name,
                "Inferred Type": c.inferred_dtype,
                "Non-Null": c.non_null_count,
                "Missing": c.missing_count,
                "Completeness (%)": c.completeness_pct,
                "Unique Values": c.unique_count,
                "Invalid Numeric": c.invalid_numeric_count,
                "Negative Values": c.negative_value_count,
                "Type/Format Mismatches": c.inconsistent_type_count,
                "Outliers (IQR)": c.outlier_count,
                "Notes": "; ".join(c.sample_issues) if c.sample_issues else "Clean",
            }
        )
    return pd.DataFrame(rows)
