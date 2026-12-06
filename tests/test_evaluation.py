"""Tests for deterministic evaluation logic and strict structured comparisons."""

from __future__ import annotations

from scripts.evaluate_agent import compare_structured_values, run_deterministic_sql_evaluation


def test_structured_comparison_rejects_mismatches():
    # Q11 scenario: 16 spike days expected vs 15 actual MUST FAIL
    expected_q11 = {
        "spike_count": 16,
        "spike_days": [{"order_date": f"2025-01-{i:02d}", "daily_revenue": 1000.0} for i in range(1, 17)],
    }
    actual_q11_truncated = {
        "spike_count": 15,
        "spike_days": [{"order_date": f"2025-01-{i:02d}", "daily_revenue": 1000.0} for i in range(1, 16)],
    }
    assert compare_structured_values(expected_q11, actual_q11_truncated) is False

    # Q16 scenario: dict vs scalar or mismatched values MUST FAIL
    expected_q16 = {"total_paid": 8067354.5, "total_items": 8067354.5}
    assert compare_structured_values(expected_q16, 8067354.5) is False
    assert compare_structured_values(expected_q16, {"total_paid": 8067354.5, "total_items": 8000000.0}) is False
    assert compare_structured_values(expected_q16, {"total_paid": 8067354.5, "total_items": 8067354.5}) is True


def test_deterministic_evaluation_suite_passes_on_clean_db(test_env):
    report = run_deterministic_sql_evaluation(
        db_path=test_env["db_path"],
        csv_dir=test_env["csv_dir"],
    )
    assert report["total_questions"] == 16
    assert report["passed_questions"] == 16
    assert report["unsafe_sql_rejected"] == report["unsafe_sql_total"]
    assert report["dq_detection_passed"] is True
    q11 = next(r for r in report["question_results"] if r["id"] == "Q11")
    assert q11["expected_value"]["spike_count"] == q11["actual_value"]["spike_count"]
    assert q11["status"] == "PASS"
    q16 = next(r for r in report["question_results"] if r["id"] == "Q16")
    assert q16["expected_value"] == q16["actual_value"]
    assert q16["status"] == "PASS"
