"""Tests for LangGraph workflow routing, Demo Mode, retries, and Gemini error handling."""

from __future__ import annotations

from agents.graph import run_analytics_workflow
from agents.llm_client import LLMCallResult
from services.history_service import fetch_agent_logs, fetch_query_history, record_assistant_execution


def test_langgraph_routes_sql_question_in_demo_mode(test_env):
    resp = run_analytics_workflow(
        "What is the total revenue?",
        db_path=test_env["db_path"],
        force_demo_mode=True,
    )
    assert resp.execution_status == "success"
    assert resp.selected_agent == "SQL Analyst Agent"
    assert resp.sql_validation_status == "valid"
    assert resp.query_execution_status == "success"
    assert "intent_classification" in resp.workflow_nodes
    assert "schema_inspection" in resp.workflow_nodes
    assert "sql_generation" in resp.workflow_nodes
    assert "sql_validation" in resp.workflow_nodes
    assert "sql_execution" in resp.workflow_nodes
    assert "data_analysis" in resp.workflow_nodes
    assert "response_generator" in resp.workflow_nodes
    assert resp.row_count == 1
    assert resp.result_rows[0]["total_revenue"] > 0


def test_langgraph_routes_data_quality_question(test_env):
    resp = run_analytics_workflow(
        "Identify missing values and duplicate records.",
        db_path=test_env["db_path"],
        force_demo_mode=True,
    )
    assert resp.execution_status == "success"
    assert resp.selected_agent == "Data Quality Agent"
    assert resp.intent == "data_quality"
    assert "pandas_analysis" in resp.workflow_nodes
    assert resp.quality_report is not None
    assert resp.quality_report["duplicate_rows"] == 8


def test_langgraph_handles_gemini_failure_gracefully(test_env, monkeypatch):
    def _mock_fail(*args, **kwargs):
        return LLMCallResult(
            success=False,
            error_type="invalid_api_key",
            error_message="Gemini API authentication failed.",
        )

    monkeypatch.setattr("agents.router.call_gemini", _mock_fail)
    monkeypatch.setattr("agents.sql_agent.call_gemini", _mock_fail)
    monkeypatch.setattr("agents.data_analyst_agent.call_gemini", _mock_fail)

    # Custom question with failing API key fails cleanly without crashing
    resp_custom = run_analytics_workflow(
        "Show custom cohort retention by quarter",
        db_path=test_env["db_path"],
        api_key_override="FAKE_INVALID_KEY",
    )
    assert resp_custom.execution_status == "failed"
    assert "authentication failed" in resp_custom.error_message.lower()

    # Known demo question falls back cleanly when Gemini fails
    resp_fallback = run_analytics_workflow(
        "What is the total revenue?",
        db_path=test_env["db_path"],
        api_key_override="FAKE_INVALID_KEY",
    )
    assert resp_fallback.execution_status == "success"
    assert resp_fallback.result_rows[0]["total_revenue"] > 0


def test_langgraph_bounded_sql_retry_on_invalid_sql(test_env, monkeypatch):
    calls = {"n": 0}

    def _mock_sql_gen(system_prompt, user_prompt, api_key, model_name, temperature=0.0):
        calls["n"] += 1
        if calls["n"] == 1:
            # First attempt returns invalid/unsafe SQL
            return LLMCallResult(success=True, content="DROP TABLE orders;")
        # Second attempt (after retry feedback) returns valid SQL
        return LLMCallResult(success=True, content="SELECT COUNT(*) AS cnt FROM orders;")

    monkeypatch.setattr(
        "agents.router.call_gemini",
        lambda *a, **kw: LLMCallResult(success=True, content="sql_analytics"),
    )
    monkeypatch.setattr("agents.sql_agent.call_gemini", _mock_sql_gen)
    monkeypatch.setattr(
        "agents.data_analyst_agent.call_gemini",
        lambda *a, **kw: LLMCallResult(success=True, content="There are 1,200 orders."),
    )

    resp = run_analytics_workflow(
        "Count all orders",
        db_path=test_env["db_path"],
        api_key_override="TEST_KEY",
        max_retries=2,
    )
    assert resp.execution_status == "success"
    assert resp.retry_count == 1
    assert "sql_retry" in resp.workflow_nodes
    assert resp.result_rows[0]["cnt"] >= 1000


def test_history_and_logs_persistence_no_secrets(test_env):
    db_path = test_env["db_path"]
    resp = run_analytics_workflow(
        "What is the average order value?",
        db_path=db_path,
        force_demo_mode=True,
    )
    record_assistant_execution(resp, db_path=db_path)

    hist = fetch_query_history(limit=10, db_path=db_path)
    logs = fetch_agent_logs(limit=10, db_path=db_path)
    assert not hist.empty
    assert not logs.empty
    assert "What is the average order value?" in hist["question"].tolist()
    assert "GEMINI_API_KEY" not in logs.to_string()
