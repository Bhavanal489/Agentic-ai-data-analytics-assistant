"""SQL Analyst Agent nodes: SQL generation, SQLGlot validation, bounded retries, and read-only execution."""

from __future__ import annotations

from agents.llm_client import call_gemini
from agents.prompts import (
    SQL_CORRECTION_SYSTEM_PROMPT,
    SQL_GENERATION_SYSTEM_PROMPT,
    match_demo_query,
)
from agents.state import AnalyticsAgentState
from config import DB_PATH, MAX_QUERY_ROWS, QUERY_TIMEOUT_SECONDS
from tools.schema_tool import list_tables
from tools.sql_executor import execute_readonly_sql
from tools.sql_validator import strip_markdown_sql_fences, validate_sql


def sql_generation_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Generate SQL via Gemini (Live AI) or deterministic Demo Mode query templates."""
    question = state["question"]
    mode = state.get("mode", "demo_mode")
    retry_count = int(state.get("retry_count", 0))
    schema_context = state.get("schema_context", "")

    nodes = list(state.get("workflow_nodes", []))
    nodes.append("sql_generation")
    tools = list(state.get("tool_calls", []))

    if mode == "live_ai" and state.get("api_key"):
        if retry_count > 0:
            prev_sql = state.get("generated_sql", "")
            prev_err = state.get("sql_validation_error") or state.get("error_message") or "Unknown error"
            user_prompt = (
                f"{schema_context}\n\n"
                f"User Question: {question}\n\n"
                f"Previous SQL:\n{prev_sql}\n\n"
                f"Error encountered:\n{prev_err}\n\n"
                "Please provide the corrected SQLite SELECT query only."
            )
            llm_res = call_gemini(
                system_prompt=SQL_CORRECTION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                api_key=state["api_key"],
                model_name=state.get("model_name", "gemini-2.5-flash"),
                temperature=0.0,
            )
            tools.append("gemini_llm.correct_sql")
        else:
            user_prompt = (
                f"{schema_context}\n\n"
                f"User Question: {question}\n\n"
                "Generate a single read-only SQLite SELECT query:"
            )
            llm_res = call_gemini(
                system_prompt=SQL_GENERATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                api_key=state["api_key"],
                model_name=state.get("model_name", "gemini-2.5-flash"),
                temperature=0.0,
            )
            tools.append("gemini_llm.generate_sql")

        if llm_res.success:
            sql = strip_markdown_sql_fences(llm_res.content)
            return {
                **state,
                "generated_sql": sql,
                "error_message": "",
                "workflow_nodes": nodes,
                "tool_calls": tools,
            }

        # Gemini failed -> record honest error and fall back ONLY if exact demo question matched
        demo_match = match_demo_query(question)
        if demo_match and demo_match["sql"]:
            limitations = list(state.get("limitations", []))
            limitations.append(
                f"Live Gemini call failed ({llm_res.error_message}); executed deterministic Demo Mode fallback SQL instead."
            )
            return {
                **state,
                "mode": "demo_mode",
                "generated_sql": demo_match["sql"],
                "limitations": limitations,
                "workflow_nodes": nodes,
                "tool_calls": tools,
            }

        return {
            **state,
            "generated_sql": "",
            "sql_validation_status": "invalid",
            "sql_validation_error": llm_res.error_message,
            "error_message": llm_res.error_message,
            "execution_status": "failed",
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    # Demo Mode without Gemini API key
    demo_match = match_demo_query(question)
    if demo_match and demo_match["sql"]:
        tools.append("demo_catalog.match_query")
        return {
            **state,
            "generated_sql": demo_match["sql"],
            "error_message": "",
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    return {
        **state,
        "generated_sql": "",
        "sql_validation_status": "not_applicable",
        "query_execution_status": "not_applicable",
        "error_message": (
            "Demo Mode only executes predefined analytical templates. "
            "Select one of the suggested questions below, or configure GEMINI_API_KEY in Settings for custom natural-language SQL generation."
        ),
        "execution_status": "failed",
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def sql_validation_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Validate generated SQL using SQLGlot AST inspection and read-only policy."""
    sql = state.get("generated_sql", "")
    db_path = state.get("db_path", str(DB_PATH))
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("sql_validation")
    tools = list(state.get("tool_calls", []))

    if not sql.strip():
        return {
            **state,
            "sql_validation_status": "invalid",
            "sql_validation_error": state.get("error_message") or "No SQL query was generated.",
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    allowed_tables = set(list_tables(db_path=db_path, include_quality_test=True, include_internal=False))
    validation = validate_sql(sql, max_rows=MAX_QUERY_ROWS, allowed_tables=allowed_tables)
    tools.append("sql_validator.validate_sql")

    if validation.is_valid:
        return {
            **state,
            "generated_sql": validation.normalized_sql,
            "sql_validation_status": "valid",
            "sql_validation_error": "",
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    return {
        **state,
        "sql_validation_status": "invalid",
        "sql_validation_error": validation.error_message,
        "error_message": validation.error_message,
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def sql_retry_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Increment retry counter before looping back to sql_generation."""
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("sql_retry")
    return {
        **state,
        "retry_count": int(state.get("retry_count", 0)) + 1,
        "workflow_nodes": nodes,
    }


def route_after_sql_validation(state: AnalyticsAgentState) -> str:
    """Route valid SQL to execution, or retry in Live AI mode up to max_retries."""
    if state.get("sql_validation_status") == "valid":
        return "sql_execution"
    if (
        state.get("mode") == "live_ai"
        and state.get("generated_sql", "").strip()
        and int(state.get("retry_count", 0)) < int(state.get("max_retries", 2))
    ):
        return "sql_retry"
    return "response_generator"


def sql_execution_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Execute validated read-only SQL against SQLite."""
    sql = state.get("generated_sql", "")
    db_path = state.get("db_path", str(DB_PATH))
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("sql_execution")
    tools = list(state.get("tool_calls", []))

    exec_res = execute_readonly_sql(
        sql,
        db_path=db_path,
        max_rows=MAX_QUERY_ROWS,
        timeout_seconds=QUERY_TIMEOUT_SECONDS,
    )
    tools.append("sql_executor.execute_readonly_sql")

    if exec_res.success:
        limitations = list(state.get("limitations", []))
        if exec_res.truncated:
            limitations.append(f"Result rows were capped at {MAX_QUERY_ROWS} rows for safety and UI responsiveness.")
        if exec_res.row_count == 0:
            limitations.append("Query executed successfully but returned 0 matching rows.")
        return {
            **state,
            "query_execution_status": "success",
            "result_columns": exec_res.columns,
            "result_rows": exec_res.rows,
            "row_count": exec_res.row_count,
            "truncated": exec_res.truncated,
            "limitations": limitations,
            "error_message": "",
            "execution_status": "success",
            "workflow_nodes": nodes,
            "tool_calls": tools,
        }

    return {
        **state,
        "query_execution_status": "failed",
        "error_message": exec_res.error_message,
        "execution_status": "failed",
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def route_after_sql_execution(state: AnalyticsAgentState) -> str:
    """Route successful SQL execution to data analysis, or retry on error."""
    if state.get("query_execution_status") == "success":
        return "data_analysis"
    if (
        state.get("mode") == "live_ai"
        and int(state.get("retry_count", 0)) < int(state.get("max_retries", 2))
    ):
        return "sql_retry"
    return "response_generator"
