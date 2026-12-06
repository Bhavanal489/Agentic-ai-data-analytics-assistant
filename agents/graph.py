"""Compiled LangGraph StateGraph orchestrating the multi-agent analytics workflow."""

from __future__ import annotations

import time
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from agents.data_analyst_agent import (
    ai_explanation_node,
    data_analysis_node,
    response_generator_node,
    visualization_node,
)
from agents.data_quality_agent import data_quality_node
from agents.router import (
    intent_classification_node,
    route_after_schema,
    schema_inspection_node,
)
from agents.sql_agent import (
    route_after_sql_execution,
    route_after_sql_validation,
    sql_execution_node,
    sql_generation_node,
    sql_retry_node,
    sql_validation_node,
)
from agents.state import AnalyticsAgentState
from config import (
    DB_PATH,
    MAX_AGENT_RETRIES,
    get_gemini_api_key,
    get_gemini_model,
)
from models import AssistantResponse


def build_analytics_graph():
    """Construct and compile the stateful LangGraph workflow."""
    graph = StateGraph(AnalyticsAgentState)

    # Register workflow nodes
    graph.add_node("intent_classification", intent_classification_node)
    graph.add_node("schema_inspection", schema_inspection_node)
    graph.add_node("sql_generation", sql_generation_node)
    graph.add_node("sql_validation", sql_validation_node)
    graph.add_node("sql_retry", sql_retry_node)
    graph.add_node("sql_execution", sql_execution_node)
    graph.add_node("pandas_analysis", data_quality_node)
    graph.add_node("data_analysis", data_analysis_node)
    graph.add_node("visualization", visualization_node)
    graph.add_node("ai_explanation", ai_explanation_node)
    graph.add_node("response_generator", response_generator_node)

    # Define workflow edges & conditional routing
    graph.add_edge(START, "intent_classification")
    graph.add_edge("intent_classification", "schema_inspection")

    graph.add_conditional_edges(
        "schema_inspection",
        route_after_schema,
        {
            "sql_analyst": "sql_generation",
            "data_quality_analyst": "pandas_analysis",
        },
    )

    graph.add_edge("sql_generation", "sql_validation")
    graph.add_conditional_edges(
        "sql_validation",
        route_after_sql_validation,
        {
            "sql_execution": "sql_execution",
            "sql_retry": "sql_retry",
            "response_generator": "response_generator",
        },
    )
    graph.add_edge("sql_retry", "sql_generation")

    graph.add_conditional_edges(
        "sql_execution",
        route_after_sql_execution,
        {
            "data_analysis": "data_analysis",
            "sql_retry": "sql_retry",
            "response_generator": "response_generator",
        },
    )

    graph.add_edge("pandas_analysis", "data_analysis")
    graph.add_edge("data_analysis", "visualization")
    graph.add_edge("visualization", "ai_explanation")
    graph.add_edge("ai_explanation", "response_generator")
    graph.add_edge("response_generator", END)

    return graph.compile()


ANALYTICS_GRAPH = build_analytics_graph()


def run_analytics_workflow(
    question: str,
    db_path: Path | str = DB_PATH,
    force_demo_mode: bool = False,
    api_key_override: str | None = None,
    model_override: str | None = None,
    target_table: str = "",
    max_retries: int = MAX_AGENT_RETRIES,
) -> AssistantResponse:
    """Invoke the compiled LangGraph workflow and return a structured AssistantResponse."""
    resolved_key = "" if force_demo_mode else get_gemini_api_key(api_key_override)
    mode = "live_ai" if resolved_key else "demo_mode"
    model_name = get_gemini_model(model_override)

    initial_state: AnalyticsAgentState = {
        "question": question.strip(),
        "db_path": str(db_path),
        "mode": mode,
        "api_key": resolved_key,
        "model_name": model_name,
        "target_table": target_table,
        "workflow_nodes": [],
        "tool_calls": [],
        "limitations": [],
        "retry_count": 0,
        "max_retries": max_retries,
        "start_time": time.perf_counter(),
    }

    final_state = ANALYTICS_GRAPH.invoke(initial_state)
    return AssistantResponse(**final_state["final_response"])
