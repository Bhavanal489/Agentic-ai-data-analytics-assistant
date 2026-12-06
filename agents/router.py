"""Intent classification, database schema inspection, and conditional routing nodes."""

from __future__ import annotations

from agents.llm_client import call_gemini
from agents.prompts import INTENT_SYSTEM_PROMPT, match_demo_query
from agents.state import AnalyticsAgentState
from config import DB_PATH, QUALITY_TEST_TABLE
from services.doc_retrieval_service import retrieve_relevant_doc_context
from tools.schema_tool import format_schema_for_prompt, get_database_schema_summary

QUALITY_KEYWORDS = (
    "missing value",
    "missing values",
    "null",
    "duplicate",
    "duplicates",
    "data quality",
    "completeness",
    "outlier",
    "outliers",
    "invalid value",
    "invalid values",
    "inconsistent",
    "profile",
    "profiling",
    "imperfect",
    "dq_imperfect",
)


def intent_classification_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Classify the user's question into sql_analytics or data_quality."""
    question = state["question"]
    mode = state.get("mode", "demo_mode")
    nodes = list(state.get("workflow_nodes", []))
    nodes.append("intent_classification")
    tools = list(state.get("tool_calls", []))

    q_lower = question.lower()
    demo_match = match_demo_query(question)

    if any(kw in q_lower for kw in QUALITY_KEYWORDS):
        intent = "data_quality"
    elif mode == "live_ai" and state.get("api_key"):
        llm_res = call_gemini(
            system_prompt=INTENT_SYSTEM_PROMPT,
            user_prompt=f"User question: {question}",
            api_key=state["api_key"],
            model_name=state.get("model_name", "gemini-2.5-flash"),
            temperature=0.0,
        )
        tools.append("gemini_llm.classify_intent")
        if llm_res.success and "data_quality" in llm_res.content.lower():
            intent = "data_quality"
        elif demo_match:
            intent = demo_match["intent"]
        else:
            intent = "sql_analytics"
    elif demo_match:
        intent = demo_match["intent"]
    else:
        intent = "sql_analytics"

    selected_agent = "Data Quality Agent" if intent == "data_quality" else "SQL Analyst Agent"
    return {
        **state,
        "intent": intent,
        "selected_agent": selected_agent,
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def schema_inspection_node(state: AnalyticsAgentState) -> AnalyticsAgentState:
    """Inspect active SQLite tables, foreign keys, and relevant uploaded documentation."""
    db_path = state.get("db_path", str(DB_PATH))
    question = state["question"]
    include_qt = state.get("intent") == "data_quality" or QUALITY_TEST_TABLE in question.lower()

    nodes = list(state.get("workflow_nodes", []))
    nodes.append("schema_inspection")
    tools = list(state.get("tool_calls", []))

    schemas = get_database_schema_summary(db_path=db_path, include_quality_test=include_qt)
    tools.append("schema_tool.get_database_schema_summary")

    doc_context = ""
    try:
        doc_context = retrieve_relevant_doc_context(question, db_path=db_path)
        if doc_context:
            tools.append("doc_retrieval_service.retrieve_relevant_doc_context")
    except Exception:
        doc_context = ""

    schema_context = format_schema_for_prompt(schemas, doc_context=doc_context)
    tables_inspected = [s.table_name for s in schemas]

    return {
        **state,
        "tables_inspected": tables_inspected,
        "schema_context": schema_context,
        "doc_context": doc_context,
        "workflow_nodes": nodes,
        "tool_calls": tools,
    }


def route_after_schema(state: AnalyticsAgentState) -> str:
    """Conditional LangGraph router dispatching to SQL Analyst or Data Quality Agent."""
    if state.get("intent") == "data_quality":
        return "data_quality_analyst"
    return "sql_analyst"
