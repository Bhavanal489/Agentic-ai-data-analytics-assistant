"""Main Streamlit entrypoint for the Agentic AI-Powered Data Analytics Assistant."""

from __future__ import annotations

import streamlit as st

from config import APP_TITLE, DB_PATH, get_gemini_api_key, get_gemini_model
from database import ensure_database_initialized

# Initialize browser tab config and light-only layout
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ensure SQLite database and synthetic dataset exist on first launch
try:
    ensure_database_initialized(DB_PATH)
except Exception as exc:
    st.error(
        f"Failed to initialize the local SQLite database: {exc}",
        title="Database initialization error",
    )
    st.stop()

# Initialize shared session state in one place
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "api_key_override" not in st.session_state:
    st.session_state.api_key_override = ""
if "model_override" not in st.session_state:
    st.session_state.model_override = ""
if "eval_report" not in st.session_state:
    st.session_state.eval_report = None

# Define multipage navigation in sidebar
pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview",
        icon=":material/dashboard:",
        default=True,
        help="Interactive e-commerce KPIs, revenue trends, and category analytics powered by live SQL queries.",
    ),
    st.Page(
        "app_pages/assistant.py",
        title="AI Analytics Assistant",
        icon=":material/smart_toy:",
        help="Ask natural-language analytics questions orchestrated by LangGraph, SQLGlot, and Gemini or Demo Mode.",
    ),
    st.Page(
        "app_pages/datasets.py",
        title="Dataset Manager",
        icon=":material/upload_file:",
        help="Inspect the built-in synthetic dataset, upload custom CSV files, and manage reference docs.",
    ),
    st.Page(
        "app_pages/data_quality.py",
        title="Data Quality",
        icon=":material/verified:",
        help="Run deterministic Pandas data-quality profiling for missing values, duplicates, types, and outliers.",
    ),
    st.Page(
        "app_pages/database_explorer.py",
        title="Database Explorer",
        icon=":material/database:",
        help="Browse SQLite tables, schemas, primary/foreign keys, and execute safe read-only SQL queries.",
    ),
    st.Page(
        "app_pages/query_history.py",
        title="Query History",
        icon=":material/history:",
        help="Review past user questions, generated SQL queries, results, and execution timings.",
    ),
    st.Page(
        "app_pages/execution_logs.py",
        title="Agent Execution Logs",
        icon=":material/terminal:",
        help="Inspect LangGraph workflow nodes, agent routing, tool calls, retries, and error diagnostics.",
    ),
    st.Page(
        "app_pages/evaluation.py",
        title="Evaluation Report",
        icon=":material/assessment:",
        help="Run 16 deterministic SQL correctness checks, unsafe SQL rejection tests, and data-quality benchmarks.",
    ),
    st.Page(
        "app_pages/settings.py",
        title="Settings",
        icon=":material/settings:",
        help="Configure your optional Gemini API key, select free-tier models, and view setup instructions.",
    ),
]

page = st.navigation(pages, position="sidebar")

# Shared sidebar status badge
with st.sidebar:
    st.divider()
    active_key = get_gemini_api_key(st.session_state.api_key_override)
    active_model = get_gemini_model(st.session_state.model_override)
    if active_key:
        st.success(f"Live AI Mode · `{active_model}`", icon=":material/auto_awesome:")
    else:
        st.info("Demo Mode (No API key)", icon=":material/play_circle:")
    st.caption("Main dataset: Synthetic e-commerce demo data (seed 42).")

# Render active page title once in entrypoint
st.title(page.title, icon=page.icon, anchor=False)
page.run()
