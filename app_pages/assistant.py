"""AI Analytics Assistant page: Natural-language analytics chat orchestrated by LangGraph."""

from __future__ import annotations

import uuid

import streamlit as st

from agents.graph import run_analytics_workflow
from agents.prompts import DEMO_QUERIES
from config import get_gemini_api_key, get_gemini_model
from models import AssistantResponse
from services.history_service import record_assistant_execution
from ui_helpers import render_assistant_response_card

active_key = get_gemini_api_key(st.session_state.get("api_key_override"))
active_model = get_gemini_model(st.session_state.get("model_override"))

with st.container(horizontal=True, vertical_alignment="center"):
    if active_key:
        st.caption(
            f"Live AI Mode enabled (`{active_model}`) · LangGraph routes questions to SQL Analyst or Data Quality Agent."
        )
    else:
        st.caption(
            "Demo Mode active (no GEMINI_API_KEY) · Click any suggested analytical question below to execute real SQL/Pandas workflows."
        )
    if st.button(
        "Clear chat",
        icon=":material/delete_sweep:",
        type="tertiary",
        key="clear_chat_btn",
    ):
        st.session_state.chat_messages = []
        st.rerun()

# Suggested questions quick launcher
with st.expander("Suggested analytical questions (click to run)", expanded=not bool(st.session_state.chat_messages)):
    cols = st.columns(3, gap="small")
    clicked_question = None
    for idx, item in enumerate(DEMO_QUERIES):
        q_text = item["question"]
        with cols[idx % 3]:
            if st.button(
                q_text,
                key=f"demo_q_{idx}",
                width="stretch",
            ):
                clicked_question = q_text

# Render existing chat history
for msg in st.session_state.chat_messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            resp = AssistantResponse(**msg["response"])
            render_assistant_response_card(resp, key_prefix=f"hist_{msg['id']}")

# Chat input
typed_prompt = st.chat_input("Ask a question about your database or data quality...")
prompt = clicked_question or typed_prompt

if prompt:
    st.session_state.chat_messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running LangGraph multi-agent workflow..."):
            resp = run_analytics_workflow(
                question=prompt,
                api_key_override=st.session_state.get("api_key_override"),
                model_override=st.session_state.get("model_override"),
            )
            record_assistant_execution(resp)

        msg_id = uuid.uuid4().hex
        render_assistant_response_card(resp, key_prefix=f"live_{msg_id}")
        st.session_state.chat_messages.append(
            {"id": msg_id, "role": "assistant", "response": resp.model_dump()}
        )
