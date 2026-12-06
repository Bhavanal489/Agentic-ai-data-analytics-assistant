"""Settings page: Configure optional Gemini API key, model selection, and setup guide."""

from __future__ import annotations

import streamlit as st

from agents.llm_client import call_gemini
from config import (
    SUPPORTED_GEMINI_MODELS,
    get_gemini_api_key,
    get_gemini_model,
)

st.caption("Configure optional Gemini API access for Live AI Mode. All core analytics, SQL, and Demo Mode features work without an API key.")

current_key = get_gemini_api_key(st.session_state.get("api_key_override"))
current_model = get_gemini_model(st.session_state.get("model_override"))

with st.container(border=True):
    st.subheader("Gemini API & Model Configuration")
    with st.form("gemini_settings_form"):
        key_input = st.text_input(
            "GEMINI_API_KEY (stored in browser session only, never written to logs or repo)",
            value=st.session_state.get("api_key_override", ""),
            type="password",
            placeholder="Paste your Google AI Studio Gemini API key...",
        )
        model_options = list(dict.fromkeys([current_model, *SUPPORTED_GEMINI_MODELS]))
        model_choice = st.selectbox(
            "Gemini model (free-tier compatible)",
            options=model_options,
            index=model_options.index(current_model),
        )
        custom_model = st.text_input(
            "Or enter custom Gemini model ID (optional)",
            value="",
            placeholder="e.g., gemini-2.5-flash",
        )
        submitted = st.form_submit_button("Apply session settings", icon=":material/save:", type="primary")

        if submitted:
            st.session_state.api_key_override = key_input.strip()
            st.session_state.model_override = custom_model.strip() or model_choice
            st.success("Updated session AI configuration.")
            st.rerun()

    col_test, col_clear = st.columns([1, 1])
    with col_test:
        if st.button("Test Gemini connection", icon=":material/network_check:", disabled=not bool(current_key)):
            with st.spinner("Testing Gemini API connectivity..."):
                res = call_gemini(
                    system_prompt="Reply with OK.",
                    user_prompt="Health check",
                    api_key=current_key,
                    model_name=current_model,
                )
            if res.success:
                st.success(f"Connected to `{current_model}` successfully.")
            else:
                st.error(res.error_message)
    with col_clear:
        if st.button("Switch back to Demo Mode (clear session key)", icon=":material/restart_alt:"):
            st.session_state.api_key_override = ""
            st.rerun()

with st.container(border=True):
    st.subheader("How to configure GEMINI_API_KEY locally (.env)")
    st.markdown(
        """
1. Obtain a free-tier API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` in your project root folder.
3. Set your key and preferred model in `.env`:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
4. Restart Streamlit (or paste the key above for the current browser session).
5. **Security note:** `.env` is listed in `.gitignore` and is never logged or committed to GitHub.
        """
    )
