"""Gemini LLM integration via LangChain with robust error handling and no secret leakage."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI


@dataclass
class LLMCallResult:
    """Structured result returned by Gemini calls."""

    success: bool
    content: str = ""
    error_type: str = ""
    error_message: str = ""


def _classify_llm_error(exc: Exception) -> tuple[str, str]:
    """Map raw SDK/HTTP exceptions into clean, user-safe diagnostics."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key" in lower or "api key" in lower or "401" in lower or "403" in lower or "permission_denied" in lower:
        return (
            "invalid_api_key",
            "Gemini API authentication failed. Please verify your GEMINI_API_KEY in Settings or .env.",
        )
    if "429" in lower or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return (
            "rate_limit",
            "Gemini API rate limit or free-tier quota exceeded. Wait briefly and retry, or use Demo Mode.",
        )
    if "404" in lower or "not found" in lower or "model" in lower and "not supported" in lower:
        return (
            "model_error",
            "Configured Gemini model is unavailable. Try switching to 'gemini-2.5-flash' in Settings.",
        )
    if "timeout" in lower or "connect" in lower or "dns" in lower or "network" in lower or "getaddrinfo" in lower:
        return (
            "connection_error",
            "Unable to reach Gemini API due to a network/connection error. Non-AI features and Demo Mode remain fully available.",
        )
    return ("llm_error", f"Gemini API error: {msg[:240]}")


def call_gemini(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    model_name: str,
    temperature: float = 0.0,
) -> LLMCallResult:
    """Invoke Gemini through LangChain's ChatGoogleGenerativeAI with safe error handling."""
    if not api_key or not api_key.strip():
        return LLMCallResult(
            success=False,
            error_type="missing_api_key",
            error_message="GEMINI_API_KEY is not configured.",
        )

    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key.strip(),
            temperature=temperature,
            max_retries=1,
            timeout=25,
        )
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        content = response.content
        if isinstance(content, list):
            parts = [
                part.get("text", str(part)) if isinstance(part, dict) else str(part)
                for part in content
            ]
            text = "\n".join(parts).strip()
        else:
            text = str(content or "").strip()

        if not text:
            return LLMCallResult(
                success=False,
                error_type="empty_response",
                error_message="Gemini returned an empty response.",
            )
        return LLMCallResult(success=True, content=text)
    except Exception as exc:
        err_type, err_msg = _classify_llm_error(exc)
        return LLMCallResult(success=False, error_type=err_type, error_message=err_msg)
