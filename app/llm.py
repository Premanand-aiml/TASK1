"""LLM factory.

Keeps the model configuration in one place and makes the agent work with any
OpenAI-compatible endpoint. If no ``LLM_API_KEY`` is configured, ``get_llm``
returns ``None`` and the rest of the app degrades gracefully to deterministic
logic (the graph still runs end-to-end with real Adzuna data).
"""

from __future__ import annotations

from functools import lru_cache

from langchain_openai import ChatOpenAI

from app.config import get_settings


@lru_cache(maxsize=2)
def get_llm(temperature: float = 0.0) -> ChatOpenAI | None:
    """Return a configured chat model, or ``None`` when no API key is set."""
    settings = get_settings()
    if not settings.llm_enabled:
        return None
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=temperature,
        timeout=90,
        max_retries=2,
        # OpenRouter recommends attribution headers; harmless for other providers.
        default_headers={
            "HTTP-Referer": "https://github.com/talent-market-scout",
            "X-Title": "Talent Market Scout Agent",
        },
    )
