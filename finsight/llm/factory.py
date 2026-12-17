from __future__ import annotations

from ..config import Settings
from ..store import Store
from .base import LLM
from .offline import OfflineLLM


def make_llm(settings: Settings, store: Store | None = None, api_key: str | None = None,
             models: list[str] | None = None) -> LLM:
    """OpenRouter when a key is available (settings or a visitor's session key), otherwise offline."""
    key = (api_key or settings.openrouter_api_key).strip()
    if settings.offline or not key:
        return OfflineLLM()
    from .openrouter import OpenRouterLLM

    return OpenRouterLLM(key, list(models or settings.models), settings.fallback_model, store=store)
