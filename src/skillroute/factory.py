"""Select the provider at application composition time."""

from collections.abc import Callable

import httpx

from skillroute.llm import LLMClient
from skillroute.ollama import OllamaClient
from skillroute.settings import Settings


class UnsupportedProviderError(ValueError):
    """The selected provider has no supported adapter."""


def create_llm_client(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    openrouter: Callable[[Settings], LLMClient] | None = None,
) -> LLMClient:
    if settings.llm_provider == "ollama":
        if not settings.llm_model:
            raise ValueError("LLM_MODEL is required for Ollama")
        return OllamaClient(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            transport=transport,
            think=settings.ollama_think,
        )
    if settings.llm_provider != "openrouter" or openrouter is None:
        raise UnsupportedProviderError("Only local Ollama is implemented")
    if not settings.llm_model:
        raise ValueError("LLM_MODEL is required for OpenRouter")
    key = settings.openrouter_api_key
    if key is None or not key.get_secret_value().strip():
        raise ValueError("OPENROUTER_API_KEY is required for OpenRouter")
    if settings.llm_base_url.scheme != "https":
        raise ValueError("OpenRouter requires an HTTPS endpoint")
    return openrouter(settings)
