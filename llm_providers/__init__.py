"""
StockMood - LLM Provider Package
Pluggable LLM provider abstraction.
"""

from llm_providers.base import BaseLLMProvider
from llm_providers.gemini import GeminiProvider
from llm_providers.openai_provider import OpenAIProvider


def get_provider(provider_name: str, **kwargs) -> BaseLLMProvider:
    """
    Factory function to get an LLM provider by name.

    Args:
        provider_name: "gemini" | "openai" | "anthropic"
        **kwargs: Provider-specific config (api_key, model, etc.)

    Returns:
        An instance of BaseLLMProvider
    """
    providers = {
        "gemini": GeminiProvider,
        "openai": OpenAIProvider,
    }

    provider_cls = providers.get(provider_name.lower())
    if provider_cls is None:
        available = ", ".join(providers.keys())
        raise ValueError(
            f"Unknown LLM provider: '{provider_name}'. Available: {available}"
        )

    return provider_cls(**kwargs)


__all__ = ["BaseLLMProvider", "GeminiProvider", "OpenAIProvider", "get_provider"]
