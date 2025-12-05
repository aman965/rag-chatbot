"""
LLM Provider Factory

Factory function to create the appropriate LLM provider based on configuration.
Supports seamless switching between local (Ollama) and cloud (OpenAI) providers.

Usage:
    from src.llm import get_llm_provider

    # Uses LLM_PROVIDER env variable to determine which provider
    llm = get_llm_provider()
    response = llm.generate("What is Section 54?")

Configuration via .env:
    LLM_PROVIDER=local          # or "openai"
    LOCAL_LLM_URL=http://localhost:11434
    LOCAL_LLM_MODEL=llama2
    OPENAI_API_KEY=your-key
    OPENAI_MODEL=gpt-3.5-turbo
"""

import os
from typing import Optional

from dotenv import load_dotenv

from .base import BaseLLMProvider
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider


# Load environment variables
load_dotenv()


def get_llm_provider(
    provider_type: Optional[str] = None,
    **kwargs
) -> BaseLLMProvider:
    """
    Get the configured LLM provider.

    Args:
        provider_type: Override provider type ("local" or "openai")
                      If None, uses LLM_PROVIDER env variable
        **kwargs: Additional arguments to pass to the provider

    Returns:
        Configured LLM provider instance

    Raises:
        ValueError: If provider type is invalid or required config is missing

    Examples:
        # Use default from .env
        llm = get_llm_provider()

        # Force specific provider
        llm = get_llm_provider("local")
        llm = get_llm_provider("openai")

        # Override settings
        llm = get_llm_provider("local", model="mistral")
    """
    provider = provider_type or os.getenv("LLM_PROVIDER", "local")
    provider = provider.lower().strip()

    if provider in ("local", "ollama"):
        return _create_ollama_provider(**kwargs)
    elif provider == "openai":
        return _create_openai_provider(**kwargs)
    else:
        raise ValueError(
            f"Unknown LLM provider: {provider}. "
            f"Supported providers: 'local' (Ollama), 'openai'"
        )


def _create_ollama_provider(**kwargs) -> OllamaProvider:
    """Create and configure Ollama provider."""
    base_url = kwargs.get("base_url") or os.getenv(
        "LOCAL_LLM_URL", "http://localhost:11434"
    )
    model = kwargs.get("model") or os.getenv("LOCAL_LLM_MODEL", "llama2")
    timeout = kwargs.get("timeout", 120.0)

    return OllamaProvider(
        base_url=base_url,
        model=model,
        timeout=timeout
    )


def _create_openai_provider(**kwargs) -> OpenAIProvider:
    """Create and configure OpenAI provider."""
    api_key = kwargs.get("api_key") or os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OpenAI API key is required. "
            "Set OPENAI_API_KEY in .env or pass api_key parameter."
        )

    model = kwargs.get("model") or os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    organization = kwargs.get("organization") or os.getenv("OPENAI_ORGANIZATION")

    return OpenAIProvider(
        api_key=api_key,
        model=model,
        organization=organization
    )


def get_available_providers() -> dict:
    """
    Check which providers are available and properly configured.

    Returns:
        Dict with provider names and their availability status
    """
    status = {
        "local": False,
        "openai": False
    }

    # Check Ollama
    try:
        ollama = _create_ollama_provider()
        status["local"] = ollama.health_check()
    except Exception:
        pass

    # Check OpenAI
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            openai = _create_openai_provider(api_key=api_key)
            status["openai"] = openai.health_check()
    except Exception:
        pass

    return status


# Convenience function for quick testing
def quick_test():
    """Quick test of the configured LLM provider."""
    print("Testing LLM Provider...")
    print(f"Provider: {os.getenv('LLM_PROVIDER', 'local')}")

    try:
        llm = get_llm_provider()
        print(f"Using: {llm.provider_name} / {llm.model_name}")

        if llm.health_check():
            print("Health check: PASSED")

            response = llm.generate("Say 'Hello, RAG System!' in one line.")
            print(f"Response: {response.content}")
            print(f"Tokens used: {response.usage}")
        else:
            print("Health check: FAILED")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    quick_test()
