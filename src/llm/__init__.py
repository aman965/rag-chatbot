# LLM Provider Abstraction
# Supports switching between local (Ollama) and OpenAI

from .factory import get_llm_provider
from .base import BaseLLMProvider

__all__ = ["get_llm_provider", "BaseLLMProvider"]
