"""
Base LLM Provider Interface

All LLM providers (Ollama, OpenAI, etc.) must implement this interface.
This allows seamless switching between providers via configuration.
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Standard response from any LLM provider."""
    content: str
    model: str
    provider: str
    usage: Optional[Dict[str, int]] = None  # tokens used
    raw_response: Optional[Any] = None


class BaseLLMProvider(ABC):
    """
    Abstract base class for LLM providers.

    Implement this interface to add support for new LLM providers.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the name of the provider (e.g., 'ollama', 'openai')."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name of the model being used."""
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """
        Generate a response from the LLM.

        Args:
            prompt: The user prompt/query
            system_prompt: Optional system instructions
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse with the generated content
        """
        pass

    @abstractmethod
    def generate_with_context(
        self,
        query: str,
        context_chunks: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.3
    ) -> LLMResponse:
        """
        Generate a response using RAG context.

        Args:
            query: The user's question
            context_chunks: Retrieved document chunks for context
            system_prompt: Optional system instructions
            temperature: Sampling temperature (lower for factual responses)

        Returns:
            LLMResponse with the generated answer
        """
        pass

    def health_check(self) -> bool:
        """
        Check if the LLM provider is available.

        Returns:
            True if provider is healthy, False otherwise
        """
        try:
            response = self.generate("Hello", max_tokens=10)
            return bool(response.content)
        except Exception:
            return False

    def _build_rag_prompt(self, query: str, context_chunks: List[str]) -> str:
        """
        Build a RAG prompt with context.

        Args:
            query: User query
            context_chunks: Retrieved context

        Returns:
            Formatted prompt string
        """
        context_text = "\n\n---\n\n".join(context_chunks)

        return f"""Based on the following context, answer the question.
If the answer is not found in the context, say "I don't have enough information to answer this question."
Always cite the relevant section numbers or document references when available.

CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""
