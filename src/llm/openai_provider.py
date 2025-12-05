"""
OpenAI LLM Provider

Cloud LLM provider using OpenAI API.
Supports models like gpt-3.5-turbo, gpt-4, gpt-4-turbo-preview, etc.

Usage:
    provider = OpenAIProvider(
        api_key="your-api-key",
        model="gpt-3.5-turbo"
    )
    response = provider.generate("What is Section 54?")
"""

from typing import Optional, List, Dict, Any

from openai import OpenAI

from .base import BaseLLMProvider, LLMResponse


class OpenAIProvider(BaseLLMProvider):
    """
    OpenAI LLM provider for cloud model inference.

    Requires an OpenAI API key.
    Get your API key from: https://platform.openai.com/api-keys
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-3.5-turbo",
        organization: Optional[str] = None
    ):
        """
        Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key
            model: Model name (e.g., gpt-3.5-turbo, gpt-4)
            organization: Optional organization ID
        """
        self.api_key = api_key
        self.model = model
        self._client = OpenAI(api_key=api_key, organization=organization)

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self.model

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """
        Generate a response using OpenAI.

        Uses the chat completions API.
        """
        messages: List[Dict[str, str]] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        try:
            response = self._client.chat.completions.create(**kwargs)

            choice = response.choices[0]
            usage = response.usage

            return LLMResponse(
                content=choice.message.content or "",
                model=self.model,
                provider=self.provider_name,
                usage={
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "total_tokens": usage.total_tokens if usage else 0,
                },
                raw_response=response
            )

        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}")

    def generate_with_context(
        self,
        query: str,
        context_chunks: List[str],
        system_prompt: Optional[str] = None,
        temperature: float = 0.3
    ) -> LLMResponse:
        """
        Generate a RAG response with context.
        """
        # Build the RAG prompt
        rag_prompt = self._build_rag_prompt(query, context_chunks)

        # Default system prompt for RAG if none provided
        if system_prompt is None:
            system_prompt = (
                "You are an expert assistant specializing in Indian tax law and "
                "chartered accountancy. Provide accurate, well-cited answers based "
                "on the given context. Always reference specific sections, acts, or "
                "circulars when available."
            )

        return self.generate(
            prompt=rag_prompt,
            system_prompt=system_prompt,
            temperature=temperature
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """
        Chat completion with message history.

        Args:
            messages: List of {"role": "user/assistant/system", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse with the assistant's reply
        """
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        try:
            response = self._client.chat.completions.create(**kwargs)

            choice = response.choices[0]
            usage = response.usage

            return LLMResponse(
                content=choice.message.content or "",
                model=self.model,
                provider=self.provider_name,
                usage={
                    "prompt_tokens": usage.prompt_tokens if usage else 0,
                    "completion_tokens": usage.completion_tokens if usage else 0,
                    "total_tokens": usage.total_tokens if usage else 0,
                },
                raw_response=response
            )

        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}")

    def health_check(self) -> bool:
        """Check if OpenAI API is accessible."""
        try:
            # Try listing models as a health check
            models = self._client.models.list()
            return True
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """
        List available OpenAI models.

        Returns:
            List of model IDs
        """
        try:
            models = self._client.models.list()
            return [m.id for m in models.data]
        except Exception:
            return []
