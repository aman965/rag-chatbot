"""
Ollama LLM Provider

Local LLM provider using Ollama.
Supports models like llama2, mistral, codellama, mixtral, etc.

Usage:
    provider = OllamaProvider(
        base_url="http://localhost:11434",
        model="llama2"
    )
    response = provider.generate("What is Section 54?")
"""

import httpx
from typing import Optional, List, Dict, Any
import json

from .base import BaseLLMProvider, LLMResponse


class OllamaProvider(BaseLLMProvider):
    """
    Ollama LLM provider for local model inference.

    Ollama must be running locally (default: http://localhost:11434)
    Install Ollama from: https://ollama.ai
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama2",
        timeout: float = 600.0  # 10 minutes for 7B models on CPU
    ):
        """
        Initialize Ollama provider.

        Args:
            base_url: Ollama server URL
            model: Model name (e.g., llama2, mistral, codellama)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)

    @property
    def provider_name(self) -> str:
        return "ollama"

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
        Generate a response using Ollama.

        Uses the /api/generate endpoint for completion.
        """
        url = f"{self.base_url}/api/generate"

        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
            }
        }

        if system_prompt:
            payload["system"] = system_prompt

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        try:
            response = self._client.post(url, json=payload)
            response.raise_for_status()

            data = response.json()

            return LLMResponse(
                content=data.get("response", ""),
                model=self.model,
                provider=self.provider_name,
                usage={
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": (
                        data.get("prompt_eval_count", 0) +
                        data.get("eval_count", 0)
                    )
                },
                raw_response=data
            )

        except httpx.HTTPError as e:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}. "
                f"Is Ollama running? Error: {e}"
            )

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
        Chat completion using Ollama's /api/chat endpoint.

        Args:
            messages: List of {"role": "user/assistant/system", "content": "..."}
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse with the assistant's reply
        """
        url = f"{self.base_url}/api/chat"

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            }
        }

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        try:
            response = self._client.post(url, json=payload)
            response.raise_for_status()

            data = response.json()
            message = data.get("message", {})

            return LLMResponse(
                content=message.get("content", ""),
                model=self.model,
                provider=self.provider_name,
                usage={
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": (
                        data.get("prompt_eval_count", 0) +
                        data.get("eval_count", 0)
                    )
                },
                raw_response=data
            )

        except httpx.HTTPError as e:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self.base_url}. Error: {e}"
            )

    def list_models(self) -> List[str]:
        """
        List available models in Ollama.

        Returns:
            List of model names
        """
        url = f"{self.base_url}/api/tags"

        try:
            response = self._client.get(url)
            response.raise_for_status()
            data = response.json()
            return [model["name"] for model in data.get("models", [])]
        except httpx.HTTPError:
            return []

    def health_check(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            # Check if server is running
            response = self._client.get(f"{self.base_url}/api/tags")
            if response.status_code != 200:
                return False

            # Check if our model is available
            models = self.list_models()
            return self.model in models or any(
                self.model in m for m in models
            )
        except Exception:
            return False

    def __del__(self):
        """Clean up HTTP client."""
        if hasattr(self, '_client'):
            self._client.close()
