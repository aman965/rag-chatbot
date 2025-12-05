"""
Tests for LLM Provider Abstraction

Run with: pytest tests/test_llm_provider.py -v
"""

import os
import pytest
from unittest.mock import Mock, patch

# Add parent directory to path for imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.llm.base import BaseLLMProvider, LLMResponse
from src.llm.ollama_provider import OllamaProvider
from src.llm.openai_provider import OpenAIProvider
from src.llm.factory import get_llm_provider, get_available_providers


class TestLLMResponse:
    """Test LLMResponse dataclass."""

    def test_response_creation(self):
        response = LLMResponse(
            content="Hello, world!",
            model="llama2",
            provider="ollama"
        )
        assert response.content == "Hello, world!"
        assert response.model == "llama2"
        assert response.provider == "ollama"
        assert response.usage is None

    def test_response_with_usage(self):
        response = LLMResponse(
            content="Test",
            model="gpt-3.5-turbo",
            provider="openai",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        )
        assert response.usage["total_tokens"] == 15


class TestOllamaProvider:
    """Test Ollama provider."""

    def test_provider_properties(self):
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            model="llama2"
        )
        assert provider.provider_name == "ollama"
        assert provider.model_name == "llama2"

    @patch('httpx.Client.post')
    def test_generate_mocked(self, mock_post):
        """Test generate with mocked HTTP response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "response": "Test response",
            "prompt_eval_count": 10,
            "eval_count": 20
        }
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        provider = OllamaProvider()
        response = provider.generate("Test prompt")

        assert response.content == "Test response"
        assert response.provider == "ollama"

    def test_build_rag_prompt(self):
        """Test RAG prompt building."""
        provider = OllamaProvider()
        prompt = provider._build_rag_prompt(
            query="What is Section 54?",
            context_chunks=["Section 54 provides exemption...", "The conditions are..."]
        )
        assert "Section 54" in prompt
        assert "CONTEXT:" in prompt
        assert "QUESTION:" in prompt


class TestOpenAIProvider:
    """Test OpenAI provider."""

    def test_provider_properties(self):
        with patch.object(OpenAIProvider, '__init__', lambda x, **kwargs: None):
            provider = OpenAIProvider.__new__(OpenAIProvider)
            provider.model = "gpt-3.5-turbo"
            assert provider.provider_name == "openai"
            assert provider.model_name == "gpt-3.5-turbo"


class TestFactory:
    """Test LLM provider factory."""

    @patch.dict(os.environ, {"LLM_PROVIDER": "local"})
    def test_get_ollama_provider(self):
        """Test factory returns Ollama provider."""
        provider = get_llm_provider()
        assert isinstance(provider, OllamaProvider)

    @patch.dict(os.environ, {
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "test-key"
    })
    def test_get_openai_provider(self):
        """Test factory returns OpenAI provider."""
        provider = get_llm_provider()
        assert isinstance(provider, OpenAIProvider)

    def test_invalid_provider(self):
        """Test factory raises error for invalid provider."""
        with pytest.raises(ValueError):
            get_llm_provider("invalid_provider")

    def test_override_provider(self):
        """Test provider type can be overridden."""
        provider = get_llm_provider("local")
        assert isinstance(provider, OllamaProvider)


class TestIntegration:
    """Integration tests (require actual services running)."""

    @pytest.mark.skipif(
        not os.getenv("RUN_INTEGRATION_TESTS"),
        reason="Integration tests disabled"
    )
    def test_ollama_health_check(self):
        """Test Ollama health check (requires Ollama running)."""
        provider = OllamaProvider()
        # This will fail if Ollama is not running
        # Set RUN_INTEGRATION_TESTS=1 to enable

    @pytest.mark.skipif(
        not os.getenv("OPENAI_API_KEY"),
        reason="OpenAI API key not set"
    )
    def test_openai_health_check(self):
        """Test OpenAI health check (requires API key)."""
        provider = OpenAIProvider(api_key=os.getenv("OPENAI_API_KEY"))
        assert provider.health_check()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
