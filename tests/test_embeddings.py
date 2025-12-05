"""
Tests for the embeddings and vector database module.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.embeddings import (
    EmbeddingModel,
    EmbeddingConfig,
    QdrantVectorStore,
    EmbeddingPipeline,
    SearchResult
)
from src.pipeline.chunking import Chunk, ChunkMetadata


class TestEmbeddingModel:
    """Tests for EmbeddingModel class."""

    @pytest.fixture
    def model(self):
        """Create embedding model for testing."""
        config = EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",  # Smaller, faster for tests
            cache_enabled=False
        )
        return EmbeddingModel(config)

    def test_embed_single_text(self, model):
        """Test embedding a single text."""
        text = "Capital gains tax on property"
        embedding = model.embed(text)

        assert isinstance(embedding, list)
        assert len(embedding) == model.dimension
        assert all(isinstance(x, float) for x in embedding)

    def test_embed_batch(self, model):
        """Test batch embedding multiple texts."""
        texts = [
            "Tax exemption under Section 54",
            "Income tax calculation",
            "GST registration process"
        ]
        embeddings = model.embed_batch(texts)

        assert len(embeddings) == 3
        assert all(len(e) == model.dimension for e in embeddings)

    def test_empty_batch(self, model):
        """Test embedding empty list returns empty list."""
        embeddings = model.embed_batch([])
        assert embeddings == []

    def test_similarity_same_text(self, model):
        """Test similarity of identical texts is ~1.0."""
        text = "Income tax"
        emb1 = model.embed(text)
        emb2 = model.embed(text)

        similarity = model.similarity(emb1, emb2)
        assert similarity > 0.99  # Should be almost 1.0

    def test_similarity_similar_texts(self, model):
        """Test similar texts have high similarity."""
        emb1 = model.embed("capital gains tax")
        emb2 = model.embed("tax on capital gains")

        similarity = model.similarity(emb1, emb2)
        assert similarity > 0.7  # Should be similar

    def test_similarity_different_texts(self, model):
        """Test different texts have lower similarity."""
        emb1 = model.embed("income tax calculation")
        emb2 = model.embed("best pizza in town")

        similarity = model.similarity(emb1, emb2)
        assert similarity < 0.5  # Should be dissimilar

    def test_embed_chunks(self, model):
        """Test embedding chunk objects."""
        chunks = [
            Chunk(
                chunk_id="test_001",
                content="Section 54 exemption conditions",
                metadata=ChunkMetadata(
                    document_id="doc1",
                    document_name="IT Act",
                    chunk_index=0,
                    total_chunks=1,
                    page_numbers=[1]
                )
            ),
            Chunk(
                chunk_id="test_002",
                content="Capital gains calculation",
                metadata=ChunkMetadata(
                    document_id="doc1",
                    document_name="IT Act",
                    chunk_index=1,
                    total_chunks=1,
                    page_numbers=[2]
                )
            )
        ]

        embeddings = model.embed_chunks(chunks)
        assert len(embeddings) == 2


class TestEmbeddingConfig:
    """Tests for EmbeddingConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = EmbeddingConfig()

        assert config.model_name == "sentence-transformers/all-mpnet-base-v2"
        assert config.dimension == 768
        assert config.batch_size == 32
        assert config.normalize is True
        assert config.cache_enabled is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = EmbeddingConfig(
            model_name="custom-model",
            dimension=384,
            batch_size=64
        )

        assert config.model_name == "custom-model"
        assert config.dimension == 384
        assert config.batch_size == 64


class TestQdrantVectorStore:
    """Tests for QdrantVectorStore class (requires running Qdrant)."""

    @pytest.fixture
    def vector_store(self):
        """Create vector store for testing."""
        store = QdrantVectorStore(
            host="localhost",
            port=6333,
            collection_name="test_collection",
            embedding_dimension=384
        )
        return store

    def test_health_check_without_qdrant(self, vector_store):
        """Test health check fails gracefully without Qdrant."""
        # This will fail if Qdrant is not running, but shouldn't crash
        result = vector_store.health_check()
        # Result can be True or False depending on Qdrant availability
        assert isinstance(result, bool)

    @pytest.mark.skipif(
        not QdrantVectorStore(host="localhost", port=6333).health_check(),
        reason="Qdrant not running"
    )
    def test_create_collection(self, vector_store):
        """Test collection creation (requires Qdrant)."""
        vector_store.create_collection(recreate=True)
        info = vector_store.get_collection_info()

        assert info["name"] == "test_collection"
        assert info["dimension"] == 384

    @pytest.mark.skipif(
        not QdrantVectorStore(host="localhost", port=6333).health_check(),
        reason="Qdrant not running"
    )
    def test_add_and_search(self, vector_store):
        """Test adding chunks and searching (requires Qdrant)."""
        vector_store.create_collection(recreate=True)

        # Create test chunks
        chunks = [
            Chunk(
                chunk_id="chunk_001",
                content="Section 54 provides tax exemption",
                metadata=ChunkMetadata(
                    document_id="doc1",
                    document_name="IT Act",
                    chunk_index=0,
                    total_chunks=2,
                    page_numbers=[1]
                )
            ),
            Chunk(
                chunk_id="chunk_002",
                content="GST registration requirements",
                metadata=ChunkMetadata(
                    document_id="doc2",
                    document_name="GST Act",
                    chunk_index=0,
                    total_chunks=1,
                    page_numbers=[1]
                )
            )
        ]

        # Create dummy embeddings (384 dimensions)
        embeddings = [
            [0.1] * 384,
            [0.9] * 384
        ]

        # Add chunks
        vector_store.add_chunks(chunks, embeddings)

        # Search
        results = vector_store.search(
            query_embedding=[0.1] * 384,
            top_k=2
        )

        assert len(results) > 0
        assert results[0].chunk_id == "chunk_001"


class TestSearchResult:
    """Tests for SearchResult dataclass."""

    def test_to_dict(self):
        """Test SearchResult to dict conversion."""
        result = SearchResult(
            chunk_id="test_001",
            content="Test content",
            score=0.95,
            metadata={"document": "test"}
        )

        result_dict = result.to_dict()

        assert result_dict["chunk_id"] == "test_001"
        assert result_dict["content"] == "Test content"
        assert result_dict["score"] == 0.95
        assert result_dict["metadata"]["document"] == "test"


class TestEmbeddingModelIntegration:
    """Integration tests for embedding quality."""

    @pytest.fixture
    def model(self):
        """Create model for integration tests."""
        config = EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_enabled=False
        )
        return EmbeddingModel(config)

    def test_tax_domain_similarity(self, model):
        """Test that tax-related texts are similar."""
        tax_texts = [
            "Income tax exemption under Section 80C",
            "Tax deduction for investments",
            "Tax benefits on home loan"
        ]

        non_tax_text = "How to make pasta"

        tax_embeddings = model.embed_batch(tax_texts)
        non_tax_embedding = model.embed(non_tax_text)

        # Tax texts should be similar to each other
        tax_similarity = model.similarity(tax_embeddings[0], tax_embeddings[1])
        assert tax_similarity > 0.25  # Relaxed for smaller test model

        # Tax text should be dissimilar to non-tax text
        cross_similarity = model.similarity(tax_embeddings[0], non_tax_embedding)
        assert cross_similarity < tax_similarity

    def test_semantic_understanding(self, model):
        """Test semantic understanding vs keyword matching."""
        # These texts are semantically similar but share few keywords
        text1 = "Capital gains tax on property"
        text2 = "Tax on profit from real estate sale"

        emb1 = model.embed(text1)
        emb2 = model.embed(text2)

        similarity = model.similarity(emb1, emb2)
        # Should recognize semantic similarity despite different words
        assert similarity > 0.6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
