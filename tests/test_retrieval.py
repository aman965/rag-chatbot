"""
Tests for Hybrid Search and Retrieval Pipeline

Tests:
1. BM25Index - keyword search
2. QueryAnalyzer - query type detection
3. ResultFusion - RRF and weighted fusion
4. HybridRetriever - full pipeline
5. Integration with chunking and embeddings
"""

import sys
import pytest
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.chunking import Chunk, ChunkMetadata
from src.pipeline.retrieval import (
    BM25Index,
    QueryAnalyzer,
    QueryType,
    ResultFusion,
    RetrievalConfig,
    RetrievalProfile,
    HybridRetriever,
    SearchResult,
    create_hybrid_retriever,
)


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def sample_chunks() -> List[Chunk]:
    """Create sample chunks for testing."""
    chunks = []

    content_samples = [
        "Section 54 of the Income Tax Act provides exemption on capital gains from sale of residential property.",
        "The simplex method is an algorithm for solving linear programming problems efficiently.",
        "Form ITR-1 is used by salaried individuals with income up to Rs. 50 lakhs.",
        "Integer programming extends LP by requiring some variables to be integers.",
        "Section 80C allows deductions up to Rs. 1.5 lakhs for investments.",
        "Branch and bound algorithm is used for solving combinatorial optimization.",
        "The case of CIT vs. ABC Ltd established precedent for transfer pricing.",
        "Network flow problems involve optimizing flow through a directed graph.",
        "GST return filing is mandatory for registered businesses every month.",
        "Linear programming optimization involves maximizing objective function.",
    ]

    for i, content in enumerate(content_samples):
        chunk = Chunk(
            chunk_id=f"chunk_{i}",
            content=content,
            metadata=ChunkMetadata(
                document_id="doc_1",
                document_name="Test Document",
                chunk_index=i,
                total_chunks=len(content_samples),
                page_numbers=[i + 1],
                chunk_type="text"
            )
        )
        chunks.append(chunk)

    return chunks


@pytest.fixture
def bm25_index(sample_chunks) -> BM25Index:
    """Create BM25 index from sample chunks."""
    index = BM25Index()
    index.build_index(sample_chunks)
    return index


# ============================================================================
# BM25Index Tests
# ============================================================================

class TestBM25Index:
    """Tests for BM25 keyword search."""

    def test_build_index(self, sample_chunks):
        """Test building BM25 index."""
        index = BM25Index()
        index.build_index(sample_chunks)

        assert index.index is not None
        assert len(index.documents) == len(sample_chunks)
        assert len(index.chunk_ids) == len(sample_chunks)

    def test_search_basic(self, bm25_index):
        """Test basic keyword search."""
        results = bm25_index.search("linear programming", top_k=3)

        assert len(results) > 0
        assert results[0][1] > 0  # Score should be positive

        # Check format: (chunk_id, score)
        chunk_id, score = results[0]
        assert chunk_id.startswith("chunk_")
        assert isinstance(score, float)

    def test_search_section_number(self, bm25_index):
        """Test search for section numbers."""
        results = bm25_index.search("Section 54", top_k=3)

        assert len(results) > 0
        # Section 54 should be in top results
        chunk_ids = [r[0] for r in results]
        assert "chunk_0" in chunk_ids  # chunk_0 contains Section 54

    def test_search_form_number(self, bm25_index):
        """Test search for form numbers."""
        results = bm25_index.search("ITR-1 form", top_k=3)

        assert len(results) > 0
        chunk_ids = [r[0] for r in results]
        assert "chunk_2" in chunk_ids  # chunk_2 contains ITR-1

    def test_search_empty_query(self, bm25_index):
        """Test search with empty query."""
        results = bm25_index.search("", top_k=3)
        assert len(results) == 0

    def test_search_no_match(self, bm25_index):
        """Test search with no matching terms."""
        results = bm25_index.search("xyzqwerty", top_k=3)
        assert len(results) == 0

    def test_get_chunk(self, bm25_index):
        """Test retrieving chunk by ID."""
        chunk = bm25_index.get_chunk("chunk_0")
        assert chunk is not None
        assert "Section 54" in chunk.content

    def test_tokenize(self, bm25_index):
        """Test tokenization."""
        tokens = bm25_index._tokenize("Section 54 of the Income Tax Act")

        assert "section" in tokens
        assert "54" in tokens
        assert "income" in tokens
        assert "tax" in tokens
        # Single-char words should be filtered (length > 1 filter)
        assert "a" not in tokens  # if present, would be filtered


# ============================================================================
# QueryAnalyzer Tests
# ============================================================================

class TestQueryAnalyzer:
    """Tests for query type detection."""

    def test_section_query(self):
        """Test detection of section queries."""
        analyzer = QueryAnalyzer()

        query_type, meta = analyzer.analyze("What is Section 54?")
        assert query_type == QueryType.EXACT_MATCH
        assert meta["has_section"] is True

    def test_form_query(self):
        """Test detection of form queries."""
        analyzer = QueryAnalyzer()

        query_type, meta = analyzer.analyze("How to fill ITR-1 form?")
        assert query_type == QueryType.EXACT_MATCH
        assert meta["has_form"] is True

    def test_case_query(self):
        """Test detection of case references."""
        analyzer = QueryAnalyzer()

        query_type, meta = analyzer.analyze("CIT vs ABC Ltd case")
        assert query_type == QueryType.EXACT_MATCH
        assert meta["has_case"] is True

    def test_conceptual_query(self):
        """Test detection of conceptual queries."""
        analyzer = QueryAnalyzer()

        query_type, meta = analyzer.analyze("How does optimization algorithm work in linear programming?")
        assert query_type == QueryType.CONCEPTUAL
        assert meta["word_count"] > 3

    def test_short_query(self):
        """Test detection of short queries."""
        analyzer = QueryAnalyzer()

        query_type, meta = analyzer.analyze("tax deductions")
        assert query_type == QueryType.SHORT
        assert meta["word_count"] < 4

    def test_mixed_query(self):
        """Test detection of mixed queries."""
        analyzer = QueryAnalyzer()

        query_type, meta = analyzer.analyze("What happened in 2023 tax changes")
        assert query_type == QueryType.MIXED
        assert meta["has_numbers"] is True

    def test_recommended_weights(self):
        """Test weight recommendations."""
        analyzer = QueryAnalyzer()

        # Exact match should favor BM25
        bm25_w, sem_w = analyzer.get_recommended_weights(QueryType.EXACT_MATCH)
        assert bm25_w > sem_w

        # Conceptual should favor semantic
        bm25_w, sem_w = analyzer.get_recommended_weights(QueryType.CONCEPTUAL)
        assert sem_w > bm25_w


# ============================================================================
# ResultFusion Tests
# ============================================================================

class TestResultFusion:
    """Tests for result fusion methods."""

    def test_rrf_basic(self):
        """Test basic RRF fusion."""
        list1 = [("doc_a", 0.9), ("doc_b", 0.8), ("doc_c", 0.7)]
        list2 = [("doc_b", 0.95), ("doc_a", 0.85), ("doc_d", 0.75)]

        results = ResultFusion.reciprocal_rank_fusion([list1, list2], k=60)

        assert len(results) > 0
        # doc_a and doc_b should be top results (appear in both lists)
        top_ids = [r[0] for r in results[:2]]
        assert "doc_a" in top_ids
        assert "doc_b" in top_ids

    def test_rrf_single_list(self):
        """Test RRF with single list."""
        list1 = [("doc_a", 0.9), ("doc_b", 0.8)]

        results = ResultFusion.reciprocal_rank_fusion([list1], k=60)

        assert len(results) == 2
        assert results[0][0] == "doc_a"

    def test_weighted_fusion_basic(self):
        """Test weighted score fusion."""
        list1 = [("doc_a", 1.0), ("doc_b", 0.5)]
        list2 = [("doc_b", 1.0), ("doc_a", 0.5)]

        results = ResultFusion.weighted_fusion(
            [list1, list2],
            weights=[0.6, 0.4],
            normalize=True
        )

        assert len(results) == 2
        # Both should have similar scores due to complementary rankings
        scores = {r[0]: r[1] for r in results}
        assert abs(scores["doc_a"] - scores["doc_b"]) < 0.3

    def test_weighted_fusion_weight_validation(self):
        """Test that mismatched weights raise error."""
        list1 = [("doc_a", 0.9)]

        with pytest.raises(ValueError):
            ResultFusion.weighted_fusion([list1], weights=[0.5, 0.5])

    def test_rrf_empty_list(self):
        """Test RRF with empty list."""
        results = ResultFusion.reciprocal_rank_fusion([[]], k=60)
        assert len(results) == 0


# ============================================================================
# RetrievalConfig Tests
# ============================================================================

class TestRetrievalConfig:
    """Tests for retrieval configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = RetrievalConfig()

        assert config.bm25_weight == 0.4
        assert config.semantic_weight == 0.6
        assert config.initial_top_k == 50
        assert config.use_rrf is True

    def test_profile_fast(self):
        """Test FAST profile configuration."""
        config = RetrievalConfig.from_profile(RetrievalProfile.FAST)

        assert config.enable_reranking is False
        assert config.initial_top_k == 30  # Smaller for speed

    def test_profile_balanced(self):
        """Test BALANCED profile configuration."""
        config = RetrievalConfig.from_profile(RetrievalProfile.BALANCED)

        assert config.enable_reranking is True
        assert config.bm25_weight == 0.4
        assert config.semantic_weight == 0.6

    def test_profile_precise(self):
        """Test PRECISE profile configuration."""
        config = RetrievalConfig.from_profile(RetrievalProfile.PRECISE)

        assert config.enable_reranking is True
        assert config.enable_query_expansion is True

    def test_profile_exact(self):
        """Test EXACT profile configuration."""
        config = RetrievalConfig.from_profile(RetrievalProfile.EXACT)

        assert config.bm25_weight > config.semantic_weight  # Favors keyword match


# ============================================================================
# HybridRetriever Tests (BM25 only - no embedding model)
# ============================================================================

class TestHybridRetrieverBM25Only:
    """Tests for hybrid retriever using only BM25."""

    def test_build_index(self, sample_chunks):
        """Test building index."""
        retriever = HybridRetriever()
        retriever.build_index(sample_chunks)

        assert len(retriever.chunks) == len(sample_chunks)
        assert retriever.bm25_index.index is not None

    def test_bm25_only_search(self, sample_chunks):
        """Test BM25-only search."""
        retriever = HybridRetriever()
        retriever.build_index(sample_chunks)

        results = retriever.search_bm25_only("linear programming", top_k=3)

        assert len(results) > 0
        assert isinstance(results[0], SearchResult)
        assert results[0].bm25_score > 0

    def test_search_result_structure(self, sample_chunks):
        """Test search result structure."""
        retriever = HybridRetriever()
        retriever.build_index(sample_chunks)

        results = retriever.search_bm25_only("Section 54", top_k=1)

        assert len(results) == 1
        result = results[0]

        assert result.chunk_id is not None
        assert result.content is not None
        assert result.score >= 0
        assert result.rank == 1
        assert "document_name" in result.metadata

    def test_search_with_section_query(self, sample_chunks):
        """Test search adjusts for section queries."""
        retriever = HybridRetriever()
        retriever.build_index(sample_chunks)

        results = retriever.search("Section 80C deductions", top_k=3)

        assert len(results) > 0
        # Should find Section 80C content
        contents = [r.content for r in results]
        assert any("Section 80C" in c for c in contents)


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests with embedding model."""

    @pytest.mark.skipif(
        True,  # Skip by default - requires embedding model
        reason="Requires embedding model to be loaded"
    )
    def test_full_hybrid_search(self, sample_chunks):
        """Test full hybrid search with embeddings."""
        from src.pipeline.embeddings import EmbeddingModel, EmbeddingConfig

        # Load embedding model
        embed_config = EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_enabled=False
        )
        embed_model = EmbeddingModel(embed_config)

        # Create retriever
        retriever = create_hybrid_retriever(
            chunks=sample_chunks,
            embedding_model=embed_model,
            profile=RetrievalProfile.BALANCED
        )

        # Test hybrid search
        results = retriever.search("tax exemptions for property sale", top_k=3)

        assert len(results) > 0
        assert results[0].bm25_score >= 0
        assert results[0].semantic_score >= 0

    def test_create_hybrid_retriever_convenience(self, sample_chunks):
        """Test convenience function without embeddings."""
        retriever = create_hybrid_retriever(
            chunks=sample_chunks,
            embedding_model=None,
            profile=RetrievalProfile.FAST
        )

        assert retriever is not None
        assert len(retriever.chunks) == len(sample_chunks)


# ============================================================================
# SearchResult Tests
# ============================================================================

class TestSearchResult:
    """Tests for SearchResult dataclass."""

    def test_search_result_creation(self):
        """Test creating search result."""
        result = SearchResult(
            chunk_id="test_1",
            content="Test content",
            score=0.85,
            bm25_score=0.7,
            semantic_score=0.9,
            rank=1
        )

        assert result.chunk_id == "test_1"
        assert result.score == 0.85
        assert result.rank == 1

    def test_search_result_to_dict(self):
        """Test converting to dictionary."""
        result = SearchResult(
            chunk_id="test_1",
            content="Test content",
            score=0.85,
            metadata={"page": 1}
        )

        data = result.to_dict()

        assert data["chunk_id"] == "test_1"
        assert data["score"] == 0.85
        assert data["metadata"]["page"] == 1


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
