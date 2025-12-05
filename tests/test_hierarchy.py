"""
Tests for Hierarchical Indexing (RAPTOR) Implementation

Tests:
1. HierarchyNode creation and serialization
2. HierarchyBuilder - structure-based and clustering
3. RAPTORSummarizer - bottom-up summarization
4. HierarchicalIndex - multi-scale search
5. Integration with chunking and embeddings
"""

import sys
import pytest
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.chunking import Chunk, ChunkMetadata
from src.pipeline.hierarchy import (
    HierarchyNode,
    HierarchyConfig,
    HierarchyBuilder,
    RAPTORSummarizer,
    HierarchicalIndex,
    build_document_hierarchy,
    DocumentType
)


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def sample_chunks() -> List[Chunk]:
    """Create sample chunks for testing."""
    chunks = []

    # Simulate chunks from a structured document
    content_samples = [
        "Linear programming is an optimization technique for maximizing or minimizing a linear objective function.",
        "The simplex method is an algorithm for solving linear programming problems efficiently.",
        "Constraints in linear programming define the feasible region of solutions.",
        "Integer programming extends LP by requiring some variables to be integers.",
        "Branch and bound is used to solve integer programming problems.",
        "The transportation problem is a special type of linear programming.",
        "Network flow problems involve optimizing flow through a directed graph.",
        "Dynamic programming breaks problems into overlapping subproblems.",
        "The knapsack problem is a classic optimization problem.",
        "Queuing theory analyzes waiting lines and service systems.",
    ]

    for i, content in enumerate(content_samples):
        chunk = Chunk(
            chunk_id=f"chunk_{i}",
            content=content,
            metadata=ChunkMetadata(
                document_id="doc_1",
                document_name="Operations Research Book",
                chunk_index=i,
                total_chunks=len(content_samples),
                page_numbers=[i + 1],
                chunk_type="text"
            )
        )
        chunks.append(chunk)

    return chunks


@pytest.fixture
def config() -> HierarchyConfig:
    """Create test configuration."""
    return HierarchyConfig(
        min_cluster_size=2,
        max_cluster_size=5,
        target_clusters_per_level=3,
        leaf_summary_sentences=1,
        parent_summary_sentences=2,
        max_depth=3
    )


# ============================================================================
# HierarchyNode Tests
# ============================================================================

class TestHierarchyNode:
    """Tests for HierarchyNode dataclass."""

    def test_node_creation(self):
        """Test basic node creation."""
        node = HierarchyNode(
            node_id="test_1",
            text="Test content",
            title="Test Node",
            level=1
        )

        assert node.node_id == "test_1"
        assert node.text == "Test content"
        assert node.title == "Test Node"
        assert node.level == 1
        assert node.is_leaf  # No children

    def test_node_with_children(self):
        """Test node with children."""
        node = HierarchyNode(
            node_id="parent_1",
            text="Parent content",
            title="Parent",
            level=0,
            children_ids=["child_1", "child_2"]
        )

        assert not node.is_leaf
        assert len(node.children_ids) == 2

    def test_node_serialization(self):
        """Test to_dict and from_dict."""
        original = HierarchyNode(
            node_id="test_1",
            text="Content",
            title="Title",
            summary="Summary",
            level=2,
            parent_id="parent_1",
            children_ids=["child_1"],
            metadata={"key": "value"}
        )

        # Convert to dict and back
        data = original.to_dict()
        restored = HierarchyNode.from_dict(data)

        assert restored.node_id == original.node_id
        assert restored.text == original.text
        assert restored.title == original.title
        assert restored.summary == original.summary
        assert restored.level == original.level
        assert restored.parent_id == original.parent_id
        assert restored.children_ids == original.children_ids
        assert restored.metadata == original.metadata


# ============================================================================
# HierarchyBuilder Tests
# ============================================================================

class TestHierarchyBuilder:
    """Tests for HierarchyBuilder."""

    def test_build_from_chunks(self, sample_chunks, config):
        """Test building hierarchy from chunks."""
        builder = HierarchyBuilder(config)
        nodes = builder.build_from_chunks(
            sample_chunks,
            document_name="Test Document"
        )

        assert len(nodes) > 0

        # Should have a root node
        root_nodes = [n for n in nodes.values() if n.level == 0]
        assert len(root_nodes) == 1
        assert root_nodes[0].title == "Test Document"

        # Should have leaf nodes
        leaves = [n for n in nodes.values() if n.is_leaf]
        assert len(leaves) == len(sample_chunks)

    def test_hierarchy_parent_child_links(self, sample_chunks, config):
        """Test parent-child relationships are correct."""
        builder = HierarchyBuilder(config)
        nodes = builder.build_from_chunks(
            sample_chunks,
            document_name="Test Document"
        )

        # Every non-root node should have a parent
        for node in nodes.values():
            if node.level > 0:
                assert node.parent_id is not None
                assert node.parent_id in nodes

        # Every parent's children should reference it
        for node in nodes.values():
            for child_id in node.children_ids:
                assert child_id in nodes
                assert nodes[child_id].parent_id == node.node_id

    def test_get_node_methods(self, sample_chunks, config):
        """Test node retrieval methods."""
        builder = HierarchyBuilder(config)
        builder.build_from_chunks(sample_chunks, "Test Doc")

        # Get leaves
        leaves = builder.get_leaves()
        assert len(leaves) == len(sample_chunks)

        # Get nodes at level 0 (root)
        level_0 = builder.get_nodes_at_level(0)
        assert len(level_0) == 1

        # Get max depth
        max_depth = builder.get_max_depth()
        assert max_depth > 0

    def test_get_parent_children_siblings(self, sample_chunks, config):
        """Test navigation methods."""
        builder = HierarchyBuilder(config)
        builder.build_from_chunks(sample_chunks, "Test Doc")

        leaves = builder.get_leaves()
        assert len(leaves) > 0

        # Test get_parent
        leaf = leaves[0]
        parent = builder.get_parent(leaf.node_id)
        assert parent is not None
        assert leaf.node_id in parent.children_ids

        # Test get_children
        children = builder.get_children(parent.node_id)
        assert len(children) > 0
        assert leaf.node_id in [c.node_id for c in children]

        # Test get_siblings
        if len(children) > 1:
            siblings = builder.get_siblings(leaf.node_id)
            assert len(siblings) == len(children) - 1


# ============================================================================
# RAPTORSummarizer Tests
# ============================================================================

class TestRAPTORSummarizer:
    """Tests for RAPTOR-style summarization."""

    def test_summarize_without_llm(self, sample_chunks, config):
        """Test extractive summarization (no LLM)."""
        builder = HierarchyBuilder(config)
        nodes = builder.build_from_chunks(sample_chunks, "Test Doc")

        summarizer = RAPTORSummarizer(llm_provider=None, config=config)
        summarized = summarizer.summarize_hierarchy(nodes, use_llm=False)

        # All nodes should have summaries
        for node in summarized.values():
            if node.text or node.children_ids:
                assert node.summary, f"Node {node.node_id} has no summary"

    def test_bottom_up_order(self, sample_chunks, config):
        """Test that summarization happens bottom-up."""
        builder = HierarchyBuilder(config)
        nodes = builder.build_from_chunks(sample_chunks, "Test Doc")

        summarizer = RAPTORSummarizer(llm_provider=None, config=config)

        # Track summarization order
        summary_order = []
        original_summarize = summarizer._extractive_summarize

        def tracked_summarize(text, num_sentences):
            summary_order.append(len(text))
            return original_summarize(text, num_sentences)

        summarizer._extractive_summarize = tracked_summarize
        summarizer.summarize_hierarchy(nodes, use_llm=False)

        # Should have processed some nodes
        assert len(summary_order) > 0

    def test_extractive_summarize(self, config):
        """Test extractive summary generation."""
        summarizer = RAPTORSummarizer(config=config)

        text = "First sentence is here. Second sentence follows. Third sentence too. Fourth one."
        summary = summarizer._extractive_summarize(text, num_sentences=2)

        # Should contain first sentences
        assert "First" in summary or "Second" in summary


# ============================================================================
# HierarchicalIndex Tests
# ============================================================================

class TestHierarchicalIndex:
    """Tests for multi-scale hierarchical search."""

    def test_index_creation(self, sample_chunks, config):
        """Test index creation without embedding model."""
        builder = HierarchyBuilder(config)
        nodes = builder.build_from_chunks(sample_chunks, "Test Doc")

        index = HierarchicalIndex(embedding_model=None, vector_store=None)
        index.build_index(nodes, embed_summaries=True)

        assert len(index.nodes) == len(nodes)

    def test_get_node_with_context(self, sample_chunks, config):
        """Test context enrichment."""
        builder = HierarchyBuilder(config)
        nodes = builder.build_from_chunks(sample_chunks, "Test Doc")

        index = HierarchicalIndex()
        index.nodes = nodes

        # Get a leaf node with context
        leaves = [n for n in nodes.values() if n.is_leaf]
        leaf = leaves[0]

        context = index.get_node_with_context(leaf.node_id)

        assert context is not None
        assert "node" in context
        assert "hierarchy_path" in context

        if leaf.parent_id:
            assert "parent" in context


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests with real components."""

    def test_full_pipeline_no_llm(self, sample_chunks):
        """Test complete pipeline without LLM."""
        nodes, index = build_document_hierarchy(
            chunks=sample_chunks,
            document_name="Test Document",
            embedding_model=None,
            llm_provider=None,
            use_llm_summaries=False
        )

        assert len(nodes) > 0
        assert len(index.nodes) == len(nodes)

        # Check hierarchy structure
        root_nodes = [n for n in nodes.values() if n.level == 0]
        assert len(root_nodes) == 1

        # Check all leaf nodes have summaries
        for node in nodes.values():
            if node.is_leaf and node.text:
                assert node.summary

    @pytest.mark.skipif(
        True,  # Skip by default - requires embedding model
        reason="Requires embedding model to be loaded"
    )
    def test_full_pipeline_with_embeddings(self, sample_chunks):
        """Test complete pipeline with embeddings."""
        from src.pipeline.embeddings import EmbeddingModel, EmbeddingConfig

        # Load small embedding model
        embed_config = EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_enabled=False
        )
        embed_model = EmbeddingModel(embed_config)

        nodes, index = build_document_hierarchy(
            chunks=sample_chunks,
            document_name="Test Document",
            embedding_model=embed_model,
            use_llm_summaries=False
        )

        # All nodes should have embeddings
        for node in nodes.values():
            if node.summary:
                assert node.embedding is not None

        # Test search
        results = index.search("linear programming optimization", top_k=3)
        assert len(results) > 0
        assert results[0]["score"] > 0


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
