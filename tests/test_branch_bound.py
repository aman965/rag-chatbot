"""
Tests for Branch-and-Bound Multi-Solution Retrieval

Tests:
1. AmbiguityDetector - detecting ambiguous queries
2. InterpretationGenerator - generating query interpretations
3. ConfidenceScorer - scoring branch confidence
4. BranchPruner - pruning low-confidence branches
5. ClarifyingQuestionGenerator - generating questions
6. MultiSolutionRetriever - full pipeline
"""

import sys
import pytest
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.chunking import Chunk, ChunkMetadata
from src.pipeline.retrieval import SearchResult, HybridRetriever
from src.pipeline.branch_bound import (
    AmbiguityType,
    ConfidenceLevel,
    Interpretation,
    Branch,
    MultiSolutionResponse,
    BranchBoundConfig,
    AmbiguityDetector,
    InterpretationGenerator,
    ConfidenceScorer,
    BranchPruner,
    ClarifyingQuestionGenerator,
    MultiSolutionRetriever,
)


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def sample_chunks() -> List[Chunk]:
    """Create sample chunks for testing."""
    chunks = []
    content_samples = [
        "Section 54 provides exemption on capital gains from sale of residential property when reinvested.",
        "Section 54EC allows exemption via investment in specified bonds like NHAI and REC.",
        "Section 54F provides exemption on sale of any asset other than residential house.",
        "Section 80C allows deductions up to Rs. 1.5 lakhs for investments in PPF, ELSS.",
        "Individual taxpayers are taxed at slab rates based on their total income.",
        "Company tax rate is flat 22% under new regime without exemptions.",
        "TDS on rent under Section 194I applies to business entities paying rent.",
        "TDS on rent under Section 194IB applies to individuals paying rent above 50,000.",
        "GST registration is mandatory for businesses with turnover above threshold.",
        "Income tax return ITR-1 is for salaried individuals with income up to 50 lakhs.",
    ]

    for i, content in enumerate(content_samples):
        chunk = Chunk(
            chunk_id=f"chunk_{i}",
            content=content,
            metadata=ChunkMetadata(
                document_id="doc_1",
                document_name="Tax Document",
                chunk_index=i,
                total_chunks=len(content_samples),
                page_numbers=[i + 1],
                chunk_type="text"
            )
        )
        chunks.append(chunk)

    return chunks


@pytest.fixture
def sample_search_results() -> List[SearchResult]:
    """Create sample search results."""
    return [
        SearchResult(chunk_id="chunk_0", content="Section 54 exemption content", score=0.85, metadata={}),
        SearchResult(chunk_id="chunk_1", content="Section 54EC bonds content", score=0.82, metadata={}),
        SearchResult(chunk_id="chunk_2", content="Section 54F other assets content", score=0.80, metadata={}),
        SearchResult(chunk_id="chunk_3", content="Section 80C deductions content", score=0.75, metadata={}),
        SearchResult(chunk_id="chunk_4", content="Individual tax rates content", score=0.70, metadata={}),
    ]


@pytest.fixture
def config() -> BranchBoundConfig:
    """Create test configuration."""
    return BranchBoundConfig(
        absolute_threshold=0.35,
        relative_threshold=0.5,
        max_branches=4,
        min_branches=1,
    )


# ============================================================================
# AmbiguityDetector Tests
# ============================================================================

class TestAmbiguityDetector:
    """Tests for ambiguity detection."""

    def test_detects_ambiguous_term(self, sample_search_results, config):
        """Test detection of ambiguous terms like 'exemption'."""
        detector = AmbiguityDetector(config)

        needs_branching, signals, metadata = detector.detect(
            "What exemptions are available for capital gains?",
            sample_search_results
        )

        assert needs_branching is True
        assert AmbiguityType.CONDITIONAL_TERMS in signals
        assert "exemption" in metadata["ambiguous_terms"]

    def test_detects_missing_entity(self, sample_search_results, config):
        """Test detection of missing entity type."""
        detector = AmbiguityDetector(config)

        needs_branching, signals, metadata = detector.detect(
            "What is the tax rate on income?",
            sample_search_results
        )

        assert needs_branching is True
        assert AmbiguityType.MISSING_ENTITY in signals

    def test_not_ambiguous_with_entity(self, sample_search_results, config):
        """Test that specific queries are not flagged as ambiguous."""
        detector = AmbiguityDetector(config)

        # Query with specific entity
        needs_branching, signals, metadata = detector.detect(
            "What is tax rate for individual salaried person?",
            sample_search_results[:2]  # High confidence results
        )

        # Should not have missing entity signal
        assert AmbiguityType.MISSING_ENTITY not in signals
        assert metadata["has_entity"] is True

    def test_detects_scattered_results(self, config):
        """Test detection of scattered results across sections."""
        detector = AmbiguityDetector(config)

        # Results from different sections
        scattered_results = [
            SearchResult(chunk_id="1", content="Section 54 content", score=0.8, metadata={}),
            SearchResult(chunk_id="2", content="Section 80C content", score=0.78, metadata={}),
            SearchResult(chunk_id="3", content="Section 194I content", score=0.77, metadata={}),
            SearchResult(chunk_id="4", content="Section 10 content", score=0.76, metadata={}),
            SearchResult(chunk_id="5", content="Section 112 content", score=0.75, metadata={}),
        ]

        needs_branching, signals, metadata = detector.detect(
            "What are tax benefits?",
            scattered_results
        )

        assert needs_branching is True
        assert AmbiguityType.SCATTERED_RESULTS in signals

    def test_detects_similar_scores(self, config):
        """Test detection of similar confidence scores."""
        detector = AmbiguityDetector(config)

        # Results with very similar scores
        similar_results = [
            SearchResult(chunk_id="1", content="Content 1", score=0.82, metadata={}),
            SearchResult(chunk_id="2", content="Content 2", score=0.81, metadata={}),
            SearchResult(chunk_id="3", content="Content 3", score=0.80, metadata={}),
            SearchResult(chunk_id="4", content="Content 4", score=0.79, metadata={}),
            SearchResult(chunk_id="5", content="Content 5", score=0.78, metadata={}),
        ]

        needs_branching, signals, metadata = detector.detect(
            "Tax related query",
            similar_results
        )

        assert AmbiguityType.SIMILAR_SCORES in signals
        assert metadata["score_spread"] < 0.1


# ============================================================================
# InterpretationGenerator Tests
# ============================================================================

class TestInterpretationGenerator:
    """Tests for interpretation generation."""

    def test_generates_tax_interpretations(self):
        """Test generation of interpretations for 'tax' ambiguity."""
        generator = InterpretationGenerator()

        metadata = {
            "query_lower": "what is the tax on property sale",
            "ambiguous_terms": ["tax"],
        }

        interpretations = generator.generate(
            "What is the tax on property sale?",
            metadata
        )

        assert len(interpretations) > 0
        # Should have different tax type interpretations
        assumptions = [i.assumption.lower() for i in interpretations]
        assert any("income" in a or "gst" in a or "tds" in a for a in assumptions)

    def test_generates_exemption_interpretations(self):
        """Test generation of interpretations for 'exemption' ambiguity."""
        generator = InterpretationGenerator()

        metadata = {
            "query_lower": "exemption on selling house",
            "ambiguous_terms": ["exemption"],
        }

        interpretations = generator.generate(
            "What exemption is available on selling house?",
            metadata
        )

        assert len(interpretations) > 0
        # Should have Section 54, 54EC, etc.
        assumptions = [i.assumption.lower() for i in interpretations]
        assert any("54" in a for a in assumptions)

    def test_generates_entity_interpretations(self):
        """Test generation of entity-based interpretations."""
        generator = InterpretationGenerator()

        metadata = {
            "query_lower": "tax rate on income",
            "ambiguous_terms": [],
            "signals": [AmbiguityType.MISSING_ENTITY.value],
        }

        interpretations = generator._generate_rule_based(
            "What is tax rate on income?",
            metadata
        )

        # Should generate entity-based if no ambiguous terms
        # (falls through to entity check)

    def test_rephrased_query_includes_context(self):
        """Test that rephrased queries include assumption context."""
        generator = InterpretationGenerator()

        metadata = {
            "query_lower": "exemption available",
            "ambiguous_terms": ["exemption"],
        }

        interpretations = generator.generate("What exemption is available?", metadata)

        # Each interpretation should have a rephrased query
        for interp in interpretations:
            assert interp.rephrased_query is not None
            assert len(interp.rephrased_query) > 0


# ============================================================================
# ConfidenceScorer Tests
# ============================================================================

class TestConfidenceScorer:
    """Tests for confidence scoring."""

    def test_scores_branch(self, config):
        """Test basic branch scoring."""
        scorer = ConfidenceScorer(config)

        interp = Interpretation(
            id="test",
            assumption="Individual taxpayer",
            description="For individuals",
            rephrased_query="Tax for individual"
        )

        results = [
            SearchResult(chunk_id="1", content="Individual tax content", score=0.85, metadata={}),
            SearchResult(chunk_id="2", content="More individual content", score=0.80, metadata={}),
        ]

        branch = Branch(interpretation=interp, chunks=results)
        confidence = scorer.calculate(branch, "What is tax rate?")

        assert 0.0 <= confidence <= 1.0
        assert branch.confidence == confidence
        assert branch.relevance_score > 0

    def test_high_relevance_increases_confidence(self, config):
        """Test that high relevance scores increase confidence."""
        scorer = ConfidenceScorer(config)

        interp = Interpretation(id="test", assumption="Test", description="", rephrased_query="test")

        # High relevance
        high_results = [
            SearchResult(chunk_id="1", content="Content", score=0.95, metadata={}),
            SearchResult(chunk_id="2", content="Content", score=0.92, metadata={}),
        ]

        # Low relevance
        low_results = [
            SearchResult(chunk_id="1", content="Content", score=0.45, metadata={}),
            SearchResult(chunk_id="2", content="Content", score=0.42, metadata={}),
        ]

        high_branch = Branch(interpretation=interp, chunks=high_results)
        low_branch = Branch(interpretation=interp, chunks=low_results)

        high_conf = scorer.calculate(high_branch, "test")
        low_conf = scorer.calculate(low_branch, "test")

        assert high_conf > low_conf

    def test_confidence_levels(self, config):
        """Test confidence level categorization."""
        interp = Interpretation(id="test", assumption="Test", description="", rephrased_query="test")

        # HIGH confidence
        high_branch = Branch(interpretation=interp, confidence=0.85)
        assert high_branch.confidence_level == ConfidenceLevel.HIGH

        # MEDIUM confidence
        medium_branch = Branch(interpretation=interp, confidence=0.65)
        assert medium_branch.confidence_level == ConfidenceLevel.MEDIUM

        # LOW confidence
        low_branch = Branch(interpretation=interp, confidence=0.45)
        assert low_branch.confidence_level == ConfidenceLevel.LOW

        # PRUNED level
        pruned_branch = Branch(interpretation=interp, confidence=0.30)
        assert pruned_branch.confidence_level == ConfidenceLevel.PRUNED


# ============================================================================
# BranchPruner Tests
# ============================================================================

class TestBranchPruner:
    """Tests for branch pruning."""

    def test_prunes_below_threshold(self, config):
        """Test pruning branches below absolute threshold."""
        pruner = BranchPruner(config)

        interp = Interpretation(id="test", assumption="Test", description="", rephrased_query="test")

        branches = [
            Branch(interpretation=interp, confidence=0.80),
            Branch(interpretation=interp, confidence=0.60),
            Branch(interpretation=interp, confidence=0.30),  # Below threshold
        ]

        pruned = pruner.prune(branches, "test query")

        # Third branch should be pruned
        assert pruned[2].is_pruned is True
        assert "absolute threshold" in pruned[2].prune_reason.lower()

    def test_prunes_relative_to_best(self, config):
        """Test pruning branches below relative threshold."""
        pruner = BranchPruner(config)

        interp = Interpretation(id="test", assumption="Test", description="", rephrased_query="test")

        branches = [
            Branch(interpretation=interp, confidence=0.90),  # Best
            Branch(interpretation=interp, confidence=0.60),  # OK (> 0.45)
            Branch(interpretation=interp, confidence=0.40),  # Below relative (< 0.45)
        ]

        pruned = pruner.prune(branches, "test query")

        # Third branch should be pruned (0.40 < 0.90 * 0.5)
        assert pruned[2].is_pruned is True
        assert "relative threshold" in pruned[2].prune_reason.lower()

    def test_keeps_max_branches(self, config):
        """Test that only max_branches are kept."""
        config.max_branches = 2
        pruner = BranchPruner(config)

        interp = Interpretation(id="test", assumption="Test", description="", rephrased_query="test")

        branches = [
            Branch(interpretation=interp, confidence=0.90),
            Branch(interpretation=interp, confidence=0.85),
            Branch(interpretation=interp, confidence=0.80),
            Branch(interpretation=interp, confidence=0.75),
        ]

        pruned = pruner.prune(branches, "test query")

        active = [b for b in pruned if not b.is_pruned]
        assert len(active) == 2

    def test_keeps_min_branches(self, config):
        """Test that at least min_branches are kept."""
        config.absolute_threshold = 0.80  # High threshold
        pruner = BranchPruner(config)

        interp = Interpretation(id="test", assumption="Test", description="", rephrased_query="test")

        # All below threshold
        branches = [
            Branch(interpretation=interp, confidence=0.60),
            Branch(interpretation=interp, confidence=0.50),
            Branch(interpretation=interp, confidence=0.40),
        ]

        pruned = pruner.prune(branches, "test query")

        active = [b for b in pruned if not b.is_pruned]
        assert len(active) >= config.min_branches


# ============================================================================
# ClarifyingQuestionGenerator Tests
# ============================================================================

class TestClarifyingQuestionGenerator:
    """Tests for clarifying question generation."""

    def test_generates_questions(self):
        """Test generation of clarifying questions."""
        generator = ClarifyingQuestionGenerator()

        branches = [
            Branch(
                interpretation=Interpretation(
                    id="1", assumption="Individual taxpayer",
                    description="", rephrased_query=""
                ),
                confidence=0.80
            ),
            Branch(
                interpretation=Interpretation(
                    id="2", assumption="Company taxpayer",
                    description="", rephrased_query=""
                ),
                confidence=0.75
            ),
        ]

        questions = generator.generate(branches)

        assert len(questions) > 0
        # Should ask about entity type
        assert any("individual" in q.lower() or "company" in q.lower() or "entity" in q.lower() for q in questions)

    def test_no_questions_for_single_branch(self):
        """Test no questions generated for single branch."""
        generator = ClarifyingQuestionGenerator()

        branches = [
            Branch(
                interpretation=Interpretation(id="1", assumption="Test", description="", rephrased_query=""),
                confidence=0.80
            ),
        ]

        questions = generator.generate(branches)
        assert len(questions) == 0

    def test_holding_period_question(self):
        """Test generation of holding period question."""
        generator = ClarifyingQuestionGenerator()

        branches = [
            Branch(
                interpretation=Interpretation(
                    id="1", assumption="Long-term capital gains",
                    description="", rephrased_query=""
                ),
                confidence=0.80
            ),
            Branch(
                interpretation=Interpretation(
                    id="2", assumption="Short-term capital gains",
                    description="", rephrased_query=""
                ),
                confidence=0.75
            ),
        ]

        questions = generator.generate(branches)

        # Should ask about holding period
        assert any("held" in q.lower() or "period" in q.lower() or "year" in q.lower() for q in questions)


# ============================================================================
# Branch and Response Tests
# ============================================================================

class TestBranchAndResponse:
    """Tests for Branch and MultiSolutionResponse."""

    def test_branch_to_dict(self):
        """Test Branch serialization."""
        interp = Interpretation(
            id="test",
            assumption="Test assumption",
            description="Test description",
            rephrased_query="Test query"
        )

        branch = Branch(
            interpretation=interp,
            confidence=0.75,
            relevance_score=0.80,
            consistency_score=0.70,
        )

        data = branch.to_dict()

        assert data["confidence"] == 0.75
        assert data["confidence_level"] == "medium"
        assert data["interpretation"]["assumption"] == "Test assumption"

    def test_response_to_dict(self):
        """Test MultiSolutionResponse serialization."""
        interp = Interpretation(id="1", assumption="Test", description="", rephrased_query="")

        response = MultiSolutionResponse(
            query="Test query",
            needs_clarification=True,
            branches=[Branch(interpretation=interp, confidence=0.75)],
            clarifying_questions=["Question 1?"],
            ambiguity_signals=[AmbiguityType.MISSING_ENTITY],
        )

        data = response.to_dict()

        assert data["query"] == "Test query"
        assert data["needs_clarification"] is True
        assert data["num_scenarios"] == 1
        assert "missing_entity" in data["ambiguity_signals"]


# ============================================================================
# Integration Tests (require HybridRetriever)
# ============================================================================

class TestIntegration:
    """Integration tests - skipped by default."""

    @pytest.mark.skipif(True, reason="Requires full pipeline setup")
    def test_full_pipeline(self, sample_chunks):
        """Test full multi-solution retrieval pipeline."""
        from src.pipeline.retrieval import create_hybrid_retriever

        # Create retriever
        retriever = create_hybrid_retriever(
            chunks=sample_chunks,
            embedding_model=None
        )

        # Create multi-solution retriever
        multi_retriever = MultiSolutionRetriever(
            hybrid_retriever=retriever
        )

        # Test ambiguous query
        response = multi_retriever.retrieve(
            "What exemptions are available?",
            force_branching=True
        )

        assert response is not None
        assert len(response.branches) > 0


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
