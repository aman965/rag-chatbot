"""
Tests for Query Processing and Response Generation Module

Tests all components:
- QueryClassifier
- EntityExtractor
- ContextBuilder
- PromptBuilder
- CitationManager
- ConversationMemory
- ResponseGenerator
"""

import pytest
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.generation import (
    QueryType,
    ResponseFormat,
    ResponseMode,
    DetailLevel,
    CitationStyle,
    ConfidenceDisplay,
    UserPreferences,
    ExtractedEntities,
    QueryAnalysis,
    Citation,
    ContextChunk,
    GeneratedResponse,
    QueryClassifier,
    EntityExtractor,
    ContextBuilder,
    PromptBuilder,
    CitationManager,
    ConversationMemory,
    ResponseGenerator,
    create_response_generator
)


# ============================================================================
# Test Fixtures
# ============================================================================

@dataclass
class MockChunk:
    """Mock chunk for testing."""
    chunk_id: str
    content: str
    score: float = 0.8
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {
                'document_name': 'Test Document',
                'section': None,
                'page_numbers': [1]
            }


def create_mock_chunks():
    """Create mock chunks for testing."""
    return [
        MockChunk(
            chunk_id='chunk_1',
            content='Section 54 provides exemption on capital gains from sale of residential property. The exemption is available if the new property is purchased within 2 years.',
            score=0.9,
            metadata={
                'document_name': 'Income Tax Act',
                'section': 'Section 54',
                'page_numbers': [125]
            }
        ),
        MockChunk(
            chunk_id='chunk_2',
            content='Section 54F provides exemption when any long-term capital asset is sold and proceeds are invested in residential property.',
            score=0.85,
            metadata={
                'document_name': 'Income Tax Act',
                'section': 'Section 54F',
                'page_numbers': [127]
            }
        ),
        MockChunk(
            chunk_id='chunk_3',
            content='Section 80C allows deductions up to Rs. 1,50,000 for investments in PPF, ELSS, life insurance, and other specified instruments.',
            score=0.75,
            metadata={
                'document_name': 'Income Tax Act',
                'section': 'Section 80C',
                'page_numbers': [89]
            }
        ),
    ]


# ============================================================================
# QueryClassifier Tests
# ============================================================================

class TestQueryClassifier:
    """Tests for QueryClassifier."""

    def setup_method(self):
        self.classifier = QueryClassifier()

    def test_factual_query_classification(self):
        """Test classification of factual queries."""
        test_queries = [
            "What is Section 54?",
            "What are the conditions for exemption?",
            "Define capital gains",
            "What does Section 80C cover?",
        ]
        for query in test_queries:
            query_type, _ = self.classifier.classify(query)
            assert query_type == QueryType.FACTUAL, f"Failed for: {query}"

    def test_procedural_query_classification(self):
        """Test classification of procedural queries."""
        test_queries = [
            "How to claim Section 54 exemption?",
            "Steps to file ITR-1",
            "Process for claiming deduction",
            "How can I get tax benefit?",
        ]
        for query in test_queries:
            query_type, _ = self.classifier.classify(query)
            assert query_type == QueryType.PROCEDURAL, f"Failed for: {query}"

    def test_comparative_query_classification(self):
        """Test classification of comparative queries."""
        test_queries = [
            "Section 54 vs 54F difference",
            "Compare 80C and 80D",
            "Difference between ITR-1 and ITR-2",  # Simpler phrasing
        ]
        for query in test_queries:
            query_type, _ = self.classifier.classify(query)
            assert query_type == QueryType.COMPARATIVE, f"Failed for: {query}"

    def test_computational_query_classification(self):
        """Test classification of computational queries."""
        test_queries = [
            "Calculate tax on 15 lakh income",
            "How much tax on property sale?",
            "Compute LTCG for individual",
        ]
        for query in test_queries:
            query_type, _ = self.classifier.classify(query)
            assert query_type == QueryType.COMPUTATIONAL, f"Failed for: {query}"

    def test_exploratory_query_classification(self):
        """Test classification of exploratory queries."""
        test_queries = [
            "Tell me about capital gains",
            "Explain GST return filing",
            "Overview of Section 80C",  # More specific to avoid ambiguity
        ]
        for query in test_queries:
            query_type, _ = self.classifier.classify(query)
            assert query_type == QueryType.EXPLORATORY, f"Failed for: {query}"

    def test_response_format_mapping(self):
        """Test that query types map to correct response formats."""
        test_cases = [
            ("What is Section 54?", ResponseFormat.PROSE_WITH_CITATION),
            ("How to claim exemption?", ResponseFormat.NUMBERED_STEPS),
            ("Compare 54 and 54F", ResponseFormat.COMPARISON_TABLE),
            ("Calculate tax on 10 lakhs", ResponseFormat.CALCULATION_BREAKDOWN),
            ("Tell me about deductions", ResponseFormat.OVERVIEW_WITH_SECTIONS),
        ]
        for query, expected_format in test_cases:
            _, response_format = self.classifier.classify(query)
            assert response_format == expected_format, f"Failed for: {query}"

    def test_implicit_preference_detection_multi(self):
        """Test detection of implicit multi-scenario preference."""
        query = "What are the options for tax saving?"
        overrides = self.classifier.detect_implicit_preference(query)
        assert overrides.get('response_mode') == ResponseMode.MULTI

    def test_implicit_preference_detection_single(self):
        """Test detection of implicit single-answer preference."""
        query = "Just tell me the exemption limit"
        overrides = self.classifier.detect_implicit_preference(query)
        assert overrides.get('response_mode') == ResponseMode.SINGLE


# ============================================================================
# EntityExtractor Tests
# ============================================================================

class TestEntityExtractor:
    """Tests for EntityExtractor."""

    def setup_method(self):
        self.extractor = EntityExtractor()

    def test_section_extraction(self):
        """Test extraction of section numbers."""
        test_cases = [
            ("What is Section 54?", ["54"]),
            ("Section 80C deduction limit", ["80C"]),
            ("Sec. 54F exemption", ["54F"]),
            ("Under u/s 194", ["194"]),
        ]
        for query, expected in test_cases:
            entities = self.extractor.extract(query)
            assert any(s in entities.sections for s in expected), f"Failed for: {query}"

    def test_amount_extraction(self):
        """Test extraction of amounts."""
        test_cases = [
            ("Tax on Rs. 50,00,000", True),
            ("Income of 15 lakhs", True),
            ("Deduction upto Rs 1,50,000", True),
        ]
        for query, should_have_amount in test_cases:
            entities = self.extractor.extract(query)
            has_amount = len(entities.amounts) > 0
            assert has_amount == should_have_amount, f"Failed for: {query}"

    def test_entity_type_extraction(self):
        """Test extraction of entity types."""
        test_cases = [
            ("Tax for individual", "individual"),
            ("Company income tax", "company"),
            ("HUF taxation rules", "huf"),
        ]
        for query, expected_type in test_cases:
            entities = self.extractor.extract(query)
            assert expected_type in entities.entity_types, f"Failed for: {query}"

    def test_asset_type_extraction(self):
        """Test extraction of asset types."""
        test_cases = [
            ("Property sale tax", "property"),
            ("Shares capital gains", "shares"),
            ("Mutual fund redemption", "mutual_funds"),
        ]
        for query, expected_type in test_cases:
            entities = self.extractor.extract(query)
            assert expected_type in entities.asset_types, f"Failed for: {query}"

    def test_time_period_extraction(self):
        """Test extraction of time periods."""
        query = "Property held for 3 years"
        entities = self.extractor.extract(query)
        assert len(entities.time_periods) > 0

    def test_date_extraction(self):
        """Test extraction of dates."""
        test_cases = [
            "FY 2024-25",
            "AY 2024-25",
        ]
        for query in test_cases:
            entities = self.extractor.extract(query)
            assert len(entities.dates) > 0, f"Failed for: {query}"

    def test_intent_extraction(self):
        """Test extraction of query intent."""
        test_cases = [
            ("Can I claim exemption?", "eligibility_check"),
            ("Calculate tax on income", "calculation"),
            ("Difference between sections", "comparison"),
            ("How to file return", "procedure"),
            ("What is Section 54", "definition"),
        ]
        for query, expected_intent in test_cases:
            entities = self.extractor.extract(query)
            assert entities.intent == expected_intent, f"Failed for: {query}"

    def test_act_inference(self):
        """Test inference of act from section."""
        query = "What is Section 54?"
        entities = self.extractor.extract(query)
        assert "Income Tax Act" in entities.acts


# ============================================================================
# ContextBuilder Tests
# ============================================================================

class TestContextBuilder:
    """Tests for ContextBuilder."""

    def setup_method(self):
        self.builder = ContextBuilder(max_context_tokens=5000)

    def test_context_building(self):
        """Test basic context building."""
        chunks = create_mock_chunks()
        context_str, context_chunks = self.builder.build_context(
            chunks=chunks,
            query_type=QueryType.FACTUAL
        )
        assert len(context_str) > 0
        assert len(context_chunks) > 0
        assert "EXCERPT 1" in context_str

    def test_token_budget_respect(self):
        """Test that context respects token budget."""
        builder = ContextBuilder(max_context_tokens=100)  # Very small budget
        chunks = create_mock_chunks()
        context_str, context_chunks = builder.build_context(
            chunks=chunks,
            query_type=QueryType.FACTUAL
        )
        # Should fit within budget
        estimated_tokens = len(context_str) // 4
        assert estimated_tokens <= 150  # Some tolerance

    def test_chunk_ordering_relevance(self):
        """Test relevance-first ordering."""
        chunks = create_mock_chunks()
        _, context_chunks = self.builder.build_context(
            chunks=chunks,
            query_type=QueryType.FACTUAL
        )
        # Should be ordered by score (highest first)
        scores = [c.score for c in context_chunks]
        assert scores == sorted(scores, reverse=True)

    def test_source_metadata_in_context(self):
        """Test that source metadata appears in context."""
        chunks = create_mock_chunks()
        context_str, _ = self.builder.build_context(
            chunks=chunks,
            query_type=QueryType.FACTUAL
        )
        assert "Source:" in context_str
        assert "Income Tax Act" in context_str


# ============================================================================
# PromptBuilder Tests
# ============================================================================

class TestPromptBuilder:
    """Tests for PromptBuilder."""

    def test_prompt_building_default_domain(self):
        """Test prompt building with default domain."""
        builder = PromptBuilder(domain="general")
        preferences = UserPreferences()

        prompt = builder.build_prompt(
            query="What is Section 54?",
            context="Test context here",
            query_type=QueryType.FACTUAL,
            response_format=ResponseFormat.PROSE_WITH_CITATION,
            user_preferences=preferences
        )

        assert "[SYSTEM CONTEXT]" in prompt
        assert "[RETRIEVED CONTEXT]" in prompt
        assert "[USER QUERY]" in prompt
        assert "What is Section 54?" in prompt

    def test_prompt_building_tax_domain(self):
        """Test prompt building with tax domain."""
        builder = PromptBuilder(domain="tax")
        preferences = UserPreferences()

        prompt = builder.build_prompt(
            query="What is Section 54?",
            context="Test context",
            query_type=QueryType.FACTUAL,
            response_format=ResponseFormat.PROSE_WITH_CITATION,
            user_preferences=preferences
        )

        assert "tax" in prompt.lower()
        assert "Chartered Accountants" in prompt or "citation" in prompt.lower()

    def test_format_instructions_included(self):
        """Test that format instructions are included."""
        builder = PromptBuilder()
        preferences = UserPreferences()

        prompt = builder.build_prompt(
            query="How to claim deduction?",
            context="Test context",
            query_type=QueryType.PROCEDURAL,
            response_format=ResponseFormat.NUMBERED_STEPS,
            user_preferences=preferences
        )

        assert "numbered steps" in prompt.lower() or "steps" in prompt.lower()

    def test_confidence_instructions(self):
        """Test confidence instructions when enabled."""
        builder = PromptBuilder()
        preferences = UserPreferences(
            show_confidence=True,
            confidence_display=ConfidenceDisplay.LABEL
        )

        prompt = builder.build_prompt(
            query="Test query",
            context="Test context",
            query_type=QueryType.FACTUAL,
            response_format=ResponseFormat.PROSE_WITH_CITATION,
            user_preferences=preferences
        )

        assert "STATED" in prompt or "INFERRED" in prompt


# ============================================================================
# CitationManager Tests
# ============================================================================

class TestCitationManager:
    """Tests for CitationManager."""

    def setup_method(self):
        self.manager = CitationManager()

    def test_citation_extraction_brackets(self):
        """Test extraction of bracket citations."""
        response = "The exemption is available [Section 54] for property sale."
        citations = self.manager.extract_citations(response)
        assert "Section 54" in citations

    def test_citation_extraction_multiple(self):
        """Test extraction of multiple citations."""
        response = "Under [Section 54] and [Section 54F], exemption is available."
        citations = self.manager.extract_citations(response)
        assert len(citations) >= 2

    def test_citation_verification(self):
        """Test citation verification against context."""
        response = "Exemption under [Section 54] is available."
        chunks = [
            ContextChunk(
                chunk_id='1',
                content='Section 54 content',
                source='Income Tax Act',
                section='Section 54',
                page=125,
                hierarchy_path=None,
                score=0.9,
                token_count=100
            )
        ]

        verified, unverified = self.manager.verify_citations(response, chunks)
        assert len(verified) >= 1
        assert verified[0].verified

    def test_unverified_citation_detection(self):
        """Test detection of unverified citations."""
        response = "Under [Section 999] which does not exist."
        chunks = [
            ContextChunk(
                chunk_id='1',
                content='Section 54 content',
                source='Income Tax Act',
                section='Section 54',
                page=125,
                hierarchy_path=None,
                score=0.9,
                token_count=100
            )
        ]

        verified, unverified = self.manager.verify_citations(response, chunks)
        assert len(unverified) >= 1

    def test_citation_formatting_footnote(self):
        """Test footnote citation formatting."""
        citations = [
            Citation(
                citation_id='1',
                source='Section 54',
                document='Income Tax Act',
                page=125,
                verified=True
            )
        ]

        formatted = self.manager.format_citations(citations, CitationStyle.FOOTNOTE)
        assert "References:" in formatted
        assert "Section 54" in formatted

    def test_citation_formatting_hidden(self):
        """Test hidden citation formatting."""
        citations = [
            Citation(
                citation_id='1',
                source='Section 54',
                verified=True
            )
        ]

        formatted = self.manager.format_citations(citations, CitationStyle.HIDDEN)
        assert formatted == ""


# ============================================================================
# ConversationMemory Tests
# ============================================================================

class TestConversationMemory:
    """Tests for ConversationMemory."""

    def setup_method(self):
        self.memory = ConversationMemory()

    def test_session_creation(self):
        """Test session creation."""
        session_id = self.memory.create_session()
        assert session_id is not None
        session = self.memory.get_session(session_id)
        assert session is not None
        assert session.session_id == session_id

    def test_follow_up_detection(self):
        """Test detection of follow-up queries."""
        session_id = self.memory.create_session()

        # First query - not a follow-up (no history)
        assert not self.memory.is_follow_up("What is Section 54?", session_id)

        # Add a turn
        self.memory.add_turn(
            session_id=session_id,
            query="What is Section 54?",
            resolved_query="What is Section 54?",
            query_type=QueryType.FACTUAL,
            entities=ExtractedEntities(sections=["54"]),
            chunk_ids=["chunk_1"],
            response="Section 54 provides exemption...",
            cited_sections=["Section 54"],
            confidence=0.9
        )

        # Follow-up with pronoun
        assert self.memory.is_follow_up("What are its conditions?", session_id)

    def test_reference_resolution(self):
        """Test pronoun resolution in follow-ups."""
        session_id = self.memory.create_session()

        # Add first turn
        self.memory.add_turn(
            session_id=session_id,
            query="What is Section 54?",
            resolved_query="What is Section 54?",
            query_type=QueryType.FACTUAL,
            entities=ExtractedEntities(sections=["54"]),
            chunk_ids=["chunk_1"],
            response="Section 54 provides exemption...",
            cited_sections=["Section 54"],
            confidence=0.9
        )

        # Resolve reference
        resolved = self.memory.resolve_references("What are its conditions?", session_id)
        assert "Section 54" in resolved

    def test_conversation_context_retrieval(self):
        """Test retrieval of conversation context."""
        session_id = self.memory.create_session()

        # Add turn
        self.memory.add_turn(
            session_id=session_id,
            query="What is Section 54?",
            resolved_query="What is Section 54?",
            query_type=QueryType.FACTUAL,
            entities=ExtractedEntities(sections=["54"]),
            chunk_ids=["chunk_1"],
            response="Section 54 provides exemption...",
            cited_sections=["Section 54"],
            confidence=0.9
        )

        context = self.memory.get_conversation_context(session_id)
        assert "What is Section 54?" in context
        assert "Section 54 provides" in context

    def test_active_filters(self):
        """Test accumulation of active filters."""
        session_id = self.memory.create_session()

        # Add turn with entity type
        self.memory.add_turn(
            session_id=session_id,
            query="Individual tax question",
            resolved_query="Individual tax question",
            query_type=QueryType.FACTUAL,
            entities=ExtractedEntities(entity_types=["individual"]),
            chunk_ids=["chunk_1"],
            response="Answer...",
            cited_sections=[],
            confidence=0.9
        )

        filters = self.memory.get_active_filters(session_id)
        assert filters.get('entity_type') == 'individual'


# ============================================================================
# ResponseGenerator Tests
# ============================================================================

class TestResponseGenerator:
    """Tests for ResponseGenerator."""

    def setup_method(self):
        self.generator = create_response_generator(
            llm_provider=None,  # No LLM for testing
            domain="general"
        )

    def test_query_analysis(self):
        """Test query analysis."""
        analysis = self.generator.analyze_query("What is Section 54?")

        assert analysis.original_query == "What is Section 54?"
        assert analysis.query_type == QueryType.FACTUAL
        assert "54" in analysis.entities.sections

    def test_response_generation_without_llm(self):
        """Test response generation in fallback mode."""
        chunks = create_mock_chunks()
        response = self.generator.generate(
            query="What is Section 54?",
            retrieved_chunks=chunks
        )

        assert response.response_id is not None
        assert len(response.answer) > 0
        assert response.query_type == QueryType.FACTUAL

    def test_confidence_calculation(self):
        """Test confidence score calculation."""
        chunks = create_mock_chunks()
        response = self.generator.generate(
            query="What is Section 54?",
            retrieved_chunks=chunks
        )

        assert 0.0 <= response.confidence_score <= 1.0
        assert response.confidence_level in ["HIGH", "MEDIUM", "LOW"]

    def test_session_based_generation(self):
        """Test generation with session context."""
        session_id = self.generator.memory.create_session()

        # First query
        chunks = create_mock_chunks()
        response1 = self.generator.generate(
            query="What is Section 54?",
            retrieved_chunks=chunks,
            session_id=session_id
        )

        # Check turn was added
        session = self.generator.memory.get_session(session_id)
        assert len(session.turns) == 1

    def test_user_preferences_applied(self):
        """Test that user preferences are applied."""
        chunks = create_mock_chunks()
        preferences = UserPreferences(
            show_confidence=True,
            confidence_display=ConfidenceDisplay.LABEL
        )

        response = self.generator.generate(
            query="What is Section 54?",
            retrieved_chunks=chunks,
            user_preferences=preferences
        )

        # Confidence should be in response
        assert "Confidence:" in response.answer or response.confidence_level in response.answer

    def test_metadata_in_response(self):
        """Test that metadata is included in response."""
        chunks = create_mock_chunks()
        response = self.generator.generate(
            query="What is Section 54?",
            retrieved_chunks=chunks
        )

        assert 'entities' in response.metadata
        assert 'context_chunks' in response.metadata

    def test_empty_chunks_handling(self):
        """Test handling of empty chunks."""
        response = self.generator.generate(
            query="What is Section 54?",
            retrieved_chunks=[]
        )

        assert response.confidence_score == 0.0
        assert "couldn't find" in response.answer.lower()


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests for the generation pipeline."""

    def test_full_pipeline_flow(self):
        """Test complete pipeline from query to response."""
        # Create generator
        generator = create_response_generator(domain="tax")

        # Create chunks
        chunks = create_mock_chunks()

        # Create session
        session_id = generator.memory.create_session(
            UserPreferences(
                response_mode=ResponseMode.AUTO,
                show_confidence=True
            )
        )

        # First query
        response1 = generator.generate(
            query="What is Section 54?",
            retrieved_chunks=chunks,
            session_id=session_id
        )

        assert response1.query_type == QueryType.FACTUAL
        assert len(response1.answer) > 0

        # Follow-up query
        response2 = generator.generate(
            query="What are its conditions?",
            retrieved_chunks=chunks,
            session_id=session_id
        )

        # Should have resolved reference
        assert response2.metadata.get('is_follow_up', False) or 'Section 54' in response2.metadata.get('resolved_query', '')

    def test_different_query_types(self):
        """Test different query type handling."""
        generator = create_response_generator()
        chunks = create_mock_chunks()

        test_cases = [
            ("What is Section 54?", QueryType.FACTUAL),
            ("How to claim exemption?", QueryType.PROCEDURAL),
            ("Compare 54 and 54F", QueryType.COMPARATIVE),
            ("Tell me about capital gains", QueryType.EXPLORATORY),
        ]

        for query, expected_type in test_cases:
            response = generator.generate(query=query, retrieved_chunks=chunks)
            assert response.query_type == expected_type, f"Failed for: {query}"


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
