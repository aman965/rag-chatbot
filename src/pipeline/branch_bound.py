"""
Branch-and-Bound Multi-Solution Retrieval System

This module implements:
1. Ambiguity detection for queries
2. Multi-path interpretation generation
3. Branch exploration with confidence scoring
4. Pruning of low-confidence branches
5. Multi-scenario response generation

Reference: PDF5_Branch_and_Bound_Retrieval.pdf
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple, Set
from enum import Enum
import numpy as np

from .chunking import Chunk
from .retrieval import SearchResult, HybridRetriever

logger = logging.getLogger(__name__)


class ConfidenceLevel(Enum):
    """Confidence level for display."""
    HIGH = "high"      # 0.80 - 1.00
    MEDIUM = "medium"  # 0.60 - 0.79
    LOW = "low"        # 0.40 - 0.59
    PRUNED = "pruned"  # Below 0.40


class AmbiguityType(Enum):
    """Types of query ambiguity."""
    MISSING_ENTITY = "missing_entity"
    MISSING_TIME = "missing_time"
    CONDITIONAL_TERMS = "conditional_terms"
    SCATTERED_RESULTS = "scattered_results"
    SIMILAR_SCORES = "similar_scores"


@dataclass
class Interpretation:
    """A single interpretation of an ambiguous query."""
    id: str
    assumption: str
    description: str
    rephrased_query: str
    related_topics: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Branch:
    """A branch in the search tree with its retrieved results."""
    interpretation: Interpretation
    chunks: List[SearchResult] = field(default_factory=list)
    confidence: float = 0.0
    relevance_score: float = 0.0
    consistency_score: float = 0.0
    assumption_score: float = 0.0
    query_match_score: float = 0.0
    is_pruned: bool = False
    prune_reason: Optional[str] = None

    @property
    def confidence_level(self) -> ConfidenceLevel:
        """Get confidence level for display."""
        if self.confidence >= 0.80:
            return ConfidenceLevel.HIGH
        elif self.confidence >= 0.60:
            return ConfidenceLevel.MEDIUM
        elif self.confidence >= 0.40:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.PRUNED

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "interpretation": {
                "id": self.interpretation.id,
                "assumption": self.interpretation.assumption,
                "description": self.interpretation.description,
                "rephrased_query": self.interpretation.rephrased_query,
            },
            "confidence": self.confidence,
            "confidence_level": self.confidence_level.value,
            "scores": {
                "relevance": self.relevance_score,
                "consistency": self.consistency_score,
                "assumption": self.assumption_score,
                "query_match": self.query_match_score,
            },
            "chunks": [c.to_dict() for c in self.chunks],
            "is_pruned": self.is_pruned,
            "prune_reason": self.prune_reason,
        }


@dataclass
class MultiSolutionResponse:
    """Response with multiple solution scenarios."""
    query: str
    needs_clarification: bool
    branches: List[Branch]
    clarifying_questions: List[str] = field(default_factory=list)
    ambiguity_signals: List[AmbiguityType] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "needs_clarification": self.needs_clarification,
            "num_scenarios": len(self.branches),
            "branches": [b.to_dict() for b in self.branches if not b.is_pruned],
            "clarifying_questions": self.clarifying_questions,
            "ambiguity_signals": [s.value for s in self.ambiguity_signals],
        }


@dataclass
class BranchBoundConfig:
    """Configuration for branch-and-bound retrieval."""
    # Confidence thresholds
    absolute_threshold: float = 0.35
    relative_threshold: float = 0.5  # Relative to best branch
    high_confidence_threshold: float = 0.90  # Skip branching if above

    # Branch limits
    max_branches: int = 4
    min_branches: int = 1

    # Score weights (must sum to 1.0)
    relevance_weight: float = 0.40
    consistency_weight: float = 0.25
    assumption_weight: float = 0.25
    query_match_weight: float = 0.10

    # Ambiguity detection
    score_spread_threshold: float = 0.10  # Similar scores if spread < this
    scattered_section_threshold: int = 3  # Scattered if > N sections

    # Retrieval
    initial_top_k: int = 20
    branch_top_k: int = 5


class AmbiguityDetector:
    """
    Detects if a query is ambiguous and needs multi-solution retrieval.

    Signals of ambiguity:
    1. Missing entity type (individual/company)
    2. Missing time context
    3. Conditional keywords mapping to multiple concepts
    4. Scattered retrieval results across multiple sections
    5. Similar confidence scores in top results
    """

    # Entity keywords - presence indicates specificity
    ENTITY_KEYWORDS = {
        "individual", "company", "firm", "huf", "trust", "partnership",
        "corporate", "person", "resident", "nri", "non-resident",
        "salaried", "business", "professional"
    }

    # Time context keywords
    TIME_KEYWORDS = {
        "2023", "2024", "2025", "current", "previous", "this year",
        "last year", "fy", "ay", "financial year", "assessment year"
    }

    # Ambiguous terms that map to multiple concepts
    AMBIGUOUS_TERMS = {
        "tax": ["income tax", "gst", "customs", "property tax", "tds"],
        "exemption": ["section 54", "section 54f", "section 54ec", "section 80c", "section 80d"],
        "deduction": ["section 80c", "section 80d", "chapter vi-a", "business expenses"],
        "return": ["itr", "gstr", "tds return", "audit report"],
        "rate": ["tax rate", "tds rate", "interest rate", "depreciation rate"],
        "limit": ["exemption limit", "deduction limit", "threshold limit"],
        "due date": ["filing due date", "payment due date", "advance tax"],
        "penalty": ["late filing", "late payment", "underreporting"],
    }

    def __init__(self, config: Optional[BranchBoundConfig] = None):
        self.config = config or BranchBoundConfig()

    def detect(
        self,
        query: str,
        initial_results: List[SearchResult]
    ) -> Tuple[bool, List[AmbiguityType], Dict[str, Any]]:
        """
        Detect if query is ambiguous.

        Args:
            query: User query
            initial_results: Results from initial retrieval

        Returns:
            Tuple of (needs_branching, ambiguity_signals, metadata)
        """
        signals = []
        metadata = {
            "query_lower": query.lower(),
            "word_count": len(query.split()),
            "has_entity": False,
            "has_time": False,
            "ambiguous_terms": [],
            "unique_sections": set(),
            "score_spread": 0.0,
        }

        query_lower = query.lower()

        # Check 1: Missing entity type
        has_entity = any(kw in query_lower for kw in self.ENTITY_KEYWORDS)
        metadata["has_entity"] = has_entity
        if not has_entity and self._query_needs_entity(query_lower):
            signals.append(AmbiguityType.MISSING_ENTITY)

        # Check 2: Missing time context
        has_time = any(kw in query_lower for kw in self.TIME_KEYWORDS)
        metadata["has_time"] = has_time
        if not has_time and self._query_needs_time(query_lower):
            signals.append(AmbiguityType.MISSING_TIME)

        # Check 3: Conditional/ambiguous terms
        ambiguous_found = []
        for term, mappings in self.AMBIGUOUS_TERMS.items():
            if term in query_lower:
                # Check if query already specifies which meaning
                if not any(m in query_lower for m in mappings):
                    ambiguous_found.append(term)

        metadata["ambiguous_terms"] = ambiguous_found
        if ambiguous_found:
            signals.append(AmbiguityType.CONDITIONAL_TERMS)

        # Check 4: Scattered results
        if initial_results:
            sections = self._extract_unique_sections(initial_results[:10])
            metadata["unique_sections"] = sections
            if len(sections) > self.config.scattered_section_threshold:
                signals.append(AmbiguityType.SCATTERED_RESULTS)

        # Check 5: Similar scores in top results
        if len(initial_results) >= 3:
            scores = [r.score for r in initial_results[:5]]
            spread = max(scores) - min(scores)
            metadata["score_spread"] = spread
            if spread < self.config.score_spread_threshold:
                signals.append(AmbiguityType.SIMILAR_SCORES)

        needs_branching = len(signals) > 0

        return needs_branching, signals, metadata

    def _query_needs_entity(self, query: str) -> bool:
        """Check if query type typically needs entity specification."""
        entity_dependent_keywords = [
            "tax rate", "slab", "exemption limit", "deduction",
            "tds", "advance tax", "return"
        ]
        return any(kw in query for kw in entity_dependent_keywords)

    def _query_needs_time(self, query: str) -> bool:
        """Check if query type typically needs time specification."""
        time_dependent_keywords = [
            "due date", "limit", "rate", "threshold", "current"
        ]
        return any(kw in query for kw in time_dependent_keywords)

    def _extract_unique_sections(self, results: List[SearchResult]) -> Set[str]:
        """Extract unique section/topic identifiers from results."""
        sections = set()
        for result in results:
            # Try to extract section from content or metadata
            content = result.content.lower()

            # Look for section patterns
            section_match = re.search(r'section\s+(\d+[a-z]*)', content)
            if section_match:
                sections.add(f"section_{section_match.group(1)}")

            # Also check metadata
            if "section" in result.metadata:
                sections.add(result.metadata["section"])

        return sections


class InterpretationGenerator:
    """
    Generates different interpretations of an ambiguous query.

    Can use:
    1. Rule-based generation from ambiguous terms
    2. LLM-based generation for complex queries
    """

    # Default interpretation templates for common ambiguous scenarios
    INTERPRETATION_TEMPLATES = {
        "tax": [
            {
                "assumption": "Income tax for individuals",
                "description": "Direct tax on personal income",
                "topics": ["income tax", "itr", "slab rates"],
            },
            {
                "assumption": "GST (Goods and Services Tax)",
                "description": "Indirect tax on goods/services",
                "topics": ["gst", "gstr", "input credit"],
            },
            {
                "assumption": "TDS (Tax Deducted at Source)",
                "description": "Tax deducted by payer",
                "topics": ["tds", "form 26as", "tds rates"],
            },
        ],
        "exemption": [
            {
                "assumption": "Capital gains exemption on property (Section 54)",
                "description": "Exemption when reinvesting in residential property",
                "topics": ["section 54", "capital gains", "reinvestment"],
            },
            {
                "assumption": "Capital gains exemption via bonds (Section 54EC)",
                "description": "Exemption via investment in specified bonds",
                "topics": ["section 54ec", "bonds", "nhai", "rec"],
            },
            {
                "assumption": "General deductions under Chapter VI-A",
                "description": "Deductions under 80C, 80D, etc.",
                "topics": ["section 80c", "section 80d", "chapter vi-a"],
            },
        ],
        "return": [
            {
                "assumption": "Income Tax Return (ITR)",
                "description": "Annual income tax filing",
                "topics": ["itr", "income tax return", "filing"],
            },
            {
                "assumption": "GST Return (GSTR)",
                "description": "Periodic GST compliance filing",
                "topics": ["gstr-1", "gstr-3b", "gst return"],
            },
            {
                "assumption": "TDS Return",
                "description": "Quarterly TDS compliance filing",
                "topics": ["form 24q", "form 26q", "tds return"],
            },
        ],
    }

    def __init__(self, llm_provider=None):
        self.llm = llm_provider

    def generate(
        self,
        query: str,
        ambiguity_metadata: Dict[str, Any],
        use_llm: bool = False
    ) -> List[Interpretation]:
        """
        Generate interpretations for ambiguous query.

        Args:
            query: Original user query
            ambiguity_metadata: Metadata from ambiguity detection
            use_llm: Whether to use LLM for generation

        Returns:
            List of possible interpretations
        """
        if use_llm and self.llm:
            return self._generate_with_llm(query, ambiguity_metadata)
        else:
            return self._generate_rule_based(query, ambiguity_metadata)

    def _generate_rule_based(
        self,
        query: str,
        metadata: Dict[str, Any]
    ) -> List[Interpretation]:
        """Generate interpretations using rules/templates."""
        interpretations = []
        query_lower = metadata.get("query_lower", query.lower())

        # Generate from ambiguous terms found
        for term in metadata.get("ambiguous_terms", []):
            if term in self.INTERPRETATION_TEMPLATES:
                for i, template in enumerate(self.INTERPRETATION_TEMPLATES[term]):
                    interp = Interpretation(
                        id=f"{term}_{i}",
                        assumption=template["assumption"],
                        description=template["description"],
                        rephrased_query=self._rephrase_query(
                            query, term, template["assumption"]
                        ),
                        related_topics=template["topics"],
                    )
                    interpretations.append(interp)

        # If no ambiguous terms but missing entity, create entity-based interpretations
        if not interpretations and AmbiguityType.MISSING_ENTITY.value in str(metadata):
            entity_interpretations = [
                ("individual", "For individual taxpayers"),
                ("company", "For corporate entities"),
                ("firm", "For partnership firms"),
            ]
            for i, (entity, desc) in enumerate(entity_interpretations):
                interp = Interpretation(
                    id=f"entity_{i}",
                    assumption=f"Assuming {entity} taxpayer",
                    description=desc,
                    rephrased_query=f"{query} for {entity}",
                    related_topics=[entity],
                )
                interpretations.append(interp)

        # Deduplicate and limit
        seen = set()
        unique_interpretations = []
        for interp in interpretations:
            key = interp.assumption.lower()
            if key not in seen:
                seen.add(key)
                unique_interpretations.append(interp)

        return unique_interpretations[:6]  # Max 6 initial interpretations

    def _generate_with_llm(
        self,
        query: str,
        metadata: Dict[str, Any]
    ) -> List[Interpretation]:
        """Generate interpretations using LLM."""
        prompt = f"""You are a domain expert. The user asked: "{query}"

This query is ambiguous. List 3-5 different ways to interpret this query based on different assumptions or contexts.

For each interpretation, provide a JSON object with:
- assumption: The assumption being made
- description: Brief description of this interpretation
- rephrased_query: Query rephrased with the assumption explicit
- topics: List of related topics/sections

Return as a JSON array only, no other text."""

        try:
            response = self.llm.generate(prompt)

            # Parse JSON from response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())

                interpretations = []
                for i, item in enumerate(data):
                    interp = Interpretation(
                        id=f"llm_{i}",
                        assumption=item.get("assumption", ""),
                        description=item.get("description", ""),
                        rephrased_query=item.get("rephrased_query", query),
                        related_topics=item.get("topics", []),
                    )
                    interpretations.append(interp)

                return interpretations

        except Exception as e:
            logger.warning(f"LLM interpretation generation failed: {e}")

        # Fall back to rule-based
        return self._generate_rule_based(query, metadata)

    def _rephrase_query(self, query: str, term: str, assumption: str) -> str:
        """Rephrase query with explicit assumption."""
        # Extract key concept from assumption
        key_words = assumption.lower().split()[:3]
        key_phrase = " ".join(key_words)

        # Create rephrased query
        if term in query.lower():
            return f"{query} ({key_phrase})"
        return f"{query} - {key_phrase}"


class ConfidenceScorer:
    """
    Calculates confidence scores for branches.

    Factors:
    1. Retrieval relevance (40%) - Average similarity of chunks
    2. Chunk consistency (25%) - Do chunks agree/come from same section
    3. Assumption likelihood (25%) - Prior probability of assumption
    4. Query match (10%) - How well interpretation matches query
    """

    # Prior probabilities for common assumptions (domain-specific)
    ASSUMPTION_PRIORS = {
        "individual": 0.50,
        "company": 0.25,
        "firm": 0.15,
        "long-term": 0.40,
        "short-term": 0.30,
        "section 54": 0.35,
        "section 54ec": 0.20,
        "section 54f": 0.25,
        "gst": 0.30,
        "income tax": 0.40,
        "tds": 0.25,
    }

    def __init__(self, config: Optional[BranchBoundConfig] = None):
        self.config = config or BranchBoundConfig()

    def calculate(
        self,
        branch: Branch,
        query: str
    ) -> float:
        """
        Calculate overall confidence for a branch.

        Args:
            branch: Branch with retrieved chunks
            query: Original query

        Returns:
            Confidence score between 0 and 1
        """
        # 1. Retrieval relevance
        relevance = self._calculate_relevance(branch.chunks)
        branch.relevance_score = relevance

        # 2. Chunk consistency
        consistency = self._calculate_consistency(branch.chunks)
        branch.consistency_score = consistency

        # 3. Assumption likelihood
        assumption = self._calculate_assumption_likelihood(branch.interpretation)
        branch.assumption_score = assumption

        # 4. Query match
        query_match = self._calculate_query_match(query, branch.interpretation)
        branch.query_match_score = query_match

        # Weighted combination
        confidence = (
            self.config.relevance_weight * relevance +
            self.config.consistency_weight * consistency +
            self.config.assumption_weight * assumption +
            self.config.query_match_weight * query_match
        )

        branch.confidence = confidence
        return confidence

    def _calculate_relevance(self, chunks: List[SearchResult]) -> float:
        """Calculate average relevance of retrieved chunks."""
        if not chunks:
            return 0.0

        scores = [c.score for c in chunks]
        return sum(scores) / len(scores)

    def _calculate_consistency(self, chunks: List[SearchResult]) -> float:
        """Calculate how consistent/focused the chunks are."""
        if not chunks:
            return 0.0

        # Check if chunks come from same document/section
        documents = set()
        sections = set()

        for chunk in chunks:
            if "document_name" in chunk.metadata:
                documents.add(chunk.metadata["document_name"])

            # Try to extract section from content
            section_match = re.search(
                r'section\s+(\d+[a-z]*)',
                chunk.content.lower()
            )
            if section_match:
                sections.add(section_match.group(1))

        # More focused (fewer unique sections) = higher consistency
        num_sections = len(sections) if sections else 1
        consistency = 1.0 / num_sections

        # Boost if all from same document
        if len(documents) == 1:
            consistency = min(1.0, consistency * 1.2)

        return min(1.0, consistency)

    def _calculate_assumption_likelihood(self, interp: Interpretation) -> float:
        """Calculate prior probability of the assumption."""
        assumption_lower = interp.assumption.lower()

        # Check for matches in prior knowledge
        max_prior = 0.3  # Default prior

        for key, prior in self.ASSUMPTION_PRIORS.items():
            if key in assumption_lower:
                max_prior = max(max_prior, prior)

        return max_prior

    def _calculate_query_match(self, query: str, interp: Interpretation) -> float:
        """Calculate how well interpretation matches query keywords."""
        query_words = set(query.lower().split())
        interp_words = set(interp.rephrased_query.lower().split())

        # How many query words are preserved
        if not query_words:
            return 0.5

        preserved = len(query_words.intersection(interp_words))
        match_ratio = preserved / len(query_words)

        return match_ratio


class BranchPruner:
    """
    Prunes low-confidence branches.

    Pruning rules:
    1. Absolute threshold: Remove if confidence < 0.35
    2. Relative threshold: Remove if < 50% of best
    3. Contradiction: Remove if contradicts query
    4. Max branches: Keep at most 4
    5. Min branches: Always keep at least 1
    """

    def __init__(self, config: Optional[BranchBoundConfig] = None):
        self.config = config or BranchBoundConfig()

    def prune(
        self,
        branches: List[Branch],
        query: str
    ) -> List[Branch]:
        """
        Prune branches and return sorted list.

        Args:
            branches: List of branches with confidence scores
            query: Original query for contradiction checking

        Returns:
            Pruned and sorted list of branches
        """
        if not branches:
            return branches

        # Sort by confidence (descending)
        branches = sorted(branches, key=lambda b: b.confidence, reverse=True)

        best_confidence = branches[0].confidence

        for branch in branches:
            # Rule 1: Absolute threshold
            if branch.confidence < self.config.absolute_threshold:
                branch.is_pruned = True
                branch.prune_reason = f"Below absolute threshold ({self.config.absolute_threshold})"
                continue

            # Rule 2: Relative threshold
            relative_threshold = best_confidence * self.config.relative_threshold
            if branch.confidence < relative_threshold:
                branch.is_pruned = True
                branch.prune_reason = f"Below relative threshold ({relative_threshold:.2f})"
                continue

            # Rule 3: Contradiction check
            if self._contradicts_query(branch.interpretation, query):
                branch.is_pruned = True
                branch.prune_reason = "Contradicts query"
                continue

        # Rule 4: Max branches
        active_branches = [b for b in branches if not b.is_pruned]
        if len(active_branches) > self.config.max_branches:
            for branch in active_branches[self.config.max_branches:]:
                branch.is_pruned = True
                branch.prune_reason = f"Exceeds max branches ({self.config.max_branches})"

        # Rule 5: Min branches - ensure at least 1 remains
        active_branches = [b for b in branches if not b.is_pruned]
        if len(active_branches) < self.config.min_branches:
            # Restore best pruned branches
            pruned_branches = sorted(
                [b for b in branches if b.is_pruned],
                key=lambda b: b.confidence,
                reverse=True
            )
            for branch in pruned_branches[:self.config.min_branches - len(active_branches)]:
                branch.is_pruned = False
                branch.prune_reason = None

        return branches

    def _contradicts_query(self, interp: Interpretation, query: str) -> bool:
        """Check if interpretation contradicts query explicitly."""
        query_lower = query.lower()
        assumption_lower = interp.assumption.lower()

        # Check for explicit contradictions
        contradictions = [
            ("selling", "gift"),
            ("buying", "selling"),
            ("income", "expense"),
            ("individual", "company"),
            ("company", "individual"),
        ]

        for query_term, assumption_term in contradictions:
            if query_term in query_lower and assumption_term in assumption_lower:
                # Check it's not just mentioning both
                if query_term not in assumption_lower:
                    return True

        return False


class ClarifyingQuestionGenerator:
    """Generates clarifying questions based on branch differences."""

    def generate(
        self,
        branches: List[Branch]
    ) -> List[str]:
        """
        Generate questions that would help identify the correct branch.

        Args:
            branches: Active (non-pruned) branches

        Returns:
            List of clarifying questions
        """
        active_branches = [b for b in branches if not b.is_pruned]
        if len(active_branches) <= 1:
            return []

        questions = []
        differentiating_factors = set()

        # Find differences between branch assumptions
        for i, b1 in enumerate(active_branches):
            for b2 in active_branches[i + 1:]:
                factors = self._find_differentiating_factors(
                    b1.interpretation,
                    b2.interpretation
                )
                differentiating_factors.update(factors)

        # Generate questions for each factor
        for factor in differentiating_factors:
            question = self._factor_to_question(factor)
            if question and question not in questions:
                questions.append(question)

        return questions[:4]  # Max 4 questions

    def _find_differentiating_factors(
        self,
        interp1: Interpretation,
        interp2: Interpretation
    ) -> Set[str]:
        """Find factors that differentiate two interpretations."""
        factors = set()

        a1 = interp1.assumption.lower()
        a2 = interp2.assumption.lower()

        # Entity type differences
        if ("individual" in a1 and "company" in a2) or \
           ("company" in a1 and "individual" in a2):
            factors.add("entity_type")

        # Time period differences
        if ("long-term" in a1 and "short-term" in a2) or \
           ("short-term" in a1 and "long-term" in a2):
            factors.add("holding_period")

        # Tax type differences
        if ("gst" in a1 and "income" in a2) or \
           ("income" in a1 and "gst" in a2):
            factors.add("tax_type")

        # Section differences
        if "section 54" in a1 or "section 54" in a2:
            if a1 != a2:
                factors.add("exemption_type")

        # Asset type differences
        if ("property" in a1 or "house" in a1) and \
           ("bond" in a2 or "equity" in a2):
            factors.add("asset_type")

        return factors

    def _factor_to_question(self, factor: str) -> Optional[str]:
        """Convert differentiating factor to question."""
        questions = {
            "entity_type": "Are you an individual, company, or other entity type?",
            "holding_period": "How long have you held this asset? (Less than 2 years / More than 2 years)",
            "tax_type": "Is your query related to income tax, GST, or another tax?",
            "exemption_type": "What type of exemption are you looking for? (Property reinvestment / Bond investment / Other)",
            "asset_type": "What type of asset is involved? (Property / Shares / Bonds / Other)",
        }
        return questions.get(factor)


class MultiSolutionRetriever:
    """
    Main Branch-and-Bound retrieval pipeline.

    Combines:
    - Ambiguity detection
    - Interpretation generation
    - Branch exploration
    - Confidence scoring
    - Pruning
    - Response generation
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        config: Optional[BranchBoundConfig] = None,
        llm_provider=None
    ):
        self.retriever = hybrid_retriever
        self.config = config or BranchBoundConfig()
        self.llm = llm_provider

        # Initialize components
        self.ambiguity_detector = AmbiguityDetector(self.config)
        self.interpretation_generator = InterpretationGenerator(llm_provider)
        self.confidence_scorer = ConfidenceScorer(self.config)
        self.pruner = BranchPruner(self.config)
        self.question_generator = ClarifyingQuestionGenerator()

    def retrieve(
        self,
        query: str,
        force_branching: bool = False,
        use_llm_interpretations: bool = False
    ) -> MultiSolutionResponse:
        """
        Perform branch-and-bound retrieval.

        Args:
            query: User query
            force_branching: Force multi-solution even if not ambiguous
            use_llm_interpretations: Use LLM for interpretation generation

        Returns:
            MultiSolutionResponse with branches and clarifying questions
        """
        # Phase 1: Initial retrieval
        initial_results = self.retriever.search(
            query,
            top_k=self.config.initial_top_k
        )

        # Phase 2: Ambiguity detection
        needs_branching, signals, metadata = self.ambiguity_detector.detect(
            query,
            initial_results
        )

        # Check for high confidence single answer
        if initial_results and not force_branching:
            top_confidence = initial_results[0].score if initial_results else 0
            if top_confidence > self.config.high_confidence_threshold and not needs_branching:
                # Return single answer
                return self._single_answer_response(query, initial_results[:5])

        if not needs_branching and not force_branching:
            return self._single_answer_response(query, initial_results[:5])

        # Phase 3: Generate interpretations
        interpretations = self.interpretation_generator.generate(
            query,
            metadata,
            use_llm=use_llm_interpretations
        )

        if not interpretations:
            # Fallback to single answer if no interpretations generated
            return self._single_answer_response(query, initial_results[:5])

        # Phase 4: Explore branches
        branches = []
        for interp in interpretations:
            branch = self._explore_branch(interp)

            # Calculate confidence
            self.confidence_scorer.calculate(branch, query)

            branches.append(branch)

        # Phase 5: Pruning
        branches = self.pruner.prune(branches, query)

        # Phase 6: Generate response
        active_branches = [b for b in branches if not b.is_pruned]

        if len(active_branches) <= 1:
            # Single answer after pruning
            if active_branches:
                return self._single_branch_response(query, active_branches[0])
            else:
                return self._single_answer_response(query, initial_results[:5])

        # Multi-scenario response
        questions = self.question_generator.generate(branches)

        return MultiSolutionResponse(
            query=query,
            needs_clarification=True,
            branches=branches,
            clarifying_questions=questions,
            ambiguity_signals=signals,
        )

    def _explore_branch(self, interpretation: Interpretation) -> Branch:
        """Explore a single interpretation branch."""
        # Search with rephrased query
        results = self.retriever.search(
            interpretation.rephrased_query,
            top_k=self.config.branch_top_k
        )

        return Branch(
            interpretation=interpretation,
            chunks=results,
        )

    def _single_answer_response(
        self,
        query: str,
        results: List[SearchResult]
    ) -> MultiSolutionResponse:
        """Create response for unambiguous query."""
        # Create a single "default" interpretation
        interp = Interpretation(
            id="default",
            assumption="Direct answer",
            description="Query has clear single interpretation",
            rephrased_query=query,
        )

        branch = Branch(
            interpretation=interp,
            chunks=results,
            confidence=results[0].score if results else 0.0,
        )

        return MultiSolutionResponse(
            query=query,
            needs_clarification=False,
            branches=[branch],
        )

    def _single_branch_response(
        self,
        query: str,
        branch: Branch
    ) -> MultiSolutionResponse:
        """Create response with single surviving branch."""
        return MultiSolutionResponse(
            query=query,
            needs_clarification=False,
            branches=[branch],
        )


def create_multi_solution_retriever(
    hybrid_retriever: HybridRetriever,
    config: Optional[BranchBoundConfig] = None,
    llm_provider=None
) -> MultiSolutionRetriever:
    """
    Convenience function to create a multi-solution retriever.

    Args:
        hybrid_retriever: Underlying hybrid retriever
        config: Branch-and-bound configuration
        llm_provider: LLM for interpretation generation

    Returns:
        Configured MultiSolutionRetriever
    """
    return MultiSolutionRetriever(
        hybrid_retriever=hybrid_retriever,
        config=config,
        llm_provider=llm_provider
    )


# Export public API
__all__ = [
    "ConfidenceLevel",
    "AmbiguityType",
    "Interpretation",
    "Branch",
    "MultiSolutionResponse",
    "BranchBoundConfig",
    "AmbiguityDetector",
    "InterpretationGenerator",
    "ConfidenceScorer",
    "BranchPruner",
    "ClarifyingQuestionGenerator",
    "MultiSolutionRetriever",
    "create_multi_solution_retriever",
]
