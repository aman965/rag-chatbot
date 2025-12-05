"""
Query Processing and Response Generation Module

Implements the complete query-to-answer pipeline:
- Query classification and entity extraction
- Context assembly with token management
- Prompt engineering for professional domains
- Citation generation and verification
- Conversation memory for follow-ups
- Response generation with LLM integration

Reference: PDF6_Query_Processing_LLM_Integration.pdf
"""

import re
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime


class QueryType(Enum):
    """Types of queries that determine retrieval strategy and response format."""
    FACTUAL = "factual"           # "What is Section 54?"
    PROCEDURAL = "procedural"     # "How to claim 80C deduction?"
    COMPARATIVE = "comparative"   # "54 vs 54F difference?"
    COMPUTATIONAL = "computational"  # "Calculate tax on 15L income"
    AMBIGUOUS = "ambiguous"       # "Tax on property sale"
    EXPLORATORY = "exploratory"   # "Tell me about capital gains"


class ResponseFormat(Enum):
    """Response formatting styles based on query type."""
    PROSE_WITH_CITATION = "prose_with_citation"
    NUMBERED_STEPS = "numbered_steps"
    COMPARISON_TABLE = "comparison_table"
    CALCULATION_BREAKDOWN = "calculation_breakdown"
    MULTI_SCENARIO = "multi_scenario"
    OVERVIEW_WITH_SECTIONS = "overview_with_sections"


class ResponseMode(Enum):
    """User preference for response mode."""
    SINGLE = "single"   # Always one answer
    MULTI = "multi"     # Always show alternatives
    AUTO = "auto"       # System decides


class DetailLevel(Enum):
    """Response detail level."""
    BRIEF = "brief"
    STANDARD = "standard"
    DETAILED = "detailed"


class CitationStyle(Enum):
    """Citation display style."""
    INLINE = "inline"       # [Section 54]
    FOOTNOTE = "footnote"   # [1]... [1] Section 54
    DETAILED = "detailed"   # Section 54, ITA 1961, Page 127
    HIDDEN = "hidden"       # No visible citations


class ConfidenceDisplay(Enum):
    """Confidence indicator style."""
    SCORE = "score"     # Show numerical (0.85)
    LABEL = "label"     # Show HIGH/MEDIUM/LOW
    HIDDEN = "hidden"   # Don't show


@dataclass
class UserPreferences:
    """User preferences for response generation."""
    response_mode: ResponseMode = ResponseMode.AUTO
    show_confidence: bool = True
    confidence_display: ConfidenceDisplay = ConfidenceDisplay.LABEL
    detail_level: DetailLevel = DetailLevel.STANDARD
    citation_style: CitationStyle = CitationStyle.INLINE


@dataclass
class ExtractedEntities:
    """Entities extracted from a query."""
    sections: List[str] = field(default_factory=list)
    acts: List[str] = field(default_factory=list)
    amounts: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    time_periods: List[str] = field(default_factory=list)
    entity_types: List[str] = field(default_factory=list)  # individual, company, HUF
    asset_types: List[str] = field(default_factory=list)   # property, shares, bonds
    keywords: List[str] = field(default_factory=list)
    intent: Optional[str] = None  # eligibility_check, calculation, comparison


@dataclass
class QueryAnalysis:
    """Complete analysis of a user query."""
    original_query: str
    resolved_query: str  # After pronoun resolution
    query_type: QueryType
    response_format: ResponseFormat
    entities: ExtractedEntities
    is_follow_up: bool = False
    requires_clarification: bool = False
    confidence: float = 1.0


@dataclass
class Citation:
    """A citation reference."""
    citation_id: str
    source: str  # "Section 54"
    document: Optional[str] = None  # "Income Tax Act"
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    confidence: str = "STATED"  # STATED, INFERRED, UNCERTAIN
    verified: bool = False


@dataclass
class ConversationTurn:
    """A single turn in the conversation."""
    turn_id: int
    timestamp: datetime
    user_query: str
    resolved_query: str
    query_type: QueryType
    extracted_entities: ExtractedEntities
    retrieved_chunk_ids: List[str]
    response: str
    cited_sections: List[str]
    confidence_score: float


@dataclass
class ConversationState:
    """State of an ongoing conversation."""
    session_id: str
    user_preferences: UserPreferences
    turns: List[ConversationTurn] = field(default_factory=list)
    current_topic: Optional[str] = None
    current_document: Optional[str] = None
    discussed_sections: List[str] = field(default_factory=list)
    user_entity_type: Optional[str] = None  # From clarification
    amounts_mentioned: List[str] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextChunk:
    """A chunk prepared for context assembly."""
    chunk_id: str
    content: str
    source: str
    section: Optional[str]
    page: Optional[int]
    hierarchy_path: Optional[str]
    score: float
    token_count: int


@dataclass
class GeneratedResponse:
    """The final generated response."""
    response_id: str
    query: str
    answer: str
    citations: List[Citation]
    confidence_score: float
    confidence_level: str  # HIGH, MEDIUM, LOW
    query_type: QueryType
    response_format: ResponseFormat
    warnings: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class QueryClassifier:
    """Classifies queries into types for appropriate handling."""

    def __init__(self):
        # Query type patterns
        self.patterns = {
            QueryType.FACTUAL: [
                r'\bwhat is\b', r'\bwhat are\b', r'\bdefine\b',
                r'\bmeaning of\b', r'\bwhat does\b', r'\bwho is\b',
                r'\bwhen is\b', r'\bwhere is\b'
            ],
            QueryType.PROCEDURAL: [
                r'\bhow to\b', r'\bsteps to\b', r'\bprocess for\b',
                r'\bprocedure\b', r'\bhow can i\b', r'\bhow do i\b',
                r'\bway to\b', r'\bmethod to\b'
            ],
            QueryType.COMPARATIVE: [
                r'\bvs\b', r'\bversus\b', r'\bdifference between\b',
                r'\bcompare\b', r'\bcomparison\b', r'\bdistinguish\b',
                r'\bbetter\b.*\bor\b', r'\bwhich one\b'
            ],
            QueryType.COMPUTATIONAL: [
                r'\bcalculate\b', r'\bcompute\b', r'\btax on\b',
                r'\bhow much\b', r'\btotal\b.*\btax\b', r'\bamount\b',
                r'\bslab\b', r'\brate\b.*\bfor\b'
            ],
            QueryType.EXPLORATORY: [
                r'\btell me about\b', r'\bexplain\b', r'\boverview of\b',
                r'\bwhat all\b', r'\bdescribe\b', r'\belaborate\b',
                r'\bbrief\b.*\babout\b'
            ]
        }

        # Ambiguity signals
        self.ambiguity_keywords = [
            'tax', 'exemption', 'deduction', 'return', 'income',
            'property', 'capital', 'gains', 'loss'
        ]

        # Response format mapping
        self.format_map = {
            QueryType.FACTUAL: ResponseFormat.PROSE_WITH_CITATION,
            QueryType.PROCEDURAL: ResponseFormat.NUMBERED_STEPS,
            QueryType.COMPARATIVE: ResponseFormat.COMPARISON_TABLE,
            QueryType.COMPUTATIONAL: ResponseFormat.CALCULATION_BREAKDOWN,
            QueryType.AMBIGUOUS: ResponseFormat.MULTI_SCENARIO,
            QueryType.EXPLORATORY: ResponseFormat.OVERVIEW_WITH_SECTIONS
        }

    def classify(self, query: str, entities: ExtractedEntities = None) -> Tuple[QueryType, ResponseFormat]:
        """Classify a query and determine response format."""
        query_lower = query.lower()

        # Check patterns in priority order
        matched_type = None
        for query_type, patterns in self.patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    matched_type = query_type
                    break
            if matched_type:
                break

        # If we found a clear query type pattern, use it
        # Only check for ambiguity if no clear pattern or if it's already ambiguous
        if matched_type:
            # Only override to AMBIGUOUS if query is very generic
            # (no specific sections AND no clear procedural/computational intent)
            if matched_type not in [QueryType.PROCEDURAL, QueryType.COMPUTATIONAL, QueryType.COMPARATIVE]:
                if self._check_ambiguity(query_lower, entities, strict=True):
                    return QueryType.AMBIGUOUS, ResponseFormat.MULTI_SCENARIO
            return matched_type, self.format_map[matched_type]

        # Default classification based on other signals
        if self._check_ambiguity(query_lower, entities, strict=False):
            return QueryType.AMBIGUOUS, ResponseFormat.MULTI_SCENARIO

        # Default to factual
        return QueryType.FACTUAL, ResponseFormat.PROSE_WITH_CITATION

    def _check_ambiguity(self, query: str, entities: ExtractedEntities = None, strict: bool = False) -> bool:
        """Check if query is ambiguous.

        Args:
            query: The query string
            entities: Extracted entities
            strict: If True, require more signals to mark as ambiguous
        """
        # Missing specific entity
        generic_terms = ['tax', 'exemption', 'deduction', 'return', 'income', 'property']
        has_generic = any(term in query for term in generic_terms)

        # Has specific section reference
        has_specific = entities and (entities.sections or entities.acts)

        # If strict mode, only mark as ambiguous if truly vague
        if strict:
            # Need multiple generic terms AND no specifics
            generic_count = sum(1 for term in generic_terms if term in query)
            if generic_count < 2 or has_specific:
                return False

        # Ambiguous if generic without specifics
        if has_generic and not has_specific:
            # Check for missing entity type
            entity_markers = ['individual', 'company', 'firm', 'huf', 'trust']
            has_entity = any(marker in query for marker in entity_markers)

            # Check for missing time context
            time_markers = ['year', 'fy', 'ay', '202', '201', 'current', 'previous']
            has_time = any(marker in query for marker in time_markers)

            if not has_entity and not has_time:  # Changed from 'or' to 'and' - need both missing
                return True

        return False

    def detect_implicit_preference(self, query: str) -> Dict[str, Any]:
        """Detect implicit user preferences from query phrasing."""
        query_lower = query.lower()
        overrides = {}

        # Multi-scenario patterns
        multi_patterns = [
            r'what are the options', r'different ways', r'can you compare',
            r'what if', r'in what scenarios', r'alternatives'
        ]
        if any(re.search(p, query_lower) for p in multi_patterns):
            overrides['response_mode'] = ResponseMode.MULTI

        # Single answer patterns
        single_patterns = [
            r'just tell me', r'quick question', r'simply put',
            r'what exactly', r'straight answer'
        ]
        if any(re.search(p, query_lower) for p in single_patterns):
            overrides['response_mode'] = ResponseMode.SINGLE

        # Hide confidence patterns
        hide_patterns = [r'just need the answer', r"don't explain alternatives"]
        if any(re.search(p, query_lower) for p in hide_patterns):
            overrides['show_confidence'] = False

        # Show confidence patterns
        show_patterns = [r'how sure', r"what's the confidence", r'other possibilities']
        if any(re.search(p, query_lower) for p in show_patterns):
            overrides['show_confidence'] = True
            overrides['response_mode'] = ResponseMode.MULTI

        return overrides


class EntityExtractor:
    """Extracts entities from queries."""

    def __init__(self):
        # Section patterns for various legal domains
        self.section_patterns = [
            r'[Ss]ection\s+(\d+[A-Za-z]*)',
            r'[Ss]ec\.?\s*(\d+[A-Za-z]*)',
            r'\b(\d+[A-Z]?)\s+of\s+the\s+Act',
            r'[Uu]\/[Ss]\s*(\d+[A-Za-z]*)',
        ]

        # Act patterns
        self.act_patterns = [
            r'Income\s+Tax\s+Act',
            r'GST\s+Act',
            r'Companies\s+Act',
            r'CGST\s+Act',
            r'IGST\s+Act',
            r'ITA',
        ]

        # Amount patterns (Indian format)
        self.amount_patterns = [
            r'Rs\.?\s*([\d,]+(?:\.\d+)?)',
            r'INR\s*([\d,]+(?:\.\d+)?)',
            r'([\d,]+)\s*(?:lakhs?|lacs?)',
            r'([\d,]+)\s*(?:crores?|cr)',
            r'([\d,]+)\s*(?:thousand|k)',
        ]

        # Date/time patterns
        self.date_patterns = [
            r'FY\s*(\d{4}-?\d{2,4})',
            r'AY\s*(\d{4}-?\d{2,4})',
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{4}-\d{4})',
            r'(current|previous|last)\s+year',
        ]

        # Time period patterns
        self.time_period_patterns = [
            r'(\d+)\s*years?',
            r'(\d+)\s*months?',
            r'(\d+)\s*days?',
            r'within\s+(\d+)',
        ]

        # Entity type patterns
        self.entity_type_patterns = {
            'individual': [r'\bindividual\b', r'\bperson\b', r'\bsalaried\b'],
            'company': [r'\bcompany\b', r'\bcorporate\b', r'\bfirm\b'],
            'huf': [r'\bhuf\b', r'\bhindu undivided family\b'],
            'trust': [r'\btrust\b', r'\bcharitable\b'],
            'partnership': [r'\bpartnership\b', r'\bllp\b'],
        }

        # Asset type patterns
        self.asset_type_patterns = {
            'property': [r'\bproperty\b', r'\bhouse\b', r'\bflat\b', r'\bland\b', r'\breal estate\b'],
            'shares': [r'\bshares\b', r'\bstocks\b', r'\bequity\b'],
            'bonds': [r'\bbonds\b', r'\bdebentures\b'],
            'mutual_funds': [r'\bmutual fund\b', r'\bmf\b', r'\belss\b'],
            'gold': [r'\bgold\b', r'\bjewellery\b'],
        }

        # Intent keywords
        self.intent_patterns = {
            'eligibility_check': [r'\bcan\s+i\b', r'\beligible\b', r'\ballowed\b', r'\bqualify\b'],
            'calculation': [r'\bcalculate\b', r'\bhow\s+much\b', r'\btotal\b', r'\bamount\b'],
            'comparison': [r'\bcompare\b', r'\bdifference\b', r'\bvs\b', r'\bbetter\b'],
            'procedure': [r'\bhow\s+to\b', r'\bprocess\b', r'\bsteps\b', r'\bprocedure\b'],
            'definition': [r'\bwhat\s+is\b', r'\bdefine\b', r'\bmeaning\b'],
        }

    def extract(self, query: str) -> ExtractedEntities:
        """Extract all entities from a query."""
        entities = ExtractedEntities()
        query_lower = query.lower()

        # Extract sections
        for pattern in self.section_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            entities.sections.extend(matches)
        entities.sections = list(set(entities.sections))

        # Extract acts
        for pattern in self.act_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                entities.acts.append(pattern.replace(r'\s+', ' '))

        # Infer act from section if not explicit
        if entities.sections and not entities.acts:
            # Common sections imply Income Tax Act
            tax_sections = ['54', '54F', '54EC', '80C', '80D', '80G', '10', '194']
            if any(s in entities.sections for s in tax_sections):
                entities.acts.append('Income Tax Act')

        # Extract amounts
        for pattern in self.amount_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            entities.amounts.extend(matches)

        # Extract dates
        for pattern in self.date_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            entities.dates.extend(matches)

        # Extract time periods
        for pattern in self.time_period_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            entities.time_periods.extend([f"{m} {'years' if 'year' in query_lower else 'months'}" for m in matches])

        # Extract entity types
        for entity_type, patterns in self.entity_type_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    entities.entity_types.append(entity_type)
                    break

        # Extract asset types
        for asset_type, patterns in self.asset_type_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    entities.asset_types.append(asset_type)
                    break

        # Determine intent
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    entities.intent = intent
                    break
            if entities.intent:
                break

        # Extract general keywords
        # Remove common words and extract domain terms
        stopwords = {'the', 'is', 'are', 'what', 'how', 'can', 'i', 'a', 'an', 'to', 'for', 'of', 'in', 'on', 'and', 'or'}
        words = re.findall(r'\b\w+\b', query_lower)
        entities.keywords = [w for w in words if w not in stopwords and len(w) > 2]

        return entities


class ContextBuilder:
    """Assembles context from retrieved chunks for LLM prompt."""

    def __init__(
        self,
        max_context_tokens: int = 5000,
        ordering_strategy: str = "relevance_first"
    ):
        self.max_context_tokens = max_context_tokens
        self.ordering_strategy = ordering_strategy
        # Approximate: 1 token ≈ 4 characters for English
        self.chars_per_token = 4

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text."""
        return len(text) // self.chars_per_token

    def build_context(
        self,
        chunks: List[Any],  # SearchResult or similar
        query_type: QueryType,
        max_chunks: int = 7
    ) -> Tuple[str, List[ContextChunk]]:
        """Build context string from retrieved chunks."""

        # Convert to ContextChunk format
        context_chunks = []
        for chunk in chunks:
            # Handle different chunk formats
            content = getattr(chunk, 'content', str(chunk))
            chunk_id = getattr(chunk, 'chunk_id', str(uuid.uuid4())[:8])

            # Get metadata
            metadata = getattr(chunk, 'metadata', {})
            if hasattr(metadata, '__dict__'):
                metadata = metadata.__dict__

            ctx_chunk = ContextChunk(
                chunk_id=chunk_id,
                content=content,
                source=metadata.get('document_name', 'Unknown'),
                section=metadata.get('section', None),
                page=metadata.get('page_numbers', [None])[0] if metadata.get('page_numbers') else None,
                hierarchy_path=metadata.get('hierarchy_path', None),
                score=getattr(chunk, 'score', 0.0),
                token_count=self.estimate_tokens(content)
            )
            context_chunks.append(ctx_chunk)

        # Order chunks based on strategy and query type
        ordered_chunks = self._order_chunks(context_chunks, query_type)

        # Select chunks within token budget
        selected_chunks = self._select_within_budget(ordered_chunks, max_chunks)

        # Remove overlapping content
        selected_chunks = self._remove_overlap(selected_chunks)

        # Format context string
        context_str = self._format_context(selected_chunks)

        return context_str, selected_chunks

    def _order_chunks(self, chunks: List[ContextChunk], query_type: QueryType) -> List[ContextChunk]:
        """Order chunks based on strategy and query type."""

        if query_type == QueryType.PROCEDURAL:
            # Chronological order for procedures
            return sorted(chunks, key=lambda c: (c.page or 0, c.chunk_id))

        elif query_type == QueryType.EXPLORATORY:
            # Hierarchical: summaries first, then details
            return sorted(chunks, key=lambda c: (
                0 if 'summary' in (c.hierarchy_path or '').lower() else 1,
                -c.score
            ))

        elif query_type == QueryType.COMPARATIVE:
            # Group by section for comparison
            return sorted(chunks, key=lambda c: (c.section or '', -c.score))

        else:
            # Default: relevance first
            return sorted(chunks, key=lambda c: -c.score)

    def _select_within_budget(self, chunks: List[ContextChunk], max_chunks: int) -> List[ContextChunk]:
        """Select chunks within token budget."""
        selected = []
        current_tokens = 0

        for chunk in chunks[:max_chunks * 2]:  # Consider more than max for budget
            if len(selected) >= max_chunks:
                break

            if current_tokens + chunk.token_count > self.max_context_tokens:
                # Try to fit partial if it's the first chunk
                if len(selected) == 0:
                    # Truncate first chunk to fit
                    max_chars = self.max_context_tokens * self.chars_per_token
                    chunk.content = chunk.content[:max_chars]
                    chunk.token_count = self.max_context_tokens
                    selected.append(chunk)
                break

            selected.append(chunk)
            current_tokens += chunk.token_count

        return selected

    def _remove_overlap(self, chunks: List[ContextChunk]) -> List[ContextChunk]:
        """Remove overlapping content between adjacent chunks."""
        if len(chunks) <= 1:
            return chunks

        processed = [chunks[0]]
        for i, chunk in enumerate(chunks[1:], 1):
            prev_content = processed[-1].content
            curr_content = chunk.content

            # Find overlap at the end of previous and start of current
            overlap_size = min(200, len(prev_content) // 4, len(curr_content) // 4)

            if overlap_size > 0:
                prev_end = prev_content[-overlap_size:]
                for j in range(overlap_size, 0, -10):
                    if prev_end[-j:] in curr_content[:overlap_size * 2]:
                        # Found overlap, remove from current
                        overlap_text = prev_end[-j:]
                        overlap_pos = curr_content.find(overlap_text)
                        if overlap_pos != -1 and overlap_pos < overlap_size:
                            chunk.content = curr_content[overlap_pos + len(overlap_text):]
                            chunk.token_count = self.estimate_tokens(chunk.content)
                        break

            processed.append(chunk)

        return processed

    def _format_context(self, chunks: List[ContextChunk]) -> str:
        """Format chunks into context string."""
        parts = []

        for i, chunk in enumerate(chunks, 1):
            header = f"--- EXCERPT {i} ---"
            source_line = f"Source: {chunk.source}"
            if chunk.section:
                source_line += f", {chunk.section}"
            if chunk.page:
                source_line += f", Page {chunk.page}"

            hierarchy_line = ""
            if chunk.hierarchy_path:
                hierarchy_line = f"Hierarchy: {chunk.hierarchy_path}\n"

            parts.append(f"{header}\n{source_line}\n{hierarchy_line}{chunk.content}")

        return "\n\n".join(parts)


class PromptBuilder:
    """Builds prompts for LLM generation."""

    def __init__(self, domain: str = "general"):
        self.domain = domain
        self._init_system_prompts()
        self._init_format_instructions()

    def _init_system_prompts(self):
        """Initialize domain-specific system prompts."""
        self.system_prompts = {
            "tax": """You are an expert tax and legal research assistant helping Chartered
Accountants and tax professionals in India.

CORE PRINCIPLES:
1. Answer ONLY based on the provided context excerpts
2. If information is not in context, clearly state "I don't have
   information about this in the provided documents"
3. ALWAYS cite sources using format: [Section X of Act Name]
4. When multiple interpretations exist, present ALL of them
5. For numerical queries, show step-by-step calculations
6. Use precise legal terminology from the source documents
7. If a query is ambiguous, ask for clarification OR present scenarios

FORMATTING RULES:
- Use bullet points for lists of conditions or requirements
- Use numbered steps for procedures
- Present amounts in Indian format (e.g., Rs. 50,00,000 or 50 lakhs)
- Include effective dates when relevant
- Mention amendments if the law has changed recently

PROHIBITED:
- Do NOT make up section numbers or provisions
- Do NOT give advice beyond what the documents state
- Do NOT use phrases like "I think" or "probably"
- Do NOT hallucinate case names or citations""",

            "legal": """You are an expert legal research assistant helping legal professionals.

CORE PRINCIPLES:
1. Answer ONLY based on the provided context excerpts
2. If information is not in context, clearly state "This information is not available in the provided documents"
3. ALWAYS cite sources with proper legal citation format
4. Present multiple interpretations when they exist
5. Use precise legal terminology
6. Note any jurisdictional limitations

PROHIBITED:
- Do NOT make up case citations or section numbers
- Do NOT provide legal advice beyond document content
- Do NOT hallucinate precedents""",

            "technical": """You are an expert technical documentation assistant.

CORE PRINCIPLES:
1. Answer ONLY based on the provided documentation
2. If information is not in context, say "This is not covered in the documentation"
3. Cite specific sections, chapters, or page numbers
4. Provide step-by-step instructions for procedures
5. Include relevant warnings or prerequisites

PROHIBITED:
- Do NOT make up API endpoints or function names
- Do NOT guess implementation details
- Do NOT provide outdated information""",

            "general": """You are an expert research assistant.

CORE PRINCIPLES:
1. Answer ONLY based on the provided context excerpts
2. If information is not in context, clearly state so
3. Always cite your sources
4. Present multiple perspectives when relevant
5. Be precise and factual

PROHIBITED:
- Do NOT make up information
- Do NOT hallucinate sources
- Do NOT speculate beyond the context"""
        }

    def _init_format_instructions(self):
        """Initialize format-specific instructions."""
        self.format_instructions = {
            ResponseFormat.PROSE_WITH_CITATION:
                "Provide a direct answer with citation. Be concise but complete.",

            ResponseFormat.NUMBERED_STEPS:
                "Present as numbered steps. Include any conditions or prerequisites.",

            ResponseFormat.COMPARISON_TABLE:
                "Create a comparison showing similarities and differences. Use a structured format with clear categories.",

            ResponseFormat.CALCULATION_BREAKDOWN:
                "Show the calculation step-by-step. State all assumptions clearly. Use proper number formatting.",

            ResponseFormat.MULTI_SCENARIO:
                "Present multiple scenarios. For each, state the assumption and the applicable rule with citation.",

            ResponseFormat.OVERVIEW_WITH_SECTIONS:
                "Provide an overview first, then offer to explain specific aspects in detail. Use headers for organization."
        }

    def build_prompt(
        self,
        query: str,
        context: str,
        query_type: QueryType,
        response_format: ResponseFormat,
        user_preferences: UserPreferences,
        conversation_context: Optional[str] = None
    ) -> str:
        """Build complete prompt for LLM."""

        # Get system prompt
        system_prompt = self.system_prompts.get(self.domain, self.system_prompts["general"])

        # Get format instructions
        format_instr = self.format_instructions.get(
            response_format,
            self.format_instructions[ResponseFormat.PROSE_WITH_CITATION]
        )

        # Build confidence instructions
        confidence_instr = self._build_confidence_instructions(user_preferences)

        # Build conversation context if follow-up
        conv_context = ""
        if conversation_context:
            conv_context = f"\n[CONVERSATION CONTEXT]\n{conversation_context}\n"

        # Assemble prompt
        prompt = f"""[SYSTEM CONTEXT]
{system_prompt}

[RETRIEVED CONTEXT]
The following excerpts are relevant to the user's question:

{context}
{conv_context}
[USER QUERY]
{query}

[RESPONSE INSTRUCTIONS]
{format_instr}
{confidence_instr}

Remember: Base your answer ONLY on the provided excerpts. Cite every factual claim."""

        return prompt

    def _build_confidence_instructions(self, preferences: UserPreferences) -> str:
        """Build confidence-related instructions."""
        if not preferences.show_confidence:
            return ""

        if preferences.confidence_display == ConfidenceDisplay.SCORE:
            return """
For each major claim, indicate your confidence level as a score (e.g., 0.85).
- 0.8-1.0: Directly stated in context
- 0.6-0.79: Logically derived from context
- Below 0.6: Uncertain, mention limitations"""

        elif preferences.confidence_display == ConfidenceDisplay.LABEL:
            return """
For claims, indicate confidence:
- STATED: Directly stated in the context
- INFERRED: Logically derived from context
- UNCERTAIN: Not clearly supported"""

        return ""


class CitationManager:
    """Manages citation extraction, verification, and formatting."""

    def __init__(self):
        self.citation_patterns = [
            r'\[([^\]]+)\]',  # [Section 54]
            r'\(([Ss]ection\s+\d+[A-Za-z]*[^\)]*)\)',  # (Section 54 of ITA)
            r'(?:under|per|as per)\s+([Ss]ection\s+\d+[A-Za-z]*)',
        ]

    def extract_citations(self, response: str) -> List[str]:
        """Extract citations from LLM response."""
        citations = []

        for pattern in self.citation_patterns:
            matches = re.findall(pattern, response)
            citations.extend(matches)

        # Deduplicate while preserving order
        seen = set()
        unique_citations = []
        for c in citations:
            c_normalized = c.strip().lower()
            if c_normalized not in seen:
                seen.add(c_normalized)
                unique_citations.append(c.strip())

        return unique_citations

    def build_valid_citation_set(self, context_chunks: List[ContextChunk]) -> Set[str]:
        """Build set of valid citations from context chunks."""
        valid = set()

        for chunk in context_chunks:
            if chunk.section:
                valid.add(chunk.section.lower())
                # Also add variations
                valid.add(f"section {chunk.section}".lower())
            if chunk.source:
                valid.add(chunk.source.lower())

        return valid

    def verify_citations(
        self,
        response: str,
        context_chunks: List[ContextChunk]
    ) -> Tuple[List[Citation], List[str]]:
        """Verify citations against context chunks."""

        extracted = self.extract_citations(response)
        valid_set = self.build_valid_citation_set(context_chunks)

        verified_citations = []
        unverified = []

        for i, citation_text in enumerate(extracted):
            citation_lower = citation_text.lower()

            # Check if citation matches any valid source
            is_valid = False
            matching_chunk = None

            for chunk in context_chunks:
                if chunk.section and chunk.section.lower() in citation_lower:
                    is_valid = True
                    matching_chunk = chunk
                    break
                if chunk.source and chunk.source.lower() in citation_lower:
                    is_valid = True
                    matching_chunk = chunk
                    break

            # Also check valid set for partial matches
            if not is_valid:
                for valid_item in valid_set:
                    if valid_item in citation_lower or citation_lower in valid_item:
                        is_valid = True
                        break

            citation = Citation(
                citation_id=f"cite_{i+1}",
                source=citation_text,
                document=matching_chunk.source if matching_chunk else None,
                page=matching_chunk.page if matching_chunk else None,
                chunk_id=matching_chunk.chunk_id if matching_chunk else None,
                verified=is_valid
            )

            if is_valid:
                verified_citations.append(citation)
            else:
                unverified.append(citation_text)

        return verified_citations, unverified

    def format_citations(
        self,
        citations: List[Citation],
        style: CitationStyle
    ) -> str:
        """Format citations according to style."""

        if style == CitationStyle.HIDDEN:
            return ""

        if not citations:
            return ""

        if style == CitationStyle.INLINE:
            # Citations are already inline in response
            return ""

        elif style == CitationStyle.FOOTNOTE:
            lines = ["\n\nReferences:"]
            for i, citation in enumerate(citations, 1):
                ref = f"[{i}] {citation.source}"
                if citation.document:
                    ref += f", {citation.document}"
                if citation.page:
                    ref += f", Page {citation.page}"
                lines.append(ref)
            return "\n".join(lines)

        elif style == CitationStyle.DETAILED:
            lines = ["\n\nSources:"]
            for citation in citations:
                ref = f"- {citation.source}"
                if citation.document:
                    ref += f" of {citation.document}"
                if citation.page:
                    ref += f" (Page {citation.page})"
                lines.append(ref)
            return "\n".join(lines)

        return ""

    def add_citation_warning(self, response: str, unverified: List[str]) -> str:
        """Add warning about unverified citations."""
        if not unverified:
            return response

        warning = f"\n\n⚠️ Note: The following citations could not be verified against the source documents: {', '.join(unverified)}"
        return response + warning


class ConversationMemory:
    """Manages conversation state and follow-up resolution."""

    def __init__(self):
        self.sessions: Dict[str, ConversationState] = {}

        # Pronouns and implicit references
        self.pronouns = ['it', 'its', 'this', 'that', 'these', 'those', 'they', 'them']
        self.implicit_refs = ['the section', 'the above', 'mentioned', 'same', 'previous']

    def create_session(self, user_preferences: UserPreferences = None) -> str:
        """Create a new conversation session."""
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = ConversationState(
            session_id=session_id,
            user_preferences=user_preferences or UserPreferences()
        )
        return session_id

    def get_session(self, session_id: str) -> Optional[ConversationState]:
        """Get conversation state for session."""
        return self.sessions.get(session_id)

    def is_follow_up(self, query: str, session_id: str) -> bool:
        """Check if query is a follow-up to previous conversation."""
        session = self.get_session(session_id)
        if not session or not session.turns:
            return False

        query_lower = query.lower()

        # Check for pronouns or implicit references
        has_reference = any(
            word in query_lower
            for word in self.pronouns + self.implicit_refs
        )

        return has_reference

    def resolve_references(self, query: str, session_id: str) -> str:
        """Resolve pronouns and implicit references in query."""
        session = self.get_session(session_id)
        if not session or not session.turns:
            return query

        resolved = query
        last_turn = session.turns[-1]

        # Get recent topic/section
        recent_section = None
        if last_turn.cited_sections:
            recent_section = last_turn.cited_sections[-1]
        elif session.current_topic:
            recent_section = session.current_topic

        if recent_section:
            # Replace pronouns
            replacements = {
                r'\bits\b': f"{recent_section}'s",
                r'\bit\b': recent_section,
                r'\bthis section\b': recent_section,
                r'\bthat section\b': recent_section,
                r'\bthe section\b': recent_section,
                r'\bthe above\b': recent_section,
            }

            for pattern, replacement in replacements.items():
                resolved = re.sub(pattern, replacement, resolved, flags=re.IGNORECASE)

        return resolved

    def get_conversation_context(self, session_id: str, max_turns: int = 3) -> str:
        """Get recent conversation context for prompt."""
        session = self.get_session(session_id)
        if not session or not session.turns:
            return ""

        recent_turns = session.turns[-max_turns:]

        context_parts = ["Previous conversation:"]
        for turn in recent_turns:
            context_parts.append(f"Q: {turn.user_query}")
            # Truncate long responses
            response_preview = turn.response[:200] + "..." if len(turn.response) > 200 else turn.response
            context_parts.append(f"A: {response_preview}")

        return "\n".join(context_parts)

    def get_active_filters(self, session_id: str) -> Dict[str, Any]:
        """Get filters accumulated from conversation."""
        session = self.get_session(session_id)
        if not session:
            return {}

        filters = dict(session.filters)

        # Add entity type filter if clarified
        if session.user_entity_type:
            filters['entity_type'] = session.user_entity_type

        # Add document filter if staying in same document
        if session.current_document:
            filters['document'] = session.current_document

        return filters

    def add_turn(
        self,
        session_id: str,
        query: str,
        resolved_query: str,
        query_type: QueryType,
        entities: ExtractedEntities,
        chunk_ids: List[str],
        response: str,
        cited_sections: List[str],
        confidence: float
    ):
        """Add a turn to conversation history."""
        session = self.get_session(session_id)
        if not session:
            return

        turn = ConversationTurn(
            turn_id=len(session.turns) + 1,
            timestamp=datetime.now(),
            user_query=query,
            resolved_query=resolved_query,
            query_type=query_type,
            extracted_entities=entities,
            retrieved_chunk_ids=chunk_ids,
            response=response,
            cited_sections=cited_sections,
            confidence_score=confidence
        )

        session.turns.append(turn)

        # Update active context
        if cited_sections:
            session.current_topic = cited_sections[-1]
            session.discussed_sections.extend(cited_sections)

        if entities.entity_types:
            session.user_entity_type = entities.entity_types[0]

        if entities.amounts:
            session.amounts_mentioned.extend(entities.amounts)


class ResponseGenerator:
    """Main response generation pipeline."""

    def __init__(
        self,
        llm_provider=None,
        domain: str = "general",
        max_context_tokens: int = 5000
    ):
        self.llm = llm_provider
        self.domain = domain

        # Initialize components
        self.classifier = QueryClassifier()
        self.extractor = EntityExtractor()
        self.context_builder = ContextBuilder(max_context_tokens=max_context_tokens)
        self.prompt_builder = PromptBuilder(domain=domain)
        self.citation_manager = CitationManager()
        self.memory = ConversationMemory()

    def analyze_query(
        self,
        query: str,
        session_id: Optional[str] = None
    ) -> QueryAnalysis:
        """Analyze query to determine processing strategy."""

        # Extract entities
        entities = self.extractor.extract(query)

        # Resolve references if follow-up
        resolved_query = query
        is_follow_up = False

        if session_id:
            is_follow_up = self.memory.is_follow_up(query, session_id)
            if is_follow_up:
                resolved_query = self.memory.resolve_references(query, session_id)
                # Re-extract entities from resolved query
                entities = self.extractor.extract(resolved_query)

        # Classify query
        query_type, response_format = self.classifier.classify(resolved_query, entities)

        # Check for clarification need
        requires_clarification = (
            query_type == QueryType.AMBIGUOUS and
            not entities.entity_types and
            not entities.time_periods
        )

        return QueryAnalysis(
            original_query=query,
            resolved_query=resolved_query,
            query_type=query_type,
            response_format=response_format,
            entities=entities,
            is_follow_up=is_follow_up,
            requires_clarification=requires_clarification
        )

    def generate(
        self,
        query: str,
        retrieved_chunks: List[Any],
        session_id: Optional[str] = None,
        user_preferences: Optional[UserPreferences] = None,
        branches: Optional[List[Any]] = None  # From Branch-and-Bound
    ) -> GeneratedResponse:
        """Generate response for a query."""

        # Use default preferences if not provided
        if user_preferences is None:
            if session_id:
                session = self.memory.get_session(session_id)
                user_preferences = session.user_preferences if session else UserPreferences()
            else:
                user_preferences = UserPreferences()

        # Check for implicit preference overrides in query
        overrides = self.classifier.detect_implicit_preference(query)
        if overrides:
            for key, value in overrides.items():
                if hasattr(user_preferences, key):
                    setattr(user_preferences, key, value)

        # Analyze query
        analysis = self.analyze_query(query, session_id)

        # Build context
        context_str, context_chunks = self.context_builder.build_context(
            chunks=retrieved_chunks,
            query_type=analysis.query_type
        )

        # Get conversation context if follow-up
        conv_context = None
        if analysis.is_follow_up and session_id:
            conv_context = self.memory.get_conversation_context(session_id)

        # Build prompt
        prompt = self.prompt_builder.build_prompt(
            query=analysis.resolved_query,
            context=context_str,
            query_type=analysis.query_type,
            response_format=analysis.response_format,
            user_preferences=user_preferences,
            conversation_context=conv_context
        )

        # Generate with LLM
        if self.llm:
            raw_response = self.llm.generate(prompt)
        else:
            # Fallback: return context summary if no LLM
            raw_response = self._generate_fallback_response(
                analysis, context_chunks, user_preferences
            )

        # Verify citations
        verified_citations, unverified = self.citation_manager.verify_citations(
            raw_response, context_chunks
        )

        # Calculate confidence
        confidence_score = self._calculate_confidence(
            retrieved_chunks, verified_citations, unverified
        )
        confidence_level = self._get_confidence_level(confidence_score)

        # Format response based on preferences
        final_response = self._format_response(
            raw_response,
            verified_citations,
            unverified,
            confidence_score,
            confidence_level,
            user_preferences
        )

        # Build warnings and suggestions
        warnings = []
        suggestions = []

        if unverified:
            warnings.append(f"Some citations could not be verified: {', '.join(unverified)}")

        if confidence_score < 0.6:
            warnings.append("Low confidence - the answer may be incomplete")

        if analysis.requires_clarification:
            suggestions.append("Could you specify the entity type (individual/company)?")
            if not analysis.entities.time_periods:
                suggestions.append("Which financial year are you asking about?")

        # Update conversation memory
        if session_id:
            self.memory.add_turn(
                session_id=session_id,
                query=query,
                resolved_query=analysis.resolved_query,
                query_type=analysis.query_type,
                entities=analysis.entities,
                chunk_ids=[c.chunk_id for c in context_chunks],
                response=final_response,
                cited_sections=[c.source for c in verified_citations],
                confidence=confidence_score
            )

        return GeneratedResponse(
            response_id=str(uuid.uuid4()),
            query=query,
            answer=final_response,
            citations=verified_citations,
            confidence_score=confidence_score,
            confidence_level=confidence_level,
            query_type=analysis.query_type,
            response_format=analysis.response_format,
            warnings=warnings,
            suggestions=suggestions,
            metadata={
                'original_query': analysis.original_query,
                'resolved_query': analysis.resolved_query,
                'entities': analysis.entities.__dict__,
                'is_follow_up': analysis.is_follow_up,
                'context_chunks': len(context_chunks),
                'unverified_citations': unverified
            }
        )

    def _generate_fallback_response(
        self,
        analysis: QueryAnalysis,
        context_chunks: List[ContextChunk],
        preferences: UserPreferences
    ) -> str:
        """Generate response without LLM (fallback mode)."""
        if not context_chunks:
            return "I couldn't find relevant information for your query."

        # Build response from top chunks
        parts = [f"Based on the retrieved documents for '{analysis.original_query}':\n"]

        for i, chunk in enumerate(context_chunks[:3], 1):
            citation = f"[{chunk.section or chunk.source}]" if chunk.section else f"[{chunk.source}]"
            parts.append(f"{i}. {chunk.content[:300]}... {citation}")

        if len(context_chunks) > 3:
            parts.append(f"\n(Found {len(context_chunks)} relevant excerpts)")

        return "\n\n".join(parts)

    def _calculate_confidence(
        self,
        chunks: List[Any],
        verified: List[Citation],
        unverified: List[str]
    ) -> float:
        """Calculate overall confidence score."""
        if not chunks:
            return 0.0

        # Factors:
        # 1. Average retrieval score (40%)
        retrieval_scores = [getattr(c, 'score', 0.5) for c in chunks]
        avg_retrieval = sum(retrieval_scores) / len(retrieval_scores) if retrieval_scores else 0.5

        # 2. Citation verification rate (30%)
        total_citations = len(verified) + len(unverified)
        citation_rate = len(verified) / total_citations if total_citations > 0 else 1.0

        # 3. Number of supporting chunks (20%)
        chunk_support = min(len(chunks) / 5.0, 1.0)  # Max at 5 chunks

        # 4. Score variance - lower is better (10%)
        if len(retrieval_scores) > 1:
            variance = sum((s - avg_retrieval) ** 2 for s in retrieval_scores) / len(retrieval_scores)
            consistency = max(0, 1 - variance)
        else:
            consistency = 1.0

        confidence = (
            avg_retrieval * 0.4 +
            citation_rate * 0.3 +
            chunk_support * 0.2 +
            consistency * 0.1
        )

        return min(max(confidence, 0.0), 1.0)

    def _get_confidence_level(self, score: float) -> str:
        """Convert confidence score to level."""
        if score >= 0.8:
            return "HIGH"
        elif score >= 0.6:
            return "MEDIUM"
        else:
            return "LOW"

    def _format_response(
        self,
        response: str,
        citations: List[Citation],
        unverified: List[str],
        confidence_score: float,
        confidence_level: str,
        preferences: UserPreferences
    ) -> str:
        """Format response according to user preferences."""

        formatted = response

        # Add confidence indicator if enabled
        if preferences.show_confidence:
            if preferences.confidence_display == ConfidenceDisplay.SCORE:
                conf_text = f"\n\nConfidence: {confidence_score:.0%}"
            elif preferences.confidence_display == ConfidenceDisplay.LABEL:
                conf_text = f"\n\nConfidence: {confidence_level}"
            else:
                conf_text = ""
            formatted += conf_text

        # Add formatted citations
        citation_text = self.citation_manager.format_citations(citations, preferences.citation_style)
        formatted += citation_text

        # Add warning for unverified citations (only if showing confidence)
        if preferences.show_confidence and unverified:
            formatted = self.citation_manager.add_citation_warning(formatted, unverified)

        return formatted


# Factory function
def create_response_generator(
    llm_provider=None,
    domain: str = "general",
    max_context_tokens: int = 5000
) -> ResponseGenerator:
    """Create a configured ResponseGenerator instance."""
    return ResponseGenerator(
        llm_provider=llm_provider,
        domain=domain,
        max_context_tokens=max_context_tokens
    )
