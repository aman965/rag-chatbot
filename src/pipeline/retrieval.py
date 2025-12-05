"""
Hybrid Search and Retrieval Pipeline

This module implements:
1. BM25 keyword search
2. Hybrid search (BM25 + semantic)
3. Result fusion (RRF and weighted)
4. Re-ranking (cross-encoder and LLM-based)
5. Query analysis and expansion

Reference: PDF4_Retrieval_Algorithms_Hybrid_Search.pdf
"""

import re
import math
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple, Callable
from enum import Enum
import numpy as np

from rank_bm25 import BM25Okapi

from .chunking import Chunk

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of queries for weight adjustment."""
    EXACT_MATCH = "exact_match"  # Section numbers, case names
    CONCEPTUAL = "conceptual"  # General questions
    MIXED = "mixed"  # Combination
    SHORT = "short"  # Very short queries


class RetrievalProfile(Enum):
    """Predefined retrieval configurations."""
    FAST = "fast"  # Simple queries, speed priority
    BALANCED = "balanced"  # Default configuration
    PRECISE = "precise"  # Complex queries, accuracy priority
    EXACT = "exact"  # Section/case lookups


@dataclass
class RetrievalConfig:
    """Configuration for retrieval pipeline."""
    # Weight configuration
    bm25_weight: float = 0.4
    semantic_weight: float = 0.6

    # Search parameters
    initial_top_k: int = 50  # Candidates from each search
    final_top_k: int = 7  # Final results to return
    rerank_top_k: int = 30  # Candidates for re-ranking

    # Fusion method
    use_rrf: bool = True  # Use RRF instead of weighted
    rrf_k: int = 60  # RRF constant

    # Feature flags
    enable_reranking: bool = False
    enable_query_expansion: bool = False

    # Score thresholds
    min_score_threshold: float = 0.1

    @classmethod
    def from_profile(cls, profile: RetrievalProfile) -> "RetrievalConfig":
        """Create config from predefined profile."""
        if profile == RetrievalProfile.FAST:
            return cls(
                bm25_weight=0.3,
                semantic_weight=0.7,
                initial_top_k=30,
                rerank_top_k=20,
                enable_reranking=False,
                enable_query_expansion=False,
            )
        elif profile == RetrievalProfile.BALANCED:
            return cls(
                bm25_weight=0.4,
                semantic_weight=0.6,
                initial_top_k=50,
                rerank_top_k=30,
                enable_reranking=True,
                enable_query_expansion=False,
            )
        elif profile == RetrievalProfile.PRECISE:
            return cls(
                bm25_weight=0.5,
                semantic_weight=0.5,
                initial_top_k=50,
                rerank_top_k=30,
                enable_reranking=True,
                enable_query_expansion=True,
            )
        elif profile == RetrievalProfile.EXACT:
            return cls(
                bm25_weight=0.7,
                semantic_weight=0.3,
                initial_top_k=30,
                rerank_top_k=20,
                enable_reranking=False,
                enable_query_expansion=False,
            )
        return cls()


@dataclass
class SearchResult:
    """A single search result."""
    chunk_id: str
    content: str
    score: float
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    rerank_score: float = 0.0
    rank: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "score": self.score,
            "bm25_score": self.bm25_score,
            "semantic_score": self.semantic_score,
            "rerank_score": self.rerank_score,
            "rank": self.rank,
            "metadata": self.metadata,
        }


class BM25Index:
    """
    BM25 keyword search index.

    Uses the Okapi BM25 algorithm for keyword-based retrieval.
    Excels at exact term matching (section numbers, case names, etc.)
    """

    def __init__(self):
        self.index: Optional[BM25Okapi] = None
        self.documents: List[str] = []
        self.chunk_ids: List[str] = []
        self.chunks: Dict[str, Chunk] = {}

    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25.

        Simple tokenization: lowercase, split on non-alphanumeric,
        preserve numbers and alphanumeric sequences.
        """
        # Convert to lowercase
        text = text.lower()
        # Split on non-alphanumeric, keep tokens with length > 1
        tokens = re.findall(r'\b[a-z0-9]+\b', text)
        # Filter very short tokens (except numbers)
        tokens = [t for t in tokens if len(t) > 1 or t.isdigit()]
        return tokens

    def build_index(self, chunks: List[Chunk]) -> None:
        """
        Build BM25 index from chunks.

        Args:
            chunks: List of document chunks to index
        """
        self.documents = []
        self.chunk_ids = []
        self.chunks = {}

        tokenized_docs = []
        for chunk in chunks:
            self.documents.append(chunk.content)
            self.chunk_ids.append(chunk.chunk_id)
            self.chunks[chunk.chunk_id] = chunk
            tokenized_docs.append(self._tokenize(chunk.content))

        self.index = BM25Okapi(tokenized_docs)
        logger.info(f"Built BM25 index with {len(chunks)} documents")

    def search(
        self,
        query: str,
        top_k: int = 50
    ) -> List[Tuple[str, float]]:
        """
        Search using BM25.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of (chunk_id, score) tuples
        """
        if not self.index:
            raise ValueError("Index not built. Call build_index first.")

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self.index.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.chunk_ids[idx], float(scores[idx])))

        return results

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """Get chunk by ID."""
        return self.chunks.get(chunk_id)


class QueryAnalyzer:
    """
    Analyzes queries to determine type and optimal search parameters.

    Detects:
    - Section/form numbers (exact match needed)
    - Conceptual questions
    - Short queries needing expansion
    """

    # Patterns for exact match queries
    SECTION_PATTERN = re.compile(
        r'\b(section|sec\.?|s\.?)\s*\d+[a-z]*\b',
        re.IGNORECASE
    )
    FORM_PATTERN = re.compile(
        r'\b(form|itr|gstr?)\s*[\d\-]+[a-z]*\b',
        re.IGNORECASE
    )
    CASE_PATTERN = re.compile(
        r'\b(vs?\.?|versus)\b',
        re.IGNORECASE
    )
    NUMBER_PATTERN = re.compile(r'\b\d{2,}\b')

    def analyze(self, query: str) -> Tuple[QueryType, Dict[str, Any]]:
        """
        Analyze query and return type with metadata.

        Args:
            query: User query

        Returns:
            Tuple of (QueryType, metadata dict)
        """
        metadata = {
            "has_section": False,
            "has_form": False,
            "has_case": False,
            "has_numbers": False,
            "word_count": len(query.split()),
        }

        # Check for patterns
        if self.SECTION_PATTERN.search(query):
            metadata["has_section"] = True
        if self.FORM_PATTERN.search(query):
            metadata["has_form"] = True
        if self.CASE_PATTERN.search(query):
            metadata["has_case"] = True
        if self.NUMBER_PATTERN.search(query):
            metadata["has_numbers"] = True

        # Determine query type
        if metadata["has_section"] or metadata["has_form"] or metadata["has_case"]:
            query_type = QueryType.EXACT_MATCH
        elif metadata["word_count"] < 4:
            query_type = QueryType.SHORT
        elif metadata["has_numbers"]:
            query_type = QueryType.MIXED
        else:
            query_type = QueryType.CONCEPTUAL

        return query_type, metadata

    def get_recommended_weights(
        self,
        query_type: QueryType
    ) -> Tuple[float, float]:
        """
        Get recommended BM25/semantic weights for query type.

        Returns:
            Tuple of (bm25_weight, semantic_weight)
        """
        if query_type == QueryType.EXACT_MATCH:
            return 0.7, 0.3
        elif query_type == QueryType.SHORT:
            return 0.3, 0.7
        elif query_type == QueryType.MIXED:
            return 0.5, 0.5
        else:  # CONCEPTUAL
            return 0.3, 0.7


class ResultFusion:
    """
    Fuses results from multiple search methods.

    Supports:
    - Reciprocal Rank Fusion (RRF)
    - Weighted score combination
    """

    @staticmethod
    def reciprocal_rank_fusion(
        result_lists: List[List[Tuple[str, float]]],
        k: int = 60
    ) -> List[Tuple[str, float]]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank_in_each_list))

        Args:
            result_lists: List of result lists, each containing (id, score) tuples
            k: RRF constant (typically 60)

        Returns:
            Fused results as (id, rrf_score) tuples
        """
        scores: Dict[str, float] = {}

        for results in result_lists:
            for rank, (doc_id, _) in enumerate(results):
                if doc_id not in scores:
                    scores[doc_id] = 0.0
                scores[doc_id] += 1.0 / (k + rank + 1)

        # Sort by score descending
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    @staticmethod
    def weighted_fusion(
        result_lists: List[List[Tuple[str, float]]],
        weights: List[float],
        normalize: bool = True
    ) -> List[Tuple[str, float]]:
        """
        Combine results using weighted score combination.

        Args:
            result_lists: List of result lists
            weights: Weight for each result list
            normalize: Whether to normalize scores to 0-1

        Returns:
            Fused results as (id, combined_score) tuples
        """
        if len(result_lists) != len(weights):
            raise ValueError("Number of result lists must match number of weights")

        # Normalize scores if requested
        normalized_lists = []
        for results in result_lists:
            if not results:
                normalized_lists.append({})
                continue

            scores = [s for _, s in results]
            min_score = min(scores)
            max_score = max(scores)
            score_range = max_score - min_score

            normalized = {}
            for doc_id, score in results:
                if normalize and score_range > 0:
                    normalized[doc_id] = (score - min_score) / score_range
                else:
                    normalized[doc_id] = score
            normalized_lists.append(normalized)

        # Combine scores
        combined: Dict[str, float] = {}
        all_ids = set()
        for norm_scores in normalized_lists:
            all_ids.update(norm_scores.keys())

        for doc_id in all_ids:
            combined[doc_id] = 0.0
            for i, norm_scores in enumerate(normalized_lists):
                if doc_id in norm_scores:
                    combined[doc_id] += weights[i] * norm_scores[doc_id]

        # Sort by score descending
        sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return sorted_results


class CrossEncoderReranker:
    """
    Re-ranks results using a cross-encoder model.

    Cross-encoders see query and document together,
    enabling more accurate relevance scoring.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize cross-encoder.

        Args:
            model_name: HuggingFace model name for cross-encoder
        """
        self.model_name = model_name
        self.model = None
        self._loaded = False

    def _load_model(self):
        """Lazy load the model."""
        if self._loaded:
            return

        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
            self._loaded = True
            logger.info(f"Loaded cross-encoder: {self.model_name}")
        except ImportError:
            logger.warning("sentence-transformers not available for cross-encoder")
            self._loaded = False

    def rerank(
        self,
        query: str,
        results: List[SearchResult],
        top_k: int = 10
    ) -> List[SearchResult]:
        """
        Re-rank results using cross-encoder.

        Args:
            query: Search query
            results: Initial search results
            top_k: Number of results to return after re-ranking

        Returns:
            Re-ranked results
        """
        self._load_model()

        if not self.model:
            logger.warning("Cross-encoder not available, returning original order")
            return results[:top_k]

        # Prepare query-document pairs
        pairs = [(query, r.content) for r in results]

        # Get cross-encoder scores
        scores = self.model.predict(pairs)

        # Update results with rerank scores
        for i, result in enumerate(results):
            result.rerank_score = float(scores[i])

        # Sort by rerank score
        reranked = sorted(results, key=lambda x: x.rerank_score, reverse=True)

        # Update ranks
        for i, result in enumerate(reranked):
            result.rank = i + 1

        return reranked[:top_k]


class HybridRetriever:
    """
    Main hybrid retrieval pipeline.

    Combines BM25 keyword search with semantic vector search,
    fuses results, and optionally re-ranks.
    """

    def __init__(
        self,
        embedding_model=None,
        config: Optional[RetrievalConfig] = None,
        llm_provider=None
    ):
        """
        Initialize hybrid retriever.

        Args:
            embedding_model: Model for generating query embeddings
            config: Retrieval configuration
            llm_provider: LLM for query expansion (optional)
        """
        self.embedding_model = embedding_model
        self.config = config or RetrievalConfig()
        self.llm = llm_provider

        self.bm25_index = BM25Index()
        self.query_analyzer = QueryAnalyzer()
        self.reranker: Optional[CrossEncoderReranker] = None

        # Storage for semantic search
        self.chunks: Dict[str, Chunk] = {}
        self.embeddings: Dict[str, List[float]] = {}

    def build_index(
        self,
        chunks: List[Chunk],
        embeddings: Optional[List[List[float]]] = None
    ) -> None:
        """
        Build search indices.

        Args:
            chunks: Document chunks to index
            embeddings: Pre-computed embeddings (optional)
        """
        # Build BM25 index
        self.bm25_index.build_index(chunks)

        # Store chunks and embeddings for semantic search
        self.chunks = {c.chunk_id: c for c in chunks}

        if embeddings:
            for chunk, emb in zip(chunks, embeddings):
                self.embeddings[chunk.chunk_id] = emb
        elif self.embedding_model:
            # Generate embeddings
            logger.info("Generating embeddings for semantic search...")
            texts = [c.content for c in chunks]
            emb_list = self.embedding_model.embed_batch(texts)
            for chunk, emb in zip(chunks, emb_list):
                self.embeddings[chunk.chunk_id] = emb

        logger.info(f"Built hybrid index with {len(chunks)} documents")

    def _semantic_search(
        self,
        query: str,
        top_k: int = 50
    ) -> List[Tuple[str, float]]:
        """Perform semantic (vector) search."""
        if not self.embedding_model or not self.embeddings:
            return []

        query_embedding = self.embedding_model.embed(query)

        # Calculate similarities
        results = []
        for chunk_id, doc_embedding in self.embeddings.items():
            similarity = self._cosine_similarity(query_embedding, doc_embedding)
            results.append((chunk_id, similarity))

        # Sort by similarity
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _cosine_similarity(
        self,
        vec1: List[float],
        vec2: List[float]
    ) -> float:
        """Calculate cosine similarity."""
        a = np.array(vec1)
        b = np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _expand_query(self, query: str) -> str:
        """Expand query using LLM."""
        if not self.llm:
            return query

        prompt = f"""Expand the following query with synonyms and related terms.
Return only the expanded query as a single line, no explanations.

Query: {query}

Expanded query:"""

        try:
            expanded = self.llm.generate(prompt).strip()
            logger.debug(f"Expanded query: '{query}' -> '{expanded}'")
            return expanded
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
            return query

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        auto_adjust_weights: bool = True,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform hybrid search.

        Args:
            query: Search query
            top_k: Number of results to return
            auto_adjust_weights: Adjust weights based on query type
            metadata_filter: Filter results by metadata

        Returns:
            List of search results
        """
        top_k = top_k or self.config.final_top_k

        # Analyze query
        query_type, query_meta = self.query_analyzer.analyze(query)
        logger.debug(f"Query type: {query_type}, metadata: {query_meta}")

        # Adjust weights if enabled
        bm25_weight = self.config.bm25_weight
        semantic_weight = self.config.semantic_weight

        if auto_adjust_weights:
            bm25_weight, semantic_weight = self.query_analyzer.get_recommended_weights(
                query_type
            )

        # Query expansion for short/conceptual queries
        search_query = query
        if self.config.enable_query_expansion and query_type in [QueryType.SHORT, QueryType.CONCEPTUAL]:
            search_query = self._expand_query(query)

        # Perform parallel searches
        bm25_results = self.bm25_index.search(search_query, self.config.initial_top_k)
        semantic_results = self._semantic_search(query, self.config.initial_top_k)

        # Fuse results
        if self.config.use_rrf:
            fused = ResultFusion.reciprocal_rank_fusion(
                [bm25_results, semantic_results],
                k=self.config.rrf_k
            )
        else:
            fused = ResultFusion.weighted_fusion(
                [bm25_results, semantic_results],
                weights=[bm25_weight, semantic_weight]
            )

        # Build SearchResult objects
        bm25_scores = dict(bm25_results)
        semantic_scores = dict(semantic_results)

        results = []
        for rank, (chunk_id, fused_score) in enumerate(fused):
            chunk = self.chunks.get(chunk_id)
            if not chunk:
                continue

            # Apply metadata filter if provided
            if metadata_filter:
                match = True
                for key, value in metadata_filter.items():
                    chunk_value = getattr(chunk.metadata, key, None)
                    if chunk_value != value:
                        match = False
                        break
                if not match:
                    continue

            result = SearchResult(
                chunk_id=chunk_id,
                content=chunk.content,
                score=fused_score,
                bm25_score=bm25_scores.get(chunk_id, 0.0),
                semantic_score=semantic_scores.get(chunk_id, 0.0),
                rank=rank + 1,
                metadata={
                    "document_name": chunk.metadata.document_name,
                    "page_numbers": chunk.metadata.page_numbers,
                    "chunk_index": chunk.metadata.chunk_index,
                }
            )
            results.append(result)

        # Re-ranking
        if self.config.enable_reranking and results:
            if not self.reranker:
                self.reranker = CrossEncoderReranker()
            results = self.reranker.rerank(
                query,
                results[:self.config.rerank_top_k],
                top_k
            )
        else:
            results = results[:top_k]

        return results

    def search_bm25_only(
        self,
        query: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """Search using only BM25 (keyword matching)."""
        bm25_results = self.bm25_index.search(query, top_k)

        results = []
        for rank, (chunk_id, score) in enumerate(bm25_results):
            chunk = self.chunks.get(chunk_id)
            if chunk:
                results.append(SearchResult(
                    chunk_id=chunk_id,
                    content=chunk.content,
                    score=score,
                    bm25_score=score,
                    rank=rank + 1,
                    metadata={
                        "document_name": chunk.metadata.document_name,
                        "page_numbers": chunk.metadata.page_numbers,
                    }
                ))

        return results

    def search_semantic_only(
        self,
        query: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """Search using only semantic (vector) similarity."""
        semantic_results = self._semantic_search(query, top_k)

        results = []
        for rank, (chunk_id, score) in enumerate(semantic_results):
            chunk = self.chunks.get(chunk_id)
            if chunk:
                results.append(SearchResult(
                    chunk_id=chunk_id,
                    content=chunk.content,
                    score=score,
                    semantic_score=score,
                    rank=rank + 1,
                    metadata={
                        "document_name": chunk.metadata.document_name,
                        "page_numbers": chunk.metadata.page_numbers,
                    }
                ))

        return results


def create_hybrid_retriever(
    chunks: List[Chunk],
    embedding_model=None,
    embeddings: Optional[List[List[float]]] = None,
    profile: RetrievalProfile = RetrievalProfile.BALANCED,
    llm_provider=None
) -> HybridRetriever:
    """
    Convenience function to create and initialize a hybrid retriever.

    Args:
        chunks: Document chunks to index
        embedding_model: Model for embeddings
        embeddings: Pre-computed embeddings
        profile: Retrieval profile
        llm_provider: LLM for query expansion

    Returns:
        Initialized HybridRetriever
    """
    config = RetrievalConfig.from_profile(profile)
    retriever = HybridRetriever(
        embedding_model=embedding_model,
        config=config,
        llm_provider=llm_provider
    )
    retriever.build_index(chunks, embeddings)
    return retriever


# Export public API
__all__ = [
    "QueryType",
    "RetrievalProfile",
    "RetrievalConfig",
    "SearchResult",
    "BM25Index",
    "QueryAnalyzer",
    "ResultFusion",
    "CrossEncoderReranker",
    "HybridRetriever",
    "create_hybrid_retriever",
]
