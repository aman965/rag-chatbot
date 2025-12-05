"""
Embeddings and Vector Database Operations Module

This module provides embedding generation and vector storage capabilities.
Uses sentence-transformers for local embeddings and Qdrant for vector storage.

Reference: PDF2 - Embeddings & Vector Database Operations
"""

import os
import hashlib
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.models import Distance, VectorParams, PointStruct

from .chunking import Chunk, ChunkMetadata

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Configuration for embedding model."""
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
    dimension: int = 768
    batch_size: int = 32
    normalize: bool = True
    cache_enabled: bool = True
    cache_dir: Optional[str] = None
    device: str = "cpu"  # or "cuda" for GPU


@dataclass
class SearchResult:
    """Result from vector similarity search."""
    chunk_id: str
    content: str
    score: float
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata
        }


class EmbeddingModel:
    """
    Local embedding model using sentence-transformers.

    Recommended model: all-mpnet-base-v2 (768 dimensions)
    - Best balance of quality, speed, and resource usage
    - Works offline, no API costs
    """

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        """
        Initialize the embedding model.

        Args:
            config: Embedding configuration. Uses defaults if not provided.
        """
        self.config = config or EmbeddingConfig()
        self._model = None
        self._cache: Dict[str, List[float]] = {}

        # Setup cache directory
        if self.config.cache_enabled and self.config.cache_dir:
            self._cache_path = Path(self.config.cache_dir) / "embedding_cache.json"
            self._load_cache()
        else:
            self._cache_path = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.config.model_name}")
            self._model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device
            )
            logger.info(f"Model loaded. Dimension: {self._model.get_sentence_embedding_dimension()}")
        return self._model

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding
        """
        # Check cache
        if self.config.cache_enabled:
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                return self._cache[cache_key]

        # Generate embedding
        embedding = self.model.encode(
            text,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True
        )

        result = embedding.tolist()

        # Cache result
        if self.config.cache_enabled:
            self._cache[cache_key] = result

        return result

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently.

        Batching provides ~50x speed improvement over individual calls.

        Args:
            texts: List of texts to embed

        Returns:
            List of embeddings
        """
        if not texts:
            return []

        # Separate cached and uncached texts
        results = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []

        if self.config.cache_enabled:
            for i, text in enumerate(texts):
                cache_key = self._get_cache_key(text)
                if cache_key in self._cache:
                    results[i] = self._cache[cache_key]
                else:
                    uncached_indices.append(i)
                    uncached_texts.append(text)
        else:
            uncached_indices = list(range(len(texts)))
            uncached_texts = texts

        # Embed uncached texts in batches
        if uncached_texts:
            logger.info(f"Embedding {len(uncached_texts)} texts in batches of {self.config.batch_size}")

            all_embeddings = []
            for i in range(0, len(uncached_texts), self.config.batch_size):
                batch = uncached_texts[i:i + self.config.batch_size]
                batch_embeddings = self.model.encode(
                    batch,
                    normalize_embeddings=self.config.normalize,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                all_embeddings.extend(batch_embeddings.tolist())

            # Store results and cache
            for idx, embedding in zip(uncached_indices, all_embeddings):
                results[idx] = embedding
                if self.config.cache_enabled:
                    cache_key = self._get_cache_key(texts[idx])
                    self._cache[cache_key] = embedding

        return results

    def embed_chunks(self, chunks: List[Chunk]) -> List[List[float]]:
        """
        Generate embeddings for a list of chunks.

        Args:
            chunks: List of Chunk objects

        Returns:
            List of embeddings in same order as chunks
        """
        texts = [chunk.content for chunk in chunks]
        return self.embed_batch(texts)

    def similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Similarity score between -1 and 1
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        # For normalized vectors, dot product = cosine similarity
        if self.config.normalize:
            return float(np.dot(vec1, vec2))

        # Otherwise compute full cosine similarity
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key from text hash."""
        return hashlib.md5(text.encode()).hexdigest()

    def _load_cache(self):
        """Load cache from disk."""
        if self._cache_path and self._cache_path.exists():
            try:
                with open(self._cache_path, 'r') as f:
                    self._cache = json.load(f)
                logger.info(f"Loaded {len(self._cache)} cached embeddings")
            except Exception as e:
                logger.warning(f"Failed to load embedding cache: {e}")
                self._cache = {}

    def save_cache(self):
        """Save cache to disk."""
        if self._cache_path:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_path, 'w') as f:
                json.dump(self._cache, f)
            logger.info(f"Saved {len(self._cache)} embeddings to cache")


class QdrantVectorStore:
    """
    Vector store using Qdrant database.

    Domain-agnostic: Works with any document type (legal, technical, research, etc.)

    Supports:
    - HNSW indexing for fast search
    - Metadata filtering
    - Cosine similarity search
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "documents",  # Generic default
        embedding_dimension: int = 768,
        distance: str = "cosine"
    ):
        """
        Initialize Qdrant vector store.

        Args:
            host: Qdrant server host
            port: Qdrant server port
            collection_name: Name of the collection
            embedding_dimension: Dimension of embeddings
            distance: Distance metric ("cosine", "dot", "euclidean")
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension

        # Map distance string to Qdrant Distance enum
        distance_map = {
            "cosine": Distance.COSINE,
            "dot": Distance.DOT,
            "euclidean": Distance.EUCLID
        }
        self.distance = distance_map.get(distance.lower(), Distance.COSINE)

        self._client = None

    @property
    def client(self) -> QdrantClient:
        """Lazy initialize Qdrant client."""
        if self._client is None:
            self._client = QdrantClient(host=self.host, port=self.port)
            logger.info(f"Connected to Qdrant at {self.host}:{self.port}")
        return self._client

    def create_collection(self, recreate: bool = False):
        """
        Create the vector collection.

        Args:
            recreate: If True, delete existing collection first
        """
        collections = [c.name for c in self.client.get_collections().collections]

        if self.collection_name in collections:
            if recreate:
                logger.info(f"Deleting existing collection: {self.collection_name}")
                self.client.delete_collection(self.collection_name)
            else:
                logger.info(f"Collection {self.collection_name} already exists")
                return

        logger.info(f"Creating collection: {self.collection_name}")

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.embedding_dimension,
                distance=self.distance
            ),
            # HNSW index configuration for fast search
            hnsw_config=qdrant_models.HnswConfigDiff(
                m=16,  # Number of connections per node
                ef_construct=100,  # Build-time search depth
            )
        )

        # Create payload indexes for filtering
        self._create_payload_indexes()

        logger.info(f"Collection {self.collection_name} created successfully")

    def _create_payload_indexes(self):
        """Create indexes on payload fields for fast filtering."""
        # Index common filter fields
        indexed_fields = [
            ("document_id", "keyword"),
            ("document_name", "keyword"),
            ("chunk_type", "keyword"),
            ("section", "keyword"),
            ("chapter", "keyword"),
        ]

        for field_name, field_type in indexed_fields:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_type
                )
            except Exception as e:
                # Index might already exist
                logger.debug(f"Index creation for {field_name}: {e}")

    def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
        batch_size: int = 100
    ):
        """
        Add chunks with their embeddings to the vector store.

        Args:
            chunks: List of Chunk objects
            embeddings: List of embeddings (same order as chunks)
            batch_size: Number of points to upsert at once
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        logger.info(f"Adding {len(chunks)} chunks to vector store")

        points = []
        for chunk, embedding in zip(chunks, embeddings):
            # Prepare payload (metadata + content)
            payload = {
                "content": chunk.content,
                "document_id": chunk.metadata.document_id,
                "document_name": chunk.metadata.document_name,
                "chunk_index": chunk.metadata.chunk_index,
                "page_numbers": chunk.metadata.page_numbers,
                "chunk_type": chunk.metadata.chunk_type,
                "section": chunk.metadata.section,
                "chapter": chunk.metadata.chapter,
                "subsection": chunk.metadata.subsection,
                "has_table": chunk.metadata.has_table,
            }

            # Add any extra metadata
            if chunk.metadata.extra:
                payload["extra"] = chunk.metadata.extra

            points.append(PointStruct(
                id=chunk.chunk_id,
                vector=embedding,
                payload=payload
            ))

        # Upsert in batches
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            logger.debug(f"Upserted batch {i//batch_size + 1}")

        logger.info(f"Successfully added {len(chunks)} chunks")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for similar chunks.

        Args:
            query_embedding: Embedding of the query
            top_k: Number of results to return
            score_threshold: Minimum similarity score (0-1 for cosine)
            filter_conditions: Metadata filters

        Returns:
            List of SearchResult objects
        """
        # Build filter if conditions provided
        query_filter = None
        if filter_conditions:
            query_filter = self._build_filter(filter_conditions)

        # Perform search using query_points (new Qdrant API)
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True
        ).points

        # Convert to SearchResult objects
        search_results = []
        for result in results:
            search_results.append(SearchResult(
                chunk_id=str(result.id),
                content=result.payload.get("content", ""),
                score=result.score,
                metadata={
                    k: v for k, v in result.payload.items()
                    if k != "content"
                }
            ))

        return search_results

    def _build_filter(self, conditions: Dict[str, Any]) -> qdrant_models.Filter:
        """Build Qdrant filter from conditions dict."""
        must_conditions = []

        for field, value in conditions.items():
            if isinstance(value, list):
                # Multiple values = OR condition
                must_conditions.append(
                    qdrant_models.FieldCondition(
                        key=field,
                        match=qdrant_models.MatchAny(any=value)
                    )
                )
            else:
                # Single value = exact match
                must_conditions.append(
                    qdrant_models.FieldCondition(
                        key=field,
                        match=qdrant_models.MatchValue(value=value)
                    )
                )

        return qdrant_models.Filter(must=must_conditions)

    def delete_by_document(self, document_id: str):
        """Delete all chunks from a specific document."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qdrant_models.FilterSelector(
                filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="document_id",
                            match=qdrant_models.MatchValue(value=document_id)
                        )
                    ]
                )
            )
        )
        logger.info(f"Deleted chunks for document: {document_id}")

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status.value,
            "dimension": info.config.params.vectors.size,
            "distance": info.config.params.vectors.distance.value
        }

    def health_check(self) -> bool:
        """Check if Qdrant is accessible."""
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False


class EmbeddingPipeline:
    """
    Complete pipeline for embedding and storing document chunks.

    Combines EmbeddingModel and VectorStore for end-to-end processing.
    """

    def __init__(
        self,
        embedding_config: Optional[EmbeddingConfig] = None,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "tax_documents"
    ):
        """
        Initialize the embedding pipeline.

        Args:
            embedding_config: Configuration for embedding model
            qdrant_host: Qdrant server host
            qdrant_port: Qdrant server port
            collection_name: Name of vector collection
        """
        self.embedding_model = EmbeddingModel(embedding_config)
        self.vector_store = QdrantVectorStore(
            host=qdrant_host,
            port=qdrant_port,
            collection_name=collection_name,
            embedding_dimension=self.embedding_model.dimension
        )

    def initialize(self, recreate_collection: bool = False):
        """
        Initialize the pipeline (create collection if needed).

        Args:
            recreate_collection: If True, recreate the collection
        """
        self.vector_store.create_collection(recreate=recreate_collection)

    def process_chunks(self, chunks: List[Chunk]) -> int:
        """
        Process chunks: generate embeddings and store in vector database.

        Args:
            chunks: List of Chunk objects to process

        Returns:
            Number of chunks processed
        """
        if not chunks:
            return 0

        logger.info(f"Processing {len(chunks)} chunks")

        # Generate embeddings
        embeddings = self.embedding_model.embed_chunks(chunks)

        # Store in vector database
        self.vector_store.add_chunks(chunks, embeddings)

        # Save embedding cache
        self.embedding_model.save_cache()

        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.7,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Search for chunks relevant to a query.

        Args:
            query: Search query text
            top_k: Number of results
            score_threshold: Minimum similarity score
            filter_conditions: Metadata filters

        Returns:
            List of SearchResult objects
        """
        # Embed query
        query_embedding = self.embedding_model.embed(query)

        # Search vector store
        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            score_threshold=score_threshold,
            filter_conditions=filter_conditions
        )


def get_embedding_pipeline(collection_name: Optional[str] = None) -> EmbeddingPipeline:
    """
    Factory function to create embedding pipeline from environment variables.

    Domain-agnostic: Works with any document collection (legal, research, technical, etc.)

    Args:
        collection_name: Override collection name (useful for multi-domain setups)

    Environment variables:
        EMBEDDING_MODEL: Model name (default: sentence-transformers/all-mpnet-base-v2)
        EMBEDDING_DIMENSION: Embedding dimension (default: 768)
        QDRANT_HOST: Qdrant host (default: localhost)
        QDRANT_PORT: Qdrant port (default: 6333)
        QDRANT_COLLECTION_NAME: Collection name (default: documents)
    """
    config = EmbeddingConfig(
        model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2"),
        dimension=int(os.getenv("EMBEDDING_DIMENSION", "768")),
        cache_enabled=True,
        cache_dir=os.getenv("EMBEDDING_CACHE_DIR", "data/indices")
    )

    return EmbeddingPipeline(
        embedding_config=config,
        qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
        qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
        collection_name=collection_name or os.getenv("QDRANT_COLLECTION_NAME", "documents")
    )


# CLI interface for testing
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    # Test embedding model
    print("Testing EmbeddingModel...")
    model = EmbeddingModel()

    texts = [
        "Capital gains tax on property sale",
        "Tax exemption under Section 54",
        "Best restaurants in Mumbai"
    ]

    embeddings = model.embed_batch(texts)

    print(f"Generated {len(embeddings)} embeddings")
    print(f"Embedding dimension: {len(embeddings[0])}")

    # Calculate similarities
    print("\nSimilarities:")
    print(f"  '{texts[0]}' vs '{texts[1]}': {model.similarity(embeddings[0], embeddings[1]):.3f}")
    print(f"  '{texts[0]}' vs '{texts[2]}': {model.similarity(embeddings[0], embeddings[2]):.3f}")
    print(f"  '{texts[1]}' vs '{texts[2]}': {model.similarity(embeddings[1], embeddings[2]):.3f}")
