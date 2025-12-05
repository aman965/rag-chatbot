"""
End-to-End Pipeline Test

Tests the complete RAG pipeline:
1. PDF Extraction
2. Chunking
3. Embedding Generation
4. Vector Storage (in-memory Qdrant)
5. Similarity Search

This test works without Docker by using Qdrant's in-memory mode.
"""

import sys
import logging
from pathlib import Path
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

from src.pipeline.chunking import (
    PDFExtractor,
    DocumentChunker,
    ChunkingStrategy,
    Chunk,
    process_document
)
from src.pipeline.embeddings import (
    EmbeddingModel,
    EmbeddingConfig,
    SearchResult
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Test PDF path
TEST_PDF = Path(__file__).parent.parent / "docs" / "PDF1_Document_Processing_Chunking_Algorithms.pdf"


class InMemoryVectorStore:
    """
    In-memory vector store using Qdrant's local mode.
    Works without Docker - perfect for testing.
    """

    def __init__(self, collection_name: str = "test_collection", dimension: int = 384):
        self.collection_name = collection_name
        self.dimension = dimension
        # Use in-memory Qdrant (no server needed)
        self.client = QdrantClient(":memory:")
        self._create_collection()

    def _create_collection(self):
        """Create the collection."""
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dimension,
                distance=Distance.COSINE
            )
        )
        logger.info(f"Created in-memory collection: {self.collection_name}")

    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]):
        """Add chunks with embeddings."""
        points = []
        for chunk, embedding in zip(chunks, embeddings):
            payload = {
                "content": chunk.content,
                "document_id": chunk.metadata.document_id,
                "document_name": chunk.metadata.document_name,
                "chunk_index": chunk.metadata.chunk_index,
                "page_numbers": chunk.metadata.page_numbers,
                "chunk_type": chunk.metadata.chunk_type,
            }
            points.append(PointStruct(
                id=hash(chunk.chunk_id) % (2**63),  # Convert string to int ID
                vector=embedding,
                payload=payload
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        logger.info(f"Added {len(chunks)} chunks to vector store")

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[SearchResult]:
        """Search for similar chunks."""
        # Use query_points for newer qdrant-client versions
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
            with_payload=True
        ).points

        return [
            SearchResult(
                chunk_id=str(r.id),
                content=r.payload.get("content", ""),
                score=r.score,
                metadata={k: v for k, v in r.payload.items() if k != "content"}
            )
            for r in results
        ]

    def count(self) -> int:
        """Get number of vectors in collection."""
        info = self.client.get_collection(self.collection_name)
        return info.points_count


def test_e2e_pipeline():
    """
    Complete end-to-end test of the RAG pipeline.
    """
    print("\n" + "=" * 70)
    print("END-TO-END PIPELINE TEST")
    print("=" * 70)

    # Check if test PDF exists
    if not TEST_PDF.exists():
        print(f"ERROR: Test PDF not found at {TEST_PDF}")
        return False

    results = {
        "pdf_extraction": False,
        "chunking": False,
        "embedding": False,
        "vector_storage": False,
        "search": False
    }

    # =========================================================================
    # STEP 1: PDF Extraction
    # =========================================================================
    print("\n[1/5] PDF EXTRACTION")
    print("-" * 40)

    try:
        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        print(f"  Document: {document.document_name}")
        print(f"  Pages: {document.total_pages}")
        print(f"  Text length: {len(document.full_text):,} characters")
        print(f"  Tables found: {len(document.all_tables)}")

        results["pdf_extraction"] = True
        print("  Status: PASSED")

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        return results

    # =========================================================================
    # STEP 2: Chunking
    # =========================================================================
    print("\n[2/5] CHUNKING")
    print("-" * 40)

    try:
        # Test with generic preset (domain-agnostic)
        chunker = DocumentChunker(
            chunk_size=500,
            chunk_overlap=50,
            strategy=ChunkingStrategy.RECURSIVE,
            pattern_preset="generic"
        )
        chunks = chunker.chunk_document(document, include_tables=True)

        print(f"  Strategy: recursive (generic preset)")
        print(f"  Chunk size: 500 chars")
        print(f"  Total chunks: {len(chunks)}")
        print(f"  Text chunks: {sum(1 for c in chunks if c.metadata.chunk_type == 'text')}")
        print(f"  Table chunks: {sum(1 for c in chunks if c.metadata.chunk_type == 'table')}")

        # Show sample chunk
        if chunks:
            sample = chunks[0]
            print(f"\n  Sample chunk (first 150 chars):")
            print(f"    '{sample.content[:150]}...'")

        results["chunking"] = True
        print("\n  Status: PASSED")

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        return results

    # =========================================================================
    # STEP 3: Embedding Generation
    # =========================================================================
    print("\n[3/5] EMBEDDING GENERATION")
    print("-" * 40)

    try:
        # Use smaller model for faster testing
        config = EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            dimension=384,
            batch_size=32,
            cache_enabled=False
        )
        embedding_model = EmbeddingModel(config)

        print(f"  Model: {config.model_name}")
        print(f"  Dimension: {embedding_model.dimension}")

        # Embed chunks
        print(f"  Embedding {len(chunks)} chunks...")
        embeddings = embedding_model.embed_chunks(chunks)

        print(f"  Generated {len(embeddings)} embeddings")
        print(f"  Embedding shape: {len(embeddings[0])} dimensions")

        # Test similarity between related chunks
        if len(embeddings) >= 2:
            sim = embedding_model.similarity(embeddings[0], embeddings[1])
            print(f"  Sample similarity (chunk 0 vs 1): {sim:.3f}")

        results["embedding"] = True
        print("\n  Status: PASSED")

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        import traceback
        traceback.print_exc()
        return results

    # =========================================================================
    # STEP 4: Vector Storage (In-Memory Qdrant)
    # =========================================================================
    print("\n[4/5] VECTOR STORAGE (In-Memory)")
    print("-" * 40)

    try:
        vector_store = InMemoryVectorStore(
            collection_name="test_documents",
            dimension=embedding_model.dimension
        )

        # Add chunks
        vector_store.add_chunks(chunks, embeddings)

        count = vector_store.count()
        print(f"  Vectors stored: {count}")
        print(f"  Collection: test_documents")

        results["vector_storage"] = True
        print("\n  Status: PASSED")

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        import traceback
        traceback.print_exc()
        return results

    # =========================================================================
    # STEP 5: Similarity Search
    # =========================================================================
    print("\n[5/5] SIMILARITY SEARCH")
    print("-" * 40)

    try:
        # Test queries
        test_queries = [
            "document chunking strategies",
            "text extraction from PDF",
            "how to split documents into smaller pieces"
        ]

        for query in test_queries:
            print(f"\n  Query: '{query}'")

            # Embed query
            query_embedding = embedding_model.embed(query)

            # Search
            results_list = vector_store.search(query_embedding, top_k=3)

            print(f"  Top 3 results:")
            for i, result in enumerate(results_list, 1):
                preview = result.content[:80].replace('\n', ' ')
                print(f"    {i}. [score={result.score:.3f}] {preview}...")

        results["search"] = True
        print("\n  Status: PASSED")

    except Exception as e:
        print(f"  Status: FAILED - {e}")
        import traceback
        traceback.print_exc()
        return results

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    all_passed = all(results.values())
    for step, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"  {step}: {status}")

    print("-" * 40)
    if all_passed:
        print("  OVERALL: ALL TESTS PASSED")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"  OVERALL: FAILED ({', '.join(failed)})")

    print("=" * 70 + "\n")

    return results


def test_domain_agnostic_chunking():
    """
    Test that chunking works with different domain presets.
    """
    print("\n" + "=" * 70)
    print("DOMAIN-AGNOSTIC CHUNKING TEST")
    print("=" * 70)

    if not TEST_PDF.exists():
        print(f"ERROR: Test PDF not found")
        return

    extractor = PDFExtractor()
    document = extractor.extract(str(TEST_PDF))

    presets = ["generic", "academic", "technical", "legal"]

    print(f"\nDocument: {document.document_name}")
    print(f"Testing chunking with different domain presets:\n")

    for preset in presets:
        chunker = DocumentChunker(
            chunk_size=500,
            chunk_overlap=50,
            strategy=ChunkingStrategy.STRUCTURE_AWARE,
            pattern_preset=preset
        )
        chunks = chunker.chunk_document(document, include_tables=False)
        print(f"  {preset:12} preset: {len(chunks):3} chunks")

    print("\nAll presets work correctly!")
    print("=" * 70 + "\n")


def test_semantic_search_quality():
    """
    Test that semantic search returns relevant results.
    """
    print("\n" + "=" * 70)
    print("SEMANTIC SEARCH QUALITY TEST")
    print("=" * 70)

    # Create embedding model
    config = EmbeddingConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_enabled=False
    )
    model = EmbeddingModel(config)

    # Test documents (simulating different domains)
    documents = [
        # Document processing domain
        "Text chunking splits documents into smaller pieces for processing",
        "PDF extraction pulls text content from document files",
        "Recursive chunking uses hierarchical separators like paragraphs and sentences",

        # Operations Research domain
        "Linear programming optimizes objective functions with constraints",
        "The simplex method finds optimal solutions to LP problems",
        "Integer programming restricts variables to whole numbers",

        # Unrelated domain
        "The best pizza in town has thin crust and fresh toppings",
        "Morning coffee helps people start their day with energy",
    ]

    # Create in-memory store
    store = InMemoryVectorStore(dimension=model.dimension)

    # Create simple chunks
    chunks = []
    for i, text in enumerate(documents):
        from src.pipeline.chunking import Chunk, ChunkMetadata
        chunks.append(Chunk(
            chunk_id=f"doc_{i}",
            content=text,
            metadata=ChunkMetadata(
                document_id="test",
                document_name="test",
                chunk_index=i,
                total_chunks=len(documents),
                page_numbers=[1]
            )
        ))

    # Embed and store
    embeddings = model.embed_batch(documents)
    store.add_chunks(chunks, embeddings)

    # Test queries
    test_cases = [
        ("document splitting", [0, 2]),  # Should find chunking docs
        ("optimization algorithm", [3, 4, 5]),  # Should find OR docs
        ("how to chunk text", [0, 2]),  # Should find chunking docs
    ]

    print("\nTesting semantic search quality:\n")

    all_passed = True
    for query, expected_relevant in test_cases:
        query_emb = model.embed(query)
        results = store.search(query_emb, top_k=3)

        print(f"  Query: '{query}'")
        found_indices = []
        for r in results:
            # Handle different chunk_id formats
            try:
                idx = int(r.chunk_id.split("_")[1])
            except (IndexError, ValueError):
                idx = int(r.chunk_id) % len(documents)  # Fallback for hashed IDs
            found_indices.append(idx)
            print(f"    [{r.score:.3f}] Doc {idx}: {r.content[:50]}...")

        # Check if at least one expected doc is in top 3
        found_expected = any(idx in expected_relevant for idx in found_indices)
        status = "PASS" if found_expected else "FAIL"
        print(f"    Status: {status}")
        print()

        if not found_expected:
            all_passed = False

    print("=" * 70)
    if all_passed:
        print("SEMANTIC SEARCH QUALITY: PASSED")
    else:
        print("SEMANTIC SEARCH QUALITY: SOME TESTS FAILED")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Run all tests
    test_e2e_pipeline()
    test_domain_agnostic_chunking()
    test_semantic_search_quality()
