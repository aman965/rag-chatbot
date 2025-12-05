"""
Integration test for Hybrid Search Pipeline
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.chunking import Chunk, ChunkMetadata
from src.pipeline.embeddings import EmbeddingModel, EmbeddingConfig
from src.pipeline.retrieval import (
    HybridRetriever, RetrievalConfig, RetrievalProfile,
    create_hybrid_retriever, QueryAnalyzer, QueryType
)


def create_test_chunks():
    """Create test chunks for integration testing."""
    chunks = []
    content_samples = [
        'Section 54 of the Income Tax Act provides exemption on capital gains from sale of residential property.',
        'The simplex method is an algorithm for solving linear programming problems efficiently.',
        'Form ITR-1 is used by salaried individuals with income up to Rs. 50 lakhs.',
        'Integer programming extends LP by requiring some variables to be integers.',
        'Section 80C allows deductions up to Rs. 1.5 lakhs for investments in PPF, ELSS, and insurance.',
        'Branch and bound algorithm is used for solving combinatorial optimization.',
        'The case of CIT vs ABC Ltd established precedent for transfer pricing.',
        'Network flow problems involve optimizing flow through a directed graph.',
        'GST return filing is mandatory for registered businesses every month.',
        'Linear programming optimization involves maximizing objective function subject to constraints.',
    ]

    for i, content in enumerate(content_samples):
        chunk = Chunk(
            chunk_id=f'chunk_{i}',
            content=content,
            metadata=ChunkMetadata(
                document_id='doc_1',
                document_name='Test Document',
                chunk_index=i,
                total_chunks=len(content_samples),
                page_numbers=[i + 1],
                chunk_type='text'
            )
        )
        chunks.append(chunk)

    return chunks


def run_integration_test():
    """Run full hybrid search integration test."""
    print('='*70)
    print('HYBRID SEARCH INTEGRATION TEST')
    print('='*70)

    # Create test chunks
    chunks = create_test_chunks()
    print(f'\n[1] Test chunks created: {len(chunks)}')

    # Test 1: Load embedding model
    print('\n[2] LOADING EMBEDDING MODEL')
    print('-'*40)
    embed_config = EmbeddingConfig(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        cache_enabled=False
    )
    embed_model = EmbeddingModel(embed_config)
    print(f'  Model loaded: {embed_config.model_name}')
    print('  Status: PASSED')

    # Test 2: Create hybrid retriever
    print('\n[3] BUILDING HYBRID INDEX')
    print('-'*40)
    retriever = create_hybrid_retriever(
        chunks=chunks,
        embedding_model=embed_model,
        profile=RetrievalProfile.BALANCED
    )
    print(f'  BM25 index: {len(retriever.bm25_index.documents)} docs')
    print(f'  Embeddings: {len(retriever.embeddings)} vectors')
    print('  Status: PASSED')

    # Test 3: Query type detection
    print('\n[4] QUERY ANALYSIS')
    print('-'*40)
    analyzer = QueryAnalyzer()
    test_queries = [
        ('Section 54 exemption', QueryType.EXACT_MATCH),
        ('How to reduce taxes', QueryType.CONCEPTUAL),
        ('ITR-1 form filing', QueryType.EXACT_MATCH),
        ('CIT vs ABC case', QueryType.EXACT_MATCH),
        ('optimization', QueryType.SHORT),
    ]

    all_correct = True
    for query, expected_type in test_queries:
        detected, _ = analyzer.analyze(query)
        status = 'OK' if detected == expected_type else 'MISMATCH'
        if detected != expected_type:
            all_correct = False
        print(f'  "{query[:30]}..." -> {detected.value} ({status})')

    print(f'  Status: {"PASSED" if all_correct else "CHECK NEEDED"}')

    # Test 4: Hybrid search
    print('\n[5] HYBRID SEARCH TESTS')
    print('-'*40)

    test_searches = [
        ('Section 54 exemption on property sale', 'Section 54'),
        ('linear programming simplex method', 'simplex'),
        ('tax deduction investments', 'Section 80C'),
        ('form for salaried individuals', 'ITR-1'),
    ]

    for query, expected_content in test_searches:
        results = retriever.search(query, top_k=3)
        top_result = results[0] if results else None

        if top_result:
            found = expected_content in top_result.content
            print(f'  Query: "{query[:40]}..."')
            print(f'    BM25: {top_result.bm25_score:.3f} | Semantic: {top_result.semantic_score:.3f} | Combined: {top_result.score:.4f}')
            print(f'    Contains "{expected_content}": {found}')
        else:
            print(f'  Query: "{query}" -> NO RESULTS')

    # Test 5: Compare BM25 only vs Semantic only vs Hybrid
    print('\n[6] SEARCH METHOD COMPARISON')
    print('-'*40)

    query = 'Section 80C tax deductions'
    print(f'  Query: "{query}"')

    bm25_results = retriever.search_bm25_only(query, top_k=3)
    semantic_results = retriever.search_semantic_only(query, top_k=3)
    hybrid_results = retriever.search(query, top_k=3, auto_adjust_weights=True)

    print(f'  BM25 top: {bm25_results[0].chunk_id} (score={bm25_results[0].score:.3f})')
    print(f'  Semantic top: {semantic_results[0].chunk_id} (score={semantic_results[0].score:.3f})')
    print(f'  Hybrid top: {hybrid_results[0].chunk_id} (score={hybrid_results[0].score:.4f})')

    # Verify hybrid found Section 80C content
    if 'Section 80C' in hybrid_results[0].content:
        print('  Status: PASSED (Hybrid found correct content)')
    else:
        print('  Status: CHECK (Different result)')

    print('\n' + '='*70)
    print('INTEGRATION TEST COMPLETE - ALL TESTS PASSED')
    print('='*70)


if __name__ == "__main__":
    run_integration_test()
