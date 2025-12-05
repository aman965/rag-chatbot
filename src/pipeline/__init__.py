# Pipeline module - Core RAG components

from .chunking import (
    PDFExtractor,
    DocumentChunker,
    Chunk,
    ChunkMetadata,
    ChunkingStrategy,
    ExtractedDocument,
    ExtractedPage,
    process_document,
    save_chunks_to_json,
    load_chunks_from_json
)

from .embeddings import (
    EmbeddingModel,
    EmbeddingConfig,
    QdrantVectorStore,
    EmbeddingPipeline,
    SearchResult as VectorSearchResult,  # Alias to avoid conflict with retrieval
    get_embedding_pipeline
)

from .hierarchy import (
    DocumentType,
    HierarchyNode,
    HierarchyConfig,
    HierarchyBuilder,
    RAPTORSummarizer,
    HierarchicalIndex,
    build_document_hierarchy
)

from .retrieval import (
    QueryType,
    RetrievalProfile,
    RetrievalConfig,
    SearchResult,  # Main search result class for hybrid search
    BM25Index,
    QueryAnalyzer,
    ResultFusion,
    CrossEncoderReranker,
    HybridRetriever,
    create_hybrid_retriever
)

from .branch_bound import (
    ConfidenceLevel,
    AmbiguityType,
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
    create_multi_solution_retriever
)

from .generation import (
    QueryType as GenerationQueryType,  # Alias to avoid conflict with retrieval
    ResponseFormat,
    ResponseMode,
    DetailLevel,
    CitationStyle,
    ConfidenceDisplay,
    UserPreferences,
    ExtractedEntities,
    QueryAnalysis,
    Citation,
    ConversationTurn,
    ConversationState,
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
