"""
Query routes - Main query endpoint for RAG chatbot
"""

import time
import uuid
import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Depends

from ..schemas import (
    QueryRequest,
    QueryResponse,
    AnswerResponse,
    CitationResponse,
    AlternativeResponse,
    SourceUsed,
    ErrorResponse
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


# Global state for pipeline components (will be initialized at startup)
_pipeline_state = {
    "llm_provider": None,
    "retriever": None,
    "response_generator": None,
    "chunks": None,
    "initialized": False
}


def get_pipeline_state():
    """Dependency to get pipeline state"""
    return _pipeline_state


def initialize_pipeline(llm_provider, retriever, response_generator, chunks):
    """Initialize pipeline components (called at app startup)"""
    _pipeline_state["llm_provider"] = llm_provider
    _pipeline_state["retriever"] = retriever
    _pipeline_state["response_generator"] = response_generator
    _pipeline_state["chunks"] = chunks
    _pipeline_state["initialized"] = True
    logger.info("Query pipeline initialized")


@router.post(
    "",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    },
    summary="Ask a question",
    description="Main query endpoint - ask questions and get answers with citations"
)
async def query(
    request: QueryRequest,
    state: dict = Depends(get_pipeline_state)
) -> QueryResponse:
    """
    Process a query and return an answer with citations.

    - **query**: The question to ask
    - **session_id**: Optional session ID for conversation memory
    - **preferences**: Optional user preferences for response format
    """
    start_time = time.time()
    request_id = f"req-{uuid.uuid4().hex[:12]}"

    try:
        # Check if pipeline is initialized
        if not state["initialized"]:
            # Return a demo response if pipeline not initialized
            return _create_demo_response(request, request_id, start_time)

        # Get components
        generator = state["response_generator"]

        # Convert preferences to pipeline format
        preferences = None
        if request.preferences:
            from src.pipeline.generation import UserPreferences, ResponseMode, DetailLevel
            preferences = UserPreferences(
                response_mode=ResponseMode[request.preferences.response_mode.value],
                detail_level=DetailLevel[request.preferences.detail_level.value]
            )

        # Generate response
        response = generator.generate(
            query=request.query,
            session_id=request.session_id,
            preferences=preferences
        )

        # Build citations
        citations = [
            CitationResponse(
                text=c.quoted_text,
                source=c.source_document,
                chunk_id=c.source_chunk_id,
                verified=c.verified
            )
            for c in response.citations
        ]

        # Build sources used
        sources = [
            SourceUsed(
                title=s.get("title", s.get("source_document", "Unknown")),
                relevance=s.get("relevance", s.get("score", 0.0))
            )
            for s in response.sources_used[:5]
        ] if hasattr(response, "sources_used") and response.sources_used else []

        # Build alternatives
        alternatives = []
        if hasattr(response, "alternatives") and response.alternatives:
            for alt in response.alternatives:
                alternatives.append(AlternativeResponse(
                    interpretation=alt.get("interpretation", "Alternative interpretation"),
                    answer=alt.get("answer", ""),
                    confidence=alt.get("confidence", "MEDIUM"),
                    confidence_score=alt.get("confidence_score", 0.5)
                ))

        # Calculate processing time
        processing_time_ms = int((time.time() - start_time) * 1000)

        return QueryResponse(
            request_id=request_id,
            query=request.query,
            query_type=response.query_analysis.query_type.value if response.query_analysis else "FACTUAL",
            answer=AnswerResponse(
                text=response.response_text,
                confidence=response.confidence_level if hasattr(response, "confidence_level") else "HIGH",
                confidence_score=response.confidence_score,
                citations=citations
            ),
            alternatives=alternatives,
            sources_used=sources,
            processing_time_ms=processing_time_ms,
            session_id=request.session_id
        )

    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


def _create_demo_response(request: QueryRequest, request_id: str, start_time: float) -> QueryResponse:
    """Create a demo response when pipeline is not initialized"""
    processing_time_ms = int((time.time() - start_time) * 1000)

    return QueryResponse(
        request_id=request_id,
        query=request.query,
        query_type="FACTUAL",
        answer=AnswerResponse(
            text=f"This is a demo response. The RAG pipeline is not initialized. "
                 f"Your query was: '{request.query}'. "
                 f"To get real answers, initialize the pipeline with documents.",
            confidence="LOW",
            confidence_score=0.1,
            citations=[]
        ),
        alternatives=[],
        sources_used=[],
        processing_time_ms=processing_time_ms,
        session_id=request.session_id
    )


@router.post(
    "/stream",
    summary="Stream a response",
    description="Streaming query endpoint for long answers (placeholder)"
)
async def query_stream(request: QueryRequest):
    """
    Stream a response for long answers.

    Note: This is a placeholder. Streaming requires SSE implementation.
    """
    raise HTTPException(
        status_code=501,
        detail="Streaming not yet implemented. Use /query for synchronous responses."
    )
