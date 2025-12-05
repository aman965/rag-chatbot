"""
Health routes - Health check and status endpoints
"""

import logging
from datetime import datetime, timezone
from fastapi import APIRouter

from ..schemas import HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])

# API version
API_VERSION = "1.0.0"


def _check_llm_health() -> str:
    """Check LLM provider health"""
    try:
        from src.llm import get_llm_provider
        provider = get_llm_provider()
        # Quick check - just verify provider loads
        return "healthy" if provider else "unhealthy"
    except Exception as e:
        logger.warning(f"LLM health check failed: {e}")
        return "unhealthy"


def _check_vector_db_health() -> str:
    """Check vector database health"""
    try:
        from qdrant_client import QdrantClient
        import os
        client = QdrantClient(
            host=os.getenv("QDRANT_HOST", "localhost"),
            port=int(os.getenv("QDRANT_PORT", 6333)),
            timeout=2.0
        )
        # Quick health check
        client.get_collections()
        return "healthy"
    except Exception as e:
        logger.warning(f"Vector DB health check failed: {e}")
        return "unavailable"


def _check_embeddings_health() -> str:
    """Check embeddings model health"""
    try:
        # Just check if the model can be imported
        from sentence_transformers import SentenceTransformer
        return "healthy"
    except Exception as e:
        logger.warning(f"Embeddings health check failed: {e}")
        return "unhealthy"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the health of the API and its components"
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint for load balancers and monitoring.

    Returns:
        Health status of API and components
    """
    # Check component health
    components = {
        "llm": _check_llm_health(),
        "vector_db": _check_vector_db_health(),
        "embeddings": _check_embeddings_health()
    }

    # Overall status
    unhealthy_count = sum(1 for v in components.values() if v == "unhealthy")
    unavailable_count = sum(1 for v in components.values() if v == "unavailable")

    if unhealthy_count > 0:
        status = "unhealthy"
    elif unavailable_count > 0:
        status = "degraded"
    else:
        status = "healthy"

    return HealthResponse(
        status=status,
        version=API_VERSION,
        timestamp=datetime.now(timezone.utc),
        components=components
    )


@router.get(
    "/",
    summary="API root",
    description="Basic API information"
)
async def root():
    """Root endpoint - basic API info"""
    return {
        "name": "RAG Chatbot API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health"
    }
