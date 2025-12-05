"""
RAG Chatbot API - Main FastAPI Application

This is the main entry point for the RAG chatbot API.
Run with: uvicorn src.api.main:app --reload
"""

import os
import sys
import time
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Import routes
from .routes import (
    query_router,
    health_router,
    upload_router,
    feedback_router,
    initialize_pipeline
)

# API Configuration
API_TITLE = "RAG Chatbot API"
API_DESCRIPTION = """
## RAG Chatbot API

A professional-grade Retrieval-Augmented Generation (RAG) chatbot API.

### Features:
- **Query Processing**: Ask questions and get answers with citations
- **Document Upload**: Upload PDFs and Excel files for analysis
- **Conversation Memory**: Session-based conversation tracking
- **Multi-Solution**: Handle ambiguous queries with multiple interpretations
- **Feedback Collection**: Submit feedback for continuous improvement

### Endpoints:
- `/query` - Main query endpoint
- `/upload/excel` - Upload Excel files
- `/upload/document` - Upload PDF/DOCX files
- `/feedback` - Submit feedback
- `/health` - Health check
"""
API_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - startup and shutdown events"""
    # Startup
    logger.info(f"Starting {API_TITLE} v{API_VERSION}")

    # Try to initialize pipeline components (optional, fails gracefully)
    try:
        await _initialize_components()
    except Exception as e:
        logger.warning(f"Pipeline initialization skipped: {e}")
        logger.info("API running in demo mode - pipeline not initialized")

    yield

    # Shutdown
    logger.info("Shutting down API")


async def _initialize_components():
    """Initialize RAG pipeline components"""
    # This is optional - API works in demo mode without pipeline
    try:
        from src.llm import get_llm_provider
        from src.pipeline import (
            EmbeddingModel,
            EmbeddingConfig,
            create_hybrid_retriever,
            create_response_generator
        )

        # Check if we should auto-initialize
        auto_init = os.getenv("AUTO_INIT_PIPELINE", "false").lower() == "true"
        if not auto_init:
            logger.info("Auto pipeline initialization disabled")
            return

        # Initialize LLM
        llm_provider = get_llm_provider()
        logger.info("LLM provider initialized")

        # For now, leave pipeline uninitialized
        # It will be initialized when documents are loaded
        logger.info("Pipeline ready for document loading")

    except ImportError as e:
        logger.warning(f"Pipeline modules not available: {e}")


# Create FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all requests with timing"""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    # Add request ID to state
    request.state.request_id = request_id

    # Log request
    logger.info(f"[{request_id}] {request.method} {request.url.path}")

    # Process request
    response = await call_next(request)

    # Calculate duration
    duration_ms = int((time.time() - start_time) * 1000)

    # Log response
    logger.info(
        f"[{request_id}] {response.status_code} - {duration_ms}ms"
    )

    # Add headers
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time"] = f"{duration_ms}ms"

    return response


# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions"""
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"[{request_id}] Unhandled exception: {exc}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "message": "An unexpected error occurred",
            "request_id": request_id
        }
    )


# Include routers
app.include_router(health_router)
app.include_router(query_router)
app.include_router(upload_router)
app.include_router(feedback_router)


# Health check at root
@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to docs"""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health"
    }


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False
):
    """Run the API server"""
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    # Get config from environment
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    debug = os.getenv("DEBUG", "false").lower() == "true"

    run_server(host=host, port=port, reload=debug)
