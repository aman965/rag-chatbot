"""
Common schemas - Shared Pydantic models
"""

from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
from datetime import datetime


class HealthResponse(BaseModel):
    """Response for /health endpoint"""
    status: str = Field(..., description="Health status: healthy, degraded, unhealthy")
    version: str = Field(..., description="API version")
    timestamp: datetime = Field(..., description="Current timestamp")
    components: Dict[str, str] = Field(
        default_factory=dict,
        description="Status of individual components"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "status": "healthy",
                    "version": "1.0.0",
                    "timestamp": "2024-11-28T10:30:00Z",
                    "components": {
                        "llm": "healthy",
                        "vector_db": "healthy",
                        "embeddings": "healthy"
                    }
                }
            ]
        }
    }


class ErrorResponse(BaseModel):
    """Standard error response"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Additional details")
    request_id: Optional[str] = Field(default=None, description="Request ID if available")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "error": "validation_error",
                    "message": "Query cannot be empty",
                    "detail": "Field 'query' is required",
                    "request_id": "req-uuid-12345"
                }
            ]
        }
    }


class MetricValue(BaseModel):
    """Single metric value"""
    value: float = Field(..., description="Metric value")
    unit: str = Field(default="", description="Unit of measurement")


class MetricsResponse(BaseModel):
    """Response for /admin/metrics endpoint"""
    timestamp: datetime = Field(..., description="Metrics timestamp")
    period_seconds: int = Field(..., description="Period these metrics cover")
    metrics: Dict[str, Any] = Field(..., description="Metric values")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "timestamp": "2024-11-28T10:30:00Z",
                    "period_seconds": 3600,
                    "metrics": {
                        "requests_total": 1500,
                        "requests_per_minute": 25,
                        "avg_latency_ms": 1847,
                        "p50_latency_ms": 1200,
                        "p99_latency_ms": 4500,
                        "error_rate": 0.02,
                        "avg_retrieval_score": 0.78,
                        "avg_confidence_score": 0.82,
                        "positive_feedback_rate": 0.85
                    }
                }
            ]
        }
    }
