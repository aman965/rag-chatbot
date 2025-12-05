"""
Query schemas - Pydantic models for query request/response
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum


class ResponseMode(str, Enum):
    """Response mode for query"""
    SINGLE = "SINGLE"
    MULTI = "MULTI"
    AUTO = "AUTO"


class DetailLevel(str, Enum):
    """Detail level for responses"""
    BRIEF = "BRIEF"
    STANDARD = "STANDARD"
    DETAILED = "DETAILED"


class QueryPreferences(BaseModel):
    """User preferences for query response"""
    response_mode: ResponseMode = Field(
        default=ResponseMode.AUTO,
        description="Response mode: SINGLE, MULTI, or AUTO"
    )
    show_confidence: bool = Field(
        default=True,
        description="Whether to show confidence scores"
    )
    detail_level: DetailLevel = Field(
        default=DetailLevel.STANDARD,
        description="Detail level: BRIEF, STANDARD, or DETAILED"
    )


class ClientContext(BaseModel):
    """Optional client data context"""
    excel_upload_id: Optional[str] = Field(
        default=None,
        description="UUID of uploaded Excel file"
    )
    document_upload_ids: Optional[List[str]] = Field(
        default=None,
        description="UUIDs of uploaded documents"
    )


class QueryRequest(BaseModel):
    """Request body for /query endpoint"""
    query: str = Field(
        ...,
        description="The query to ask",
        min_length=1,
        max_length=2000
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for conversation memory"
    )
    preferences: Optional[QueryPreferences] = Field(
        default=None,
        description="User preferences for response"
    )
    client_context: Optional[ClientContext] = Field(
        default=None,
        description="Client data context (uploaded files)"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "query": "What is Section 54 exemption for residential property?",
                    "session_id": "user-session-123",
                    "preferences": {
                        "response_mode": "AUTO",
                        "show_confidence": True,
                        "detail_level": "STANDARD"
                    }
                }
            ]
        }
    }


class CitationResponse(BaseModel):
    """Citation in response"""
    text: str = Field(..., description="Cited text")
    source: str = Field(..., description="Source document")
    chunk_id: str = Field(..., description="Chunk ID")
    verified: bool = Field(default=True, description="Whether citation was verified")


class AnswerResponse(BaseModel):
    """Main answer in response"""
    text: str = Field(..., description="Answer text")
    confidence: str = Field(..., description="Confidence level: HIGH, MEDIUM, LOW")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score 0-1")
    citations: List[CitationResponse] = Field(default_factory=list, description="Citations")


class AlternativeResponse(BaseModel):
    """Alternative interpretation/answer"""
    interpretation: str = Field(..., description="What this alternative assumes")
    answer: str = Field(..., description="Answer text for this interpretation")
    confidence: str = Field(..., description="Confidence level")
    confidence_score: float = Field(..., ge=0.0, le=1.0)


class SourceUsed(BaseModel):
    """Source document used in response"""
    title: str = Field(..., description="Source title")
    relevance: float = Field(..., ge=0.0, le=1.0, description="Relevance score")


class QueryResponse(BaseModel):
    """Response body for /query endpoint"""
    request_id: str = Field(..., description="Unique request ID")
    query: str = Field(..., description="Original query")
    query_type: str = Field(..., description="Classified query type")
    answer: AnswerResponse = Field(..., description="Main answer")
    alternatives: List[AlternativeResponse] = Field(
        default_factory=list,
        description="Alternative answers (for ambiguous queries)"
    )
    sources_used: List[SourceUsed] = Field(
        default_factory=list,
        description="Sources used in generating answer"
    )
    processing_time_ms: int = Field(..., description="Processing time in milliseconds")
    session_id: Optional[str] = Field(default=None, description="Session ID")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "request_id": "req-uuid-12345",
                    "query": "What is Section 54 exemption?",
                    "query_type": "FACTUAL",
                    "answer": {
                        "text": "Section 54 provides exemption from capital gains tax...",
                        "confidence": "HIGH",
                        "confidence_score": 0.87,
                        "citations": [
                            {
                                "text": "Section 54(1) of Income Tax Act",
                                "source": "Income Tax Act, 1961",
                                "chunk_id": "ita-sec54-chunk-1",
                                "verified": True
                            }
                        ]
                    },
                    "alternatives": [],
                    "sources_used": [
                        {"title": "Income Tax Act, Section 54", "relevance": 0.92}
                    ],
                    "processing_time_ms": 1847,
                    "session_id": "user-session-123"
                }
            ]
        }
    }
