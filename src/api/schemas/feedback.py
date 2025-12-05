"""
Feedback schemas - Pydantic models for feedback endpoint
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class FeedbackRating(str, Enum):
    """Feedback rating type"""
    POSITIVE = "positive"
    NEGATIVE = "negative"


class FeedbackType(str, Enum):
    """Type of feedback"""
    ACCURACY = "accuracy"
    COMPLETENESS = "completeness"
    CITATION = "citation"
    RELEVANCE = "relevance"
    OTHER = "other"


class CorrectionData(BaseModel):
    """Optional correction from user"""
    correct_answer: Optional[str] = Field(
        default=None,
        description="User's correction or expected answer"
    )


class FeedbackRequest(BaseModel):
    """Request body for /feedback endpoint"""
    request_id: str = Field(
        ...,
        description="ID of the request being rated"
    )
    rating: FeedbackRating = Field(
        ...,
        description="positive or negative"
    )
    feedback_type: FeedbackType = Field(
        default=FeedbackType.ACCURACY,
        description="Type of feedback"
    )
    comment: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional comment"
    )
    correction: Optional[CorrectionData] = Field(
        default=None,
        description="Optional correction from user"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "request_id": "req-uuid-12345",
                    "rating": "positive",
                    "feedback_type": "accuracy",
                    "comment": "Answer was correct but missed one exemption condition",
                    "correction": {
                        "correct_answer": "Should also mention 3-year holding requirement"
                    }
                }
            ]
        }
    }


class FeedbackResponse(BaseModel):
    """Response for feedback submission"""
    feedback_id: str = Field(..., description="Unique feedback ID")
    status: str = Field(..., description="Status of feedback")
    message: str = Field(..., description="Response message")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "feedback_id": "fb-uuid-789",
                    "status": "recorded",
                    "message": "Thank you for your feedback"
                }
            ]
        }
    }
