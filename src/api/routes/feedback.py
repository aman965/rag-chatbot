"""
Feedback routes - User feedback endpoint
"""

import uuid
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import os

from fastapi import APIRouter, HTTPException

from ..schemas import FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/feedback", tags=["Feedback"])

# Feedback storage path
FEEDBACK_DIR = Path(os.getenv("FEEDBACK_DIR", "./logs/feedback"))
FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)


@router.post(
    "",
    response_model=FeedbackResponse,
    summary="Submit feedback",
    description="Submit thumbs up/down feedback on an answer"
)
async def submit_feedback(request: FeedbackRequest) -> FeedbackResponse:
    """
    Submit feedback on a query response.

    This feedback is used to:
    - Build training data for future improvements
    - Identify knowledge gaps
    - Improve retrieval ranking
    """
    feedback_id = f"fb-{uuid.uuid4().hex[:12]}"

    try:
        # Create feedback record
        feedback_record = {
            "feedback_id": feedback_id,
            "request_id": request.request_id,
            "rating": request.rating.value,
            "feedback_type": request.feedback_type.value,
            "comment": request.comment,
            "correction": request.correction.model_dump() if request.correction else None,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        # Save to file (in production, use database)
        feedback_file = FEEDBACK_DIR / f"{feedback_id}.json"
        with open(feedback_file, "w") as f:
            json.dump(feedback_record, f, indent=2)

        logger.info(f"Feedback recorded: {feedback_id} for request {request.request_id}")

        return FeedbackResponse(
            feedback_id=feedback_id,
            status="recorded",
            message="Thank you for your feedback"
        )

    except Exception as e:
        logger.error(f"Feedback submission failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to record feedback: {str(e)}"
        )


@router.get(
    "/stats",
    summary="Get feedback stats",
    description="Get aggregated feedback statistics"
)
async def get_feedback_stats():
    """Get aggregated feedback statistics"""
    try:
        positive = 0
        negative = 0

        for file_path in FEEDBACK_DIR.glob("*.json"):
            try:
                with open(file_path) as f:
                    record = json.load(f)
                    if record.get("rating") == "positive":
                        positive += 1
                    else:
                        negative += 1
            except:
                continue

        total = positive + negative
        positive_rate = positive / total if total > 0 else 0.0

        return {
            "total_feedback": total,
            "positive": positive,
            "negative": negative,
            "positive_rate": round(positive_rate, 3)
        }

    except Exception as e:
        logger.error(f"Failed to get feedback stats: {e}")
        return {
            "total_feedback": 0,
            "positive": 0,
            "negative": 0,
            "positive_rate": 0.0
        }
