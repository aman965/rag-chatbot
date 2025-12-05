"""
API Tests - Test FastAPI endpoints
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient
from datetime import datetime


class TestSchemas:
    """Test Pydantic schema validation"""

    def test_query_request_valid(self):
        """Test valid query request"""
        from src.api.schemas import QueryRequest

        request = QueryRequest(
            query="What is Section 54?",
            session_id="session-123"
        )
        assert request.query == "What is Section 54?"
        assert request.session_id == "session-123"

    def test_query_request_with_preferences(self):
        """Test query request with preferences"""
        from src.api.schemas import QueryRequest, QueryPreferences, ResponseMode, DetailLevel

        prefs = QueryPreferences(
            response_mode=ResponseMode.AUTO,
            show_confidence=True,
            detail_level=DetailLevel.DETAILED
        )
        request = QueryRequest(
            query="How to file ITR?",
            preferences=prefs
        )
        assert request.preferences.response_mode == ResponseMode.AUTO
        assert request.preferences.detail_level == DetailLevel.DETAILED

    def test_query_request_empty_query_fails(self):
        """Test that empty query fails validation"""
        from src.api.schemas import QueryRequest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            QueryRequest(query="")

    def test_query_response_model(self):
        """Test query response model"""
        from src.api.schemas import (
            QueryResponse, AnswerResponse, CitationResponse, SourceUsed
        )

        response = QueryResponse(
            request_id="req-123",
            query="Test query",
            query_type="FACTUAL",
            answer=AnswerResponse(
                text="Test answer",
                confidence="HIGH",
                confidence_score=0.9,
                citations=[
                    CitationResponse(
                        text="Citation text",
                        source="Source doc",
                        chunk_id="chunk-1",
                        verified=True
                    )
                ]
            ),
            alternatives=[],
            sources_used=[
                SourceUsed(title="Source 1", relevance=0.95)
            ],
            processing_time_ms=500
        )

        assert response.request_id == "req-123"
        assert response.answer.confidence == "HIGH"
        assert len(response.answer.citations) == 1
        assert response.answer.citations[0].verified is True

    def test_feedback_request_valid(self):
        """Test valid feedback request"""
        from src.api.schemas import FeedbackRequest, FeedbackRating, FeedbackType

        request = FeedbackRequest(
            request_id="req-123",
            rating=FeedbackRating.POSITIVE,
            feedback_type=FeedbackType.ACCURACY,
            comment="Great answer!"
        )
        assert request.rating == FeedbackRating.POSITIVE
        assert request.feedback_type == FeedbackType.ACCURACY

    def test_health_response(self):
        """Test health response model"""
        from src.api.schemas import HealthResponse

        response = HealthResponse(
            status="healthy",
            version="1.0.0",
            timestamp=datetime.utcnow(),
            components={"llm": "healthy", "vector_db": "healthy"}
        )
        assert response.status == "healthy"
        assert "llm" in response.components

    def test_excel_upload_response(self):
        """Test Excel upload response"""
        from src.api.schemas import (
            ExcelUploadResponse, UploadSchema, ColumnSchema
        )

        response = ExcelUploadResponse(
            upload_id="excel-123",
            filename="test.xlsx",
            schema=UploadSchema(
                columns=[
                    ColumnSchema(name="Date", type="date"),
                    ColumnSchema(name="Amount", type="number")
                ],
                row_count=100
            ),
            expires_at=datetime.utcnow()
        )
        assert response.upload_id == "excel-123"
        assert len(response.schema.columns) == 2

    def test_document_upload_response(self):
        """Test document upload response"""
        from src.api.schemas import DocumentUploadResponse

        response = DocumentUploadResponse(
            upload_id="doc-123",
            filename="test.pdf",
            pages=10,
            chunks_created=25,
            indexed=True,
            expires_at=datetime.utcnow()
        )
        assert response.pages == 10
        assert response.indexed is True


class TestAPIEndpoints:
    """Test API endpoints using TestClient"""

    @pytest.fixture
    def client(self):
        """Create test client"""
        from src.api.main import app
        return TestClient(app)

    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data

    def test_health_endpoint(self, client):
        """Test health endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "components" in data

    def test_query_endpoint_demo_mode(self, client):
        """Test query endpoint returns demo response when pipeline not initialized"""
        response = client.post(
            "/query",
            json={
                "query": "What is Section 54?",
                "session_id": "test-session"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "request_id" in data
        assert "answer" in data
        assert "demo" in data["answer"]["text"].lower()

    def test_query_endpoint_with_preferences(self, client):
        """Test query endpoint with preferences"""
        response = client.post(
            "/query",
            json={
                "query": "How to file ITR?",
                "preferences": {
                    "response_mode": "AUTO",
                    "show_confidence": True,
                    "detail_level": "STANDARD"
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data

    def test_query_endpoint_empty_query(self, client):
        """Test query endpoint rejects empty query"""
        response = client.post(
            "/query",
            json={"query": ""}
        )
        assert response.status_code == 422  # Validation error

    def test_feedback_endpoint(self, client):
        """Test feedback submission"""
        response = client.post(
            "/feedback",
            json={
                "request_id": "req-test-123",
                "rating": "positive",
                "feedback_type": "accuracy",
                "comment": "Test feedback"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "recorded"
        assert "feedback_id" in data

    def test_feedback_stats(self, client):
        """Test feedback stats endpoint"""
        response = client.get("/feedback/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_feedback" in data

    def test_query_stream_not_implemented(self, client):
        """Test streaming endpoint returns not implemented"""
        response = client.post(
            "/query/stream",
            json={"query": "Test"}
        )
        assert response.status_code == 501


class TestResponseHeaders:
    """Test response headers"""

    @pytest.fixture
    def client(self):
        """Create test client"""
        from src.api.main import app
        return TestClient(app)

    def test_request_id_header(self, client):
        """Test X-Request-ID header is set"""
        response = client.get("/health")
        assert "x-request-id" in response.headers

    def test_response_time_header(self, client):
        """Test X-Response-Time header is set"""
        response = client.get("/health")
        assert "x-response-time" in response.headers


class TestErrorHandling:
    """Test error handling"""

    @pytest.fixture
    def client(self):
        """Create test client"""
        from src.api.main import app
        return TestClient(app)

    def test_invalid_endpoint_404(self, client):
        """Test 404 for invalid endpoint"""
        response = client.get("/invalid-endpoint")
        assert response.status_code == 404

    def test_invalid_method_405(self, client):
        """Test 405 for invalid method"""
        response = client.get("/query")  # Should be POST
        assert response.status_code == 405

    def test_invalid_json_422(self, client):
        """Test 422 for invalid JSON schema"""
        response = client.post(
            "/query",
            json={"invalid_field": "value"}
        )
        assert response.status_code == 422


def run_tests():
    """Run all tests"""
    pytest.main([__file__, "-v", "--tb=short"])


if __name__ == "__main__":
    run_tests()
