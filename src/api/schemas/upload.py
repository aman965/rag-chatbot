"""
Upload schemas - Pydantic models for file upload endpoints
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class ColumnSchema(BaseModel):
    """Schema for Excel column"""
    name: str = Field(..., description="Column name")
    type: str = Field(..., description="Data type: text, number, date, currency")


class UploadSchema(BaseModel):
    """Schema detected from uploaded Excel"""
    columns: List[ColumnSchema] = Field(..., description="Column definitions")
    row_count: int = Field(..., ge=0, description="Number of data rows")


class ExcelUploadResponse(BaseModel):
    """Response for Excel upload"""
    upload_id: str = Field(..., description="Unique upload ID")
    filename: str = Field(..., description="Original filename")
    schema: UploadSchema = Field(..., description="Detected schema")
    expires_at: datetime = Field(..., description="When this upload expires")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "upload_id": "excel-uuid-123",
                    "filename": "expenses.xlsx",
                    "schema": {
                        "columns": [
                            {"name": "Date", "type": "date"},
                            {"name": "Amount", "type": "currency"},
                            {"name": "Category", "type": "text"}
                        ],
                        "row_count": 5000
                    },
                    "expires_at": "2024-11-28T12:00:00Z"
                }
            ]
        }
    }


class DocumentUploadResponse(BaseModel):
    """Response for document upload (PDF/DOCX)"""
    upload_id: str = Field(..., description="Unique upload ID")
    filename: str = Field(..., description="Original filename")
    pages: int = Field(..., ge=0, description="Number of pages")
    chunks_created: int = Field(..., ge=0, description="Chunks created from document")
    indexed: bool = Field(..., description="Whether document was indexed")
    expires_at: datetime = Field(..., description="When this upload expires")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "upload_id": "doc-uuid-456",
                    "filename": "contract.pdf",
                    "pages": 15,
                    "chunks_created": 42,
                    "indexed": True,
                    "expires_at": "2024-11-28T12:00:00Z"
                }
            ]
        }
    }
