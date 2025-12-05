"""
Upload routes - File upload endpoints
"""

import os
import uuid
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Form

from ..schemas import (
    ExcelUploadResponse,
    DocumentUploadResponse,
    ColumnSchema,
    UploadSchema
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/upload", tags=["Upload"])

# Upload storage path
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./data/uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Session TTL
SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", 24))

# Max file size (MB)
MAX_FILE_SIZE_MB = int(os.getenv("UPLOAD_MAX_SIZE_MB", 50))


def _get_expiry_time() -> datetime:
    """Get upload expiry time"""
    return datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)


def _detect_excel_schema(file_path: Path) -> UploadSchema:
    """Detect schema from Excel file"""
    try:
        import pandas as pd
        df = pd.read_excel(file_path, nrows=100)

        columns = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            if "int" in dtype or "float" in dtype:
                col_type = "number"
            elif "datetime" in dtype:
                col_type = "date"
            else:
                col_type = "text"
            columns.append(ColumnSchema(name=str(col), type=col_type))

        # Get full row count
        df_full = pd.read_excel(file_path)

        return UploadSchema(columns=columns, row_count=len(df_full))
    except Exception as e:
        logger.error(f"Schema detection failed: {e}")
        return UploadSchema(columns=[], row_count=0)


@router.post(
    "/excel",
    response_model=ExcelUploadResponse,
    summary="Upload Excel file",
    description="Upload an Excel or CSV file for analysis"
)
async def upload_excel(
    file: UploadFile = File(..., description="Excel or CSV file"),
    description: Optional[str] = Form(None, description="Optional description")
) -> ExcelUploadResponse:
    """
    Upload an Excel/CSV file for analysis.

    The file will be parsed and its schema detected automatically.
    The upload will expire after the configured session TTL.
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in [".xlsx", ".xls", ".csv"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {ext}. Allowed: .xlsx, .xls, .csv"
        )

    # Check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {size_mb:.1f}MB. Max: {MAX_FILE_SIZE_MB}MB"
        )

    # Generate upload ID and save file
    upload_id = f"excel-{uuid.uuid4().hex[:12]}"
    file_path = UPLOAD_DIR / f"{upload_id}{ext}"

    try:
        with open(file_path, "wb") as f:
            f.write(content)

        # Detect schema
        schema = _detect_excel_schema(file_path)

        return ExcelUploadResponse(
            upload_id=upload_id,
            filename=file.filename,
            schema=schema,
            expires_at=_get_expiry_time()
        )

    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        logger.error(f"Excel upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post(
    "/document",
    response_model=DocumentUploadResponse,
    summary="Upload document",
    description="Upload a PDF or DOCX file for RAG processing"
)
async def upload_document(
    file: UploadFile = File(..., description="PDF or DOCX file"),
    index_for_session: bool = Form(True, description="Create temp vector index")
) -> DocumentUploadResponse:
    """
    Upload a PDF or DOCX document for RAG processing.

    The document will be chunked and optionally indexed for the session.
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in [".pdf", ".docx"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {ext}. Allowed: .pdf, .docx"
        )

    # Check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {size_mb:.1f}MB. Max: {MAX_FILE_SIZE_MB}MB"
        )

    # Generate upload ID and save file
    upload_id = f"doc-{uuid.uuid4().hex[:12]}"
    file_path = UPLOAD_DIR / f"{upload_id}{ext}"

    try:
        with open(file_path, "wb") as f:
            f.write(content)

        # Process document
        pages = 0
        chunks_created = 0

        if ext == ".pdf":
            try:
                from src.pipeline import process_document
                chunks = process_document(str(file_path))
                chunks_created = len(chunks)
                # Get page count
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    pages = len(pdf.pages)
            except Exception as e:
                logger.warning(f"PDF processing failed: {e}")
                pages = 0
                chunks_created = 0

        return DocumentUploadResponse(
            upload_id=upload_id,
            filename=file.filename,
            pages=pages,
            chunks_created=chunks_created,
            indexed=index_for_session and chunks_created > 0,
            expires_at=_get_expiry_time()
        )

    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        logger.error(f"Document upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")
