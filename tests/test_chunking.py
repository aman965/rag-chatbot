"""
Tests for the document processing and chunking module.
"""

import pytest
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.chunking import (
    PDFExtractor,
    DocumentChunker,
    ChunkingStrategy,
    process_document,
    save_chunks_to_json,
    load_chunks_from_json
)


# Use one of the docs PDFs for testing
TEST_PDF = Path(__file__).parent.parent / "docs" / "PDF1_Document_Processing_Chunking_Algorithms.pdf"


class TestPDFExtractor:
    """Tests for PDFExtractor class."""

    def test_extract_pdf_exists(self):
        """Test extracting an existing PDF."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        assert document is not None
        assert document.total_pages > 0
        assert len(document.pages) > 0
        assert document.document_name == "PDF1_Document_Processing_Chunking_Algorithms"

    def test_extract_nonexistent_pdf(self):
        """Test extracting a non-existent PDF raises error."""
        extractor = PDFExtractor()

        with pytest.raises(FileNotFoundError):
            extractor.extract("nonexistent.pdf")

    def test_extract_non_pdf_file(self, tmp_path):
        """Test extracting a non-PDF file raises error."""
        # Create a non-PDF file
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is not a PDF")

        extractor = PDFExtractor()

        with pytest.raises(ValueError):
            extractor.extract(str(test_file))

    def test_full_text_property(self):
        """Test full_text property concatenates all pages."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        full_text = document.full_text
        assert len(full_text) > 0
        assert isinstance(full_text, str)


class TestDocumentChunker:
    """Tests for DocumentChunker class."""

    def test_fixed_size_chunking(self):
        """Test fixed-size chunking strategy."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        chunker = DocumentChunker(
            chunk_size=500,
            chunk_overlap=50,
            strategy=ChunkingStrategy.FIXED_SIZE
        )

        chunks = chunker.chunk_document(document, include_tables=False)

        assert len(chunks) > 0
        # Most chunks should be close to target size
        for chunk in chunks:
            assert len(chunk.content) <= 600  # Some tolerance for boundary seeking

    def test_recursive_chunking(self):
        """Test recursive chunking strategy."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        chunker = DocumentChunker(
            chunk_size=800,
            chunk_overlap=150,
            strategy=ChunkingStrategy.RECURSIVE
        )

        chunks = chunker.chunk_document(document, include_tables=False)

        assert len(chunks) > 0
        # Verify metadata is attached
        for chunk in chunks:
            assert chunk.chunk_id is not None
            assert chunk.metadata.document_id is not None
            assert chunk.metadata.page_numbers is not None

    def test_structure_aware_chunking(self):
        """Test structure-aware chunking strategy."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        chunker = DocumentChunker(
            chunk_size=800,
            chunk_overlap=150,
            strategy=ChunkingStrategy.STRUCTURE_AWARE
        )

        chunks = chunker.chunk_document(document, include_tables=False)

        assert len(chunks) > 0

    def test_chunk_overlap(self):
        """Test that chunk overlap is applied."""
        # Create a simple test with known text
        simple_text = "A" * 1000 + " " + "B" * 1000

        chunker = DocumentChunker(
            chunk_size=500,
            chunk_overlap=100,
            strategy=ChunkingStrategy.FIXED_SIZE,
            min_chunk_size=50
        )

        chunks = chunker._fixed_size_chunk(simple_text)

        # Should have multiple chunks
        assert len(chunks) > 2

    def test_min_chunk_size(self):
        """Test that minimum chunk size is respected."""
        chunker = DocumentChunker(
            chunk_size=500,
            chunk_overlap=50,
            min_chunk_size=100
        )

        # Short text should be skipped
        short_chunks = chunker._fixed_size_chunk("Short text")
        assert len(short_chunks) == 0


class TestChunkMetadata:
    """Tests for chunk metadata."""

    def test_metadata_completeness(self):
        """Test that all metadata fields are populated."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        extractor = PDFExtractor()
        document = extractor.extract(str(TEST_PDF))

        chunker = DocumentChunker(chunk_size=800, chunk_overlap=150)
        chunks = chunker.chunk_document(document)

        for chunk in chunks:
            assert chunk.metadata.document_id is not None
            assert chunk.metadata.document_name is not None
            assert chunk.metadata.chunk_index >= 0
            assert chunk.metadata.total_chunks > 0
            assert len(chunk.metadata.page_numbers) > 0
            assert chunk.metadata.chunk_type in ["text", "table"]


class TestJSONSerialization:
    """Tests for JSON save/load functionality."""

    def test_save_and_load_chunks(self, tmp_path):
        """Test saving and loading chunks to/from JSON."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        output_file = tmp_path / "chunks.json"

        # Process and save
        chunks = process_document(
            pdf_path=str(TEST_PDF),
            chunk_size=800,
            chunk_overlap=150,
            strategy="recursive",
            output_path=str(output_file)
        )

        assert output_file.exists()

        # Load and verify
        loaded_chunks = load_chunks_from_json(str(output_file))

        assert len(loaded_chunks) == len(chunks)
        assert loaded_chunks[0].chunk_id == chunks[0].chunk_id
        assert loaded_chunks[0].content == chunks[0].content

    def test_chunk_to_dict(self):
        """Test chunk serialization to dictionary."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        chunks = process_document(str(TEST_PDF))

        for chunk in chunks[:3]:
            chunk_dict = chunk.to_dict()
            assert "chunk_id" in chunk_dict
            assert "content" in chunk_dict
            assert "metadata" in chunk_dict
            assert "document_id" in chunk_dict["metadata"]


class TestProcessDocument:
    """Tests for the main process_document function."""

    def test_process_document_basic(self):
        """Test basic document processing."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        chunks = process_document(str(TEST_PDF))

        assert len(chunks) > 0
        assert all(chunk.content for chunk in chunks)

    def test_process_document_with_different_strategies(self):
        """Test processing with different chunking strategies."""
        if not TEST_PDF.exists():
            pytest.skip("Test PDF not found")

        strategies = ["fixed_size", "recursive", "structure_aware"]

        for strategy in strategies:
            chunks = process_document(
                str(TEST_PDF),
                strategy=strategy
            )
            assert len(chunks) > 0, f"Strategy {strategy} produced no chunks"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
