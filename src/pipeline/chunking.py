"""
Document Processing and Chunking Module

This module provides text extraction and chunking capabilities for the RAG pipeline.
Domain-agnostic: Works with any document type (legal, technical, research, manuals, etc.)

Features:
- PDF text extraction (digital and scanned)
- Multiple chunking strategies (fixed, recursive, structure-aware)
- Table extraction and formatting
- Customizable structure patterns for domain-specific documents
- Metadata attachment for enhanced retrieval

Reference: PDF1 - Document Processing & Chunking Algorithms
"""

import re
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any, Tuple, Generator
from enum import Enum
import logging

# Document processing libraries
import pdfplumber
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    STRUCTURE_AWARE = "structure_aware"
    SEMANTIC = "semantic"


@dataclass
class ChunkMetadata:
    """Metadata attached to each chunk for retrieval context."""
    document_id: str
    document_name: str
    chunk_index: int
    total_chunks: int
    page_numbers: List[int]
    section: Optional[str] = None
    chapter: Optional[str] = None
    subsection: Optional[str] = None
    chunk_type: str = "text"  # text, table, header, list
    start_char: int = 0
    end_char: int = 0
    hierarchy_level: int = 0
    parent_chunk_id: Optional[str] = None
    has_table: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A text chunk with associated metadata."""
    chunk_id: str
    content: str
    metadata: ChunkMetadata

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary for JSON serialization."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": asdict(self.metadata)
        }


@dataclass
class ExtractedPage:
    """Represents extracted content from a single page."""
    page_number: int
    text: str
    tables: List[Dict[str, Any]]
    has_images: bool = False


@dataclass
class ExtractedDocument:
    """Complete extracted document with all pages."""
    document_path: str
    document_name: str
    total_pages: int
    pages: List[ExtractedPage]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Get concatenated text from all pages."""
        return "\n\n".join(page.text for page in self.pages if page.text)

    @property
    def all_tables(self) -> List[Tuple[int, Dict[str, Any]]]:
        """Get all tables with their page numbers."""
        tables = []
        for page in self.pages:
            for table in page.tables:
                tables.append((page.page_number, table))
        return tables


class PDFExtractor:
    """
    Extracts text and tables from PDF documents.

    Uses pdfplumber as primary extractor with PyPDF2 as fallback.
    Handles both digital and scanned PDFs (OCR requires additional setup).
    """

    def __init__(self, ocr_enabled: bool = False):
        """
        Initialize the PDF extractor.

        Args:
            ocr_enabled: Enable OCR for scanned documents (requires tesseract)
        """
        self.ocr_enabled = ocr_enabled

    def extract(self, pdf_path: str) -> ExtractedDocument:
        """
        Extract text and tables from a PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            ExtractedDocument with all extracted content
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if not path.suffix.lower() == '.pdf':
            raise ValueError(f"Not a PDF file: {pdf_path}")

        logger.info(f"Extracting content from: {path.name}")

        pages = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)

                for page_num, page in enumerate(pdf.pages, start=1):
                    # Extract text
                    text = page.extract_text() or ""

                    # Clean the text
                    text = self._clean_text(text)

                    # Extract tables
                    tables = self._extract_tables(page)

                    # Check for images
                    has_images = len(page.images) > 0 if hasattr(page, 'images') else False

                    pages.append(ExtractedPage(
                        page_number=page_num,
                        text=text,
                        tables=tables,
                        has_images=has_images
                    ))

                    logger.debug(f"Extracted page {page_num}/{total_pages}")

        except Exception as e:
            logger.warning(f"pdfplumber failed, trying PyPDF2: {e}")
            pages = self._fallback_extract(pdf_path)
            total_pages = len(pages)

        return ExtractedDocument(
            document_path=str(path.absolute()),
            document_name=path.stem,
            total_pages=total_pages,
            pages=pages,
            metadata={
                "file_size": path.stat().st_size,
                "extraction_method": "pdfplumber"
            }
        )

    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        if not text:
            return ""

        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)

        # Fix common OCR/extraction issues
        text = text.replace('\x00', '')  # Remove null bytes
        text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)  # Add space between camelCase

        # Preserve paragraph breaks (double newlines)
        text = re.sub(r'\n\s*\n', '\n\n', text)

        return text.strip()

    def _extract_tables(self, page) -> List[Dict[str, Any]]:
        """Extract tables from a page."""
        tables = []

        try:
            extracted_tables = page.extract_tables()

            for idx, table_data in enumerate(extracted_tables):
                if not table_data:
                    continue

                # Convert to structured format
                table = {
                    "table_index": idx,
                    "rows": len(table_data),
                    "columns": len(table_data[0]) if table_data else 0,
                    "headers": table_data[0] if table_data else [],
                    "data": table_data[1:] if len(table_data) > 1 else [],
                    "raw": table_data
                }

                # Generate markdown representation
                table["markdown"] = self._table_to_markdown(table_data)

                tables.append(table)

        except Exception as e:
            logger.warning(f"Table extraction failed: {e}")

        return tables

    def _table_to_markdown(self, table_data: List[List[str]]) -> str:
        """Convert table data to markdown format."""
        if not table_data:
            return ""

        lines = []

        # Header row
        headers = [str(cell or "").strip() for cell in table_data[0]]
        lines.append("| " + " | ".join(headers) + " |")

        # Separator
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

        # Data rows
        for row in table_data[1:]:
            cells = [str(cell or "").strip() for cell in row]
            # Pad row if necessary
            while len(cells) < len(headers):
                cells.append("")
            lines.append("| " + " | ".join(cells[:len(headers)]) + " |")

        return "\n".join(lines)

    def _fallback_extract(self, pdf_path: str) -> List[ExtractedPage]:
        """Fallback extraction using PyPDF2."""
        pages = []

        with open(pdf_path, 'rb') as f:
            reader = PdfReader(f)

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                text = self._clean_text(text)

                pages.append(ExtractedPage(
                    page_number=page_num,
                    text=text,
                    tables=[],
                    has_images=False
                ))

        return pages


class DocumentChunker:
    """
    Chunks documents using various strategies.

    Domain-agnostic: Works with any document type by using customizable structure patterns.

    Supports:
    - Fixed-size chunking (universal)
    - Recursive character chunking (recommended default)
    - Structure-aware chunking (with customizable patterns)
    """

    # Separator hierarchy for recursive chunking
    DEFAULT_SEPARATORS = [
        "\n\n\n",      # Multiple blank lines (major sections)
        "\n\n",        # Paragraph breaks
        "\n",          # Line breaks
        ". ",          # Sentence boundaries
        "; ",          # Clause boundaries
        ", ",          # Phrase boundaries
        " ",           # Word boundaries
    ]

    # Structure patterns for different document types
    # These can be overridden via structure_patterns parameter
    STRUCTURE_PATTERN_PRESETS = {
        # Legal documents (acts, laws, regulations)
        "legal": {
            "chapter": re.compile(r'^(?:Chapter|CHAPTER)\s+(\d+|[IVXLC]+)', re.MULTILINE),
            "section": re.compile(r'^(?:Section|SECTION|Sec\.?)\s+(\d+[A-Za-z]*)', re.MULTILINE),
            "subsection": re.compile(r'^\((\d+|[a-z]+|[ivx]+)\)', re.MULTILINE),
            "article": re.compile(r'^(?:Article|ARTICLE)\s+(\d+|[IVXLC]+)', re.MULTILINE),
            "rule": re.compile(r'^(?:Rule|RULE)\s+(\d+[A-Za-z]*)', re.MULTILINE),
            "schedule": re.compile(r'^(?:Schedule|SCHEDULE)\s+(\d+|[IVXLC]+|[A-Z])', re.MULTILINE),
        },
        # Academic/research papers
        "academic": {
            "chapter": re.compile(r'^(?:\d+\.?\s+)?(?:Chapter|CHAPTER)\s+', re.MULTILINE),
            "section": re.compile(r'^(\d+\.)+\s+[A-Z]', re.MULTILINE),  # 1.1, 2.3, etc.
            "subsection": re.compile(r'^(\d+\.){2,}\s+', re.MULTILINE),  # 1.1.1, etc.
            "abstract": re.compile(r'^(?:Abstract|ABSTRACT)\s*[:\n]', re.MULTILINE),
            "references": re.compile(r'^(?:References|REFERENCES|Bibliography)\s*$', re.MULTILINE),
        },
        # Technical manuals/documentation
        "technical": {
            "chapter": re.compile(r'^(?:Chapter|Part)\s+(\d+|[IVXLC]+)', re.MULTILINE | re.IGNORECASE),
            "section": re.compile(r'^(\d+\.)+\s+', re.MULTILINE),
            "procedure": re.compile(r'^(?:Step|Procedure)\s+\d+', re.MULTILINE | re.IGNORECASE),
            "note": re.compile(r'^(?:Note|Warning|Caution):', re.MULTILINE | re.IGNORECASE),
        },
        # Generic (works with most documents)
        "generic": {
            "chapter": re.compile(r'^(?:Chapter|Part|Module)\s+(\d+|[IVXLC]+)', re.MULTILINE | re.IGNORECASE),
            "section": re.compile(r'^(\d+\.)+\s+', re.MULTILINE),
            "heading": re.compile(r'^[A-Z][A-Z\s]{5,}$', re.MULTILINE),  # ALL CAPS headings
        }
    }

    # Default to generic patterns (backward compatible via LEGAL_PATTERNS alias)
    LEGAL_PATTERNS = STRUCTURE_PATTERN_PRESETS["legal"]

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        separators: Optional[List[str]] = None,
        min_chunk_size: int = 100,
        structure_patterns: Optional[Dict[str, Any]] = None,
        pattern_preset: str = "generic"
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target size for each chunk (in characters)
            chunk_overlap: Number of overlapping characters between chunks
            strategy: Chunking strategy to use
            separators: Custom separator hierarchy for recursive chunking
            min_chunk_size: Minimum allowed chunk size
            structure_patterns: Custom regex patterns for structure detection
            pattern_preset: Preset patterns ("legal", "academic", "technical", "generic")
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.min_chunk_size = min_chunk_size

        # Set structure patterns
        if structure_patterns:
            self.structure_patterns = structure_patterns
        else:
            self.structure_patterns = self.STRUCTURE_PATTERN_PRESETS.get(
                pattern_preset,
                self.STRUCTURE_PATTERN_PRESETS["generic"]
            )

    def chunk_document(
        self,
        document: ExtractedDocument,
        include_tables: bool = True
    ) -> List[Chunk]:
        """
        Chunk an extracted document.

        Args:
            document: The extracted document to chunk
            include_tables: Whether to include tables as separate chunks

        Returns:
            List of Chunk objects
        """
        document_id = self._generate_document_id(document.document_path)

        logger.info(f"Chunking document: {document.document_name} using {self.strategy.value}")

        if self.strategy == ChunkingStrategy.FIXED_SIZE:
            text_chunks = self._fixed_size_chunk(document.full_text)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            text_chunks = self._recursive_chunk(document.full_text)
        elif self.strategy == ChunkingStrategy.STRUCTURE_AWARE:
            text_chunks = self._structure_aware_chunk(document)
        else:
            text_chunks = self._recursive_chunk(document.full_text)

        chunks = []
        total_chunks = len(text_chunks)

        # Add table chunks if requested
        if include_tables:
            total_chunks += len(document.all_tables)

        # Create Chunk objects for text chunks
        for idx, (text, start_char, end_char) in enumerate(text_chunks):
            page_numbers = self._find_page_numbers(document, start_char, end_char)
            section_info = self._detect_section(text)

            metadata = ChunkMetadata(
                document_id=document_id,
                document_name=document.document_name,
                chunk_index=idx,
                total_chunks=total_chunks,
                page_numbers=page_numbers,
                section=section_info.get("section"),
                chapter=section_info.get("chapter"),
                subsection=section_info.get("subsection"),
                chunk_type="text",
                start_char=start_char,
                end_char=end_char,
                has_table=False
            )

            chunk_id = self._generate_chunk_id(document_id, idx, text)

            chunks.append(Chunk(
                chunk_id=chunk_id,
                content=text,
                metadata=metadata
            ))

        # Add table chunks
        if include_tables:
            for table_idx, (page_num, table) in enumerate(document.all_tables):
                table_content = table.get("markdown", str(table.get("raw", "")))

                metadata = ChunkMetadata(
                    document_id=document_id,
                    document_name=document.document_name,
                    chunk_index=len(chunks),
                    total_chunks=total_chunks,
                    page_numbers=[page_num],
                    chunk_type="table",
                    start_char=0,
                    end_char=len(table_content),
                    has_table=True,
                    extra={
                        "table_index": table_idx,
                        "rows": table.get("rows", 0),
                        "columns": table.get("columns", 0)
                    }
                )

                chunk_id = self._generate_chunk_id(
                    document_id,
                    len(chunks),
                    table_content
                )

                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    content=table_content,
                    metadata=metadata
                ))

        logger.info(f"Created {len(chunks)} chunks from {document.document_name}")

        return chunks

    def _fixed_size_chunk(
        self,
        text: str
    ) -> List[Tuple[str, int, int]]:
        """Simple fixed-size chunking."""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at a sentence boundary
            if end < len(text):
                # Look for sentence end within a window
                window_start = max(end - 50, start)
                window = text[window_start:end + 50]

                for sep in ['. ', '.\n', '? ', '! ']:
                    sep_pos = window.rfind(sep)
                    if sep_pos != -1:
                        end = window_start + sep_pos + len(sep)
                        break

            chunk_text = text[start:end].strip()

            if len(chunk_text) >= self.min_chunk_size:
                chunks.append((chunk_text, start, end))

            start = end - self.chunk_overlap

            if start >= len(text):
                break

        return chunks

    def _recursive_chunk(
        self,
        text: str,
        separators: Optional[List[str]] = None
    ) -> List[Tuple[str, int, int]]:
        """
        Recursive character text splitter.

        Recursively splits text using a hierarchy of separators,
        trying larger separators first and falling back to smaller ones.
        """
        separators = separators or self.separators

        final_chunks = []
        self._recursive_split(
            text,
            separators,
            final_chunks,
            start_offset=0
        )

        return final_chunks

    def _recursive_split(
        self,
        text: str,
        separators: List[str],
        final_chunks: List[Tuple[str, int, int]],
        start_offset: int
    ):
        """Recursive helper for chunking."""
        if not text:
            return

        # Base case: text is small enough
        if len(text) <= self.chunk_size:
            if len(text) >= self.min_chunk_size:
                final_chunks.append((text.strip(), start_offset, start_offset + len(text)))
            return

        # Try each separator
        separator = separators[0] if separators else ""
        remaining_separators = separators[1:] if len(separators) > 1 else [""]

        if separator:
            splits = text.split(separator)
        else:
            # Character-level splitting as last resort
            splits = [text[i:i+self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        current_chunk = ""
        current_start = start_offset

        for i, split in enumerate(splits):
            # Calculate the position in original text
            if separator:
                split_with_sep = split + (separator if i < len(splits) - 1 else "")
            else:
                split_with_sep = split

            # If adding this split would exceed chunk_size
            if len(current_chunk) + len(split_with_sep) > self.chunk_size:
                # Save current chunk if it's large enough
                if len(current_chunk) >= self.min_chunk_size:
                    final_chunks.append((
                        current_chunk.strip(),
                        current_start,
                        current_start + len(current_chunk)
                    ))
                    # Apply overlap
                    overlap_text = current_chunk[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                    current_start = current_start + len(current_chunk) - len(overlap_text)
                    current_chunk = overlap_text

                # If split itself is too large, recursively split it
                if len(split_with_sep) > self.chunk_size:
                    # Save current chunk first
                    if current_chunk.strip():
                        final_chunks.append((
                            current_chunk.strip(),
                            current_start,
                            current_start + len(current_chunk)
                        ))

                    # Recursively split the large segment
                    self._recursive_split(
                        split_with_sep,
                        remaining_separators,
                        final_chunks,
                        current_start + len(current_chunk)
                    )
                    current_chunk = ""
                    current_start = start_offset + text.find(split) + len(split_with_sep)
                else:
                    current_chunk += split_with_sep
            else:
                current_chunk += split_with_sep

        # Don't forget the last chunk
        if len(current_chunk) >= self.min_chunk_size:
            final_chunks.append((
                current_chunk.strip(),
                current_start,
                current_start + len(current_chunk)
            ))

    def _structure_aware_chunk(
        self,
        document: ExtractedDocument
    ) -> List[Tuple[str, int, int]]:
        """
        Structure-aware chunking for legal documents.

        Identifies and respects document structure (chapters, sections, etc.)
        to create more semantically meaningful chunks.
        """
        full_text = document.full_text

        # Find all structural markers
        markers = []

        for pattern_name, pattern in self.structure_patterns.items():
            for match in pattern.finditer(full_text):
                markers.append({
                    "type": pattern_name,
                    "position": match.start(),
                    "text": match.group(0),
                    "number": match.group(1)
                })

        # Sort markers by position
        markers.sort(key=lambda x: x["position"])

        # If no structure found, fall back to recursive chunking
        if not markers:
            logger.debug("No legal structure found, using recursive chunking")
            return self._recursive_chunk(full_text)

        chunks = []

        # Create chunks based on structure
        for i, marker in enumerate(markers):
            start = marker["position"]

            # End is either next marker or end of text
            if i + 1 < len(markers):
                end = markers[i + 1]["position"]
            else:
                end = len(full_text)

            section_text = full_text[start:end].strip()

            # If section is too large, recursively chunk it
            if len(section_text) > self.chunk_size * 2:
                sub_chunks = self._recursive_chunk(section_text)
                for sub_text, sub_start, sub_end in sub_chunks:
                    chunks.append((
                        sub_text,
                        start + sub_start,
                        start + sub_end
                    ))
            elif len(section_text) >= self.min_chunk_size:
                chunks.append((section_text, start, end))

        # Handle text before first marker
        if markers and markers[0]["position"] > 0:
            preamble = full_text[:markers[0]["position"]].strip()
            if len(preamble) >= self.min_chunk_size:
                pre_chunks = self._recursive_chunk(preamble)
                chunks = pre_chunks + chunks

        # Sort by position
        chunks.sort(key=lambda x: x[1])

        return chunks

    def _find_page_numbers(
        self,
        document: ExtractedDocument,
        start_char: int,
        end_char: int
    ) -> List[int]:
        """Find which pages a chunk spans."""
        pages = []
        cumulative_length = 0

        for page in document.pages:
            page_start = cumulative_length
            page_end = cumulative_length + len(page.text) + 2  # +2 for \n\n separator

            # Check if chunk overlaps with this page
            if start_char < page_end and end_char > page_start:
                pages.append(page.page_number)

            cumulative_length = page_end

        return pages if pages else [1]

    def _detect_section(self, text: str) -> Dict[str, Optional[str]]:
        """Detect section information from chunk text."""
        result = {
            "chapter": None,
            "section": None,
            "subsection": None
        }

        for pattern_name in ["chapter", "section", "subsection"]:
            pattern = self.structure_patterns.get(pattern_name)
            if pattern:
                match = pattern.search(text[:500])  # Search in first 500 chars
                if match:
                    result[pattern_name] = match.group(0)

        return result

    def _generate_document_id(self, document_path: str) -> str:
        """Generate a unique document ID."""
        return hashlib.md5(document_path.encode()).hexdigest()[:12]

    def _generate_chunk_id(
        self,
        document_id: str,
        chunk_index: int,
        content: str
    ) -> str:
        """Generate a unique chunk ID."""
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"{document_id}_{chunk_index:04d}_{content_hash}"


def process_document(
    pdf_path: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    strategy: str = "recursive",
    output_path: Optional[str] = None
) -> List[Chunk]:
    """
    Main function to process a PDF document into chunks.

    Args:
        pdf_path: Path to the PDF file
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
        strategy: Chunking strategy ("fixed_size", "recursive", "structure_aware")
        output_path: Optional path to save chunks as JSON

    Returns:
        List of Chunk objects
    """
    # Map strategy string to enum
    strategy_map = {
        "fixed_size": ChunkingStrategy.FIXED_SIZE,
        "recursive": ChunkingStrategy.RECURSIVE,
        "structure_aware": ChunkingStrategy.STRUCTURE_AWARE,
    }
    chunking_strategy = strategy_map.get(strategy, ChunkingStrategy.RECURSIVE)

    # Extract document
    extractor = PDFExtractor()
    document = extractor.extract(pdf_path)

    # Chunk document
    chunker = DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=chunking_strategy
    )
    chunks = chunker.chunk_document(document)

    # Save to JSON if output path provided
    if output_path:
        save_chunks_to_json(chunks, output_path)

    return chunks


def save_chunks_to_json(chunks: List[Chunk], output_path: str):
    """Save chunks to a JSON file."""
    output = {
        "total_chunks": len(chunks),
        "chunks": [chunk.to_dict() for chunk in chunks]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


def load_chunks_from_json(json_path: str) -> List[Chunk]:
    """Load chunks from a JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    chunks = []
    for chunk_data in data["chunks"]:
        metadata = ChunkMetadata(**chunk_data["metadata"])
        chunk = Chunk(
            chunk_id=chunk_data["chunk_id"],
            content=chunk_data["content"],
            metadata=metadata
        )
        chunks.append(chunk)

    return chunks


# CLI interface for testing
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python chunking.py <pdf_path> [output_json_path]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    logging.basicConfig(level=logging.INFO)

    chunks = process_document(
        pdf_path=pdf_path,
        chunk_size=800,
        chunk_overlap=150,
        strategy="recursive",
        output_path=output_path
    )

    print(f"\nProcessed {len(chunks)} chunks")

    # Print first few chunks as sample
    for chunk in chunks[:3]:
        print(f"\n--- Chunk {chunk.metadata.chunk_index} ---")
        print(f"Type: {chunk.metadata.chunk_type}")
        print(f"Pages: {chunk.metadata.page_numbers}")
        print(f"Content preview: {chunk.content[:200]}...")
