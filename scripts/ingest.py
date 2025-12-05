"""
Document Ingestion Script - Process PDFs and build searchable index

This script:
1. Extracts text from PDFs
2. Chunks the text into manageable pieces
3. Creates embeddings for each chunk
4. Stores in vector database (Qdrant)
5. Builds BM25 index for keyword search

Usage:
    python scripts/ingest.py --file document.pdf
    python scripts/ingest.py --folder ./data/raw/
    python scripts/ingest.py --file document.pdf --collection my_docs
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.pipeline.chunking import PDFExtractor, DocumentChunker, ChunkingStrategy, ExtractedDocument, ExtractedPage
from src.pipeline.embeddings import EmbeddingModel, EmbeddingConfig


def extract_excel(file_path: Path) -> ExtractedDocument:
    """Extract text from Excel file"""
    # Read all sheets
    xlsx = pd.ExcelFile(file_path)
    all_text = []

    for sheet_name in xlsx.sheet_names:
        df = pd.read_excel(xlsx, sheet_name=sheet_name)
        # Convert DataFrame to readable text
        sheet_text = f"## Sheet: {sheet_name}\n\n"
        sheet_text += df.to_string(index=False)
        all_text.append(sheet_text)

    content = "\n\n".join(all_text)

    page = ExtractedPage(
        page_number=1,
        text=content,
        tables=[],
        has_images=False
    )

    return ExtractedDocument(
        document_path=str(file_path),
        document_name=file_path.name,
        total_pages=len(xlsx.sheet_names),
        pages=[page],
        metadata={"source_type": "excel", "sheets": xlsx.sheet_names}
    )


def extract_markdown(file_path: Path) -> ExtractedDocument:
    """Extract text from markdown file"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Create a single ExtractedPage with the markdown content
    page = ExtractedPage(
        page_number=1,
        text=content,
        tables=[],
        has_images=False
    )

    return ExtractedDocument(
        document_path=str(file_path),
        document_name=file_path.name,
        total_pages=1,
        pages=[page],
        metadata={"source_type": "markdown"}
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def ingest_document(
    file_path: str,
    collection_name: str = "documents",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    pattern_preset: str = "generic"
) -> dict:
    """
    Ingest a single document into the RAG system.

    Args:
        file_path: Path to PDF file
        collection_name: Name for the vector collection
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        pattern_preset: Chunking preset (generic, legal, academic, technical)

    Returns:
        Dict with ingestion statistics
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info(f"Processing: {file_path.name}")

    # Step 1: Extract content based on file type
    file_ext = file_path.suffix.lower()

    if file_ext == ".pdf":
        logger.info("[1/4] Extracting text from PDF...")
        extractor = PDFExtractor()
        document = extractor.extract(str(file_path))
    elif file_ext in [".md", ".markdown", ".txt"]:
        logger.info("[1/4] Reading text file...")
        document = extract_markdown(file_path)
    elif file_ext in [".xlsx", ".xls"]:
        logger.info("[1/4] Reading Excel file...")
        document = extract_excel(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_ext}. Supported: .pdf, .md, .txt, .xlsx, .xls")

    logger.info(f"  Extracted {document.total_pages} pages, {len(document.full_text):,} characters")

    # Step 2: Chunk document
    logger.info(f"[2/4] Chunking with {pattern_preset} preset...")
    chunker = DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=ChunkingStrategy.RECURSIVE,
        pattern_preset=pattern_preset
    )
    chunks = chunker.chunk_document(document, include_tables=True)
    logger.info(f"  Created {len(chunks)} chunks")

    # Step 3: Create embeddings
    logger.info("[3/4] Creating embeddings...")
    embed_config = EmbeddingConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2",  # Smaller, faster model
        device="cpu"  # Use CPU for now, GPU later
    )
    embed_model = EmbeddingModel(embed_config)

    # Get embeddings for all chunks
    texts = [chunk.content for chunk in chunks]
    logger.info(f"  Embedding {len(texts)} chunks (this may take a moment)...")
    embeddings = embed_model.embed_batch(texts)
    logger.info(f"  Created {len(embeddings)} embeddings (dim={len(embeddings[0])})")

    # Step 4: Save to disk (file-based storage for simplicity)
    logger.info("[4/4] Saving indices to disk...")

    # Save indices to disk
    output_dir = Path("./data/indices")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save chunks as JSON
    chunks_file = output_dir / f"{collection_name}_chunks.json"
    chunks_data = [
        {
            "id": f"{file_path.stem}_{i}",
            "content": chunk.content,
            "metadata": {
                "source": file_path.name,
                "chunk_index": i,
                "pages": chunk.metadata.page_numbers,
                "chunk_type": chunk.metadata.chunk_type
            }
        }
        for i, chunk in enumerate(chunks)
    ]
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(chunks_data, f, indent=2, ensure_ascii=False)
    logger.info(f"  Saved chunks to {chunks_file}")

    # Save embeddings
    import numpy as np
    embeddings_file = output_dir / f"{collection_name}_embeddings.npy"
    np.save(embeddings_file, np.array(embeddings))
    logger.info(f"  Saved embeddings to {embeddings_file}")

    return {
        "file": file_path.name,
        "pages": document.total_pages,
        "chunks": len(chunks),
        "collection": collection_name,
        "chunks_file": str(chunks_file),
        "embeddings_file": str(embeddings_file)
    }


def ingest_folder(
    folder_path: str,
    collection_name: str = "documents",
    **kwargs
) -> list:
    """Ingest all supported files (PDF, MD, TXT) in a folder"""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    # Find all supported file types
    supported_files = []
    for pattern in ["*.pdf", "*.md", "*.markdown", "*.txt", "*.xlsx", "*.xls"]:
        supported_files.extend(folder.glob(pattern))

    if not supported_files:
        logger.warning(f"No supported files found in {folder}")
        logger.info("Supported formats: .pdf, .md, .txt, .xlsx, .xls")
        return []

    # Count by type
    pdf_count = sum(1 for f in supported_files if f.suffix.lower() == ".pdf")
    md_count = sum(1 for f in supported_files if f.suffix.lower() in [".md", ".markdown"])
    txt_count = sum(1 for f in supported_files if f.suffix.lower() == ".txt")
    excel_count = sum(1 for f in supported_files if f.suffix.lower() in [".xlsx", ".xls"])
    logger.info(f"Found {len(supported_files)} files: {pdf_count} PDF, {md_count} MD, {txt_count} TXT, {excel_count} Excel")

    results = []
    for file in supported_files:
        try:
            result = ingest_document(str(file), collection_name, **kwargs)
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to process {file}: {e}")
            results.append({"file": file.name, "error": str(e)})

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Ingest documents into RAG system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/ingest.py --file document.pdf
  python scripts/ingest.py --folder ./data/raw/
  python scripts/ingest.py --file doc.pdf --collection legal_docs --preset legal
        """
    )

    parser.add_argument("--file", "-f", help="Single PDF file to ingest")
    parser.add_argument("--folder", "-d", help="Folder with PDF files to ingest")
    parser.add_argument("--collection", "-c", default="documents", help="Collection name")
    parser.add_argument("--preset", "-p", default="generic",
                       choices=["generic", "legal", "academic", "technical"],
                       help="Chunking preset")
    parser.add_argument("--chunk-size", type=int, default=800, help="Chunk size")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap")

    args = parser.parse_args()

    if not args.file and not args.folder:
        parser.error("Either --file or --folder is required")

    try:
        if args.file:
            result = ingest_document(
                args.file,
                collection_name=args.collection,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                pattern_preset=args.preset
            )
            print("\n" + "="*50)
            print("INGESTION COMPLETE")
            print("="*50)
            print(f"  File: {result['file']}")
            print(f"  Pages: {result['pages']}")
            print(f"  Chunks: {result['chunks']}")
            print(f"  Collection: {result['collection']}")
            print(f"  Chunks saved to: {result['chunks_file']}")
            print(f"  Embeddings saved to: {result['embeddings_file']}")

        elif args.folder:
            results = ingest_folder(
                args.folder,
                collection_name=args.collection,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                pattern_preset=args.preset
            )
            print("\n" + "="*50)
            print("BATCH INGESTION COMPLETE")
            print("="*50)
            for r in results:
                if "error" in r:
                    print(f"  FAILED: {r['file']} - {r['error']}")
                else:
                    print(f"  OK: {r['file']} ({r['chunks']} chunks)")

    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
