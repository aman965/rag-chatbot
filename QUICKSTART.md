# Quick Start Guide - RAG Chatbot

## How the System Works

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        RAG SYSTEM WORKFLOW                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  [1] INGESTION (One-time per document)                                  │
│      ─────────────────────────────────                                  │
│      PDF File → Extract Text → Chunk → Embed → Store Index              │
│                                                                         │
│  [2] QUERY (Every time you ask a question)                              │
│      ────────────────────────────────────                               │
│      Question → Search Index → Get Context → LLM → Answer               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Step 1: Activate Virtual Environment

```bash
cd C:\Users\Aman\Documents\Nirnay_docs\Chatbot_Dec25\chatbot_v1

# Windows
venv\Scripts\activate
```

---

## Step 2: Ingest Your Documents

**Put your PDF files in `data/raw/` folder**, then run:

```bash
# Single file (RECOMMENDED FOR FIRST TEST)
python scripts/ingest.py --file "data/raw/your_document.pdf"

# With specific preset (for legal documents)
python scripts/ingest.py --file "data/raw/tax_law.pdf" --preset legal --collection tax_docs

# Entire folder
python scripts/ingest.py --folder "data/raw/"
```

### What happens during ingestion:
1. **PDF Extraction** - Text extracted from all pages
2. **Chunking** - Text split into ~800 character pieces
3. **Embedding** - Each chunk converted to 384-dim vector (using all-MiniLM-L6-v2)
4. **Storage** - Saved to `data/indices/` as JSON + numpy files

### Presets for different document types:
- `generic` - Default, works for most documents
- `legal` - For legal documents, tax laws, acts
- `academic` - For research papers, textbooks
- `technical` - For technical manuals, documentation

---

## Step 3: Query Your Documents

```bash
# Single question
python scripts/query.py "What is linear programming?"

# Interactive mode (recommended)
python scripts/query.py --interactive

# Search only (no LLM answer generation)
python scripts/query.py "Section 54" --search-only
```

---

## Quick Test with Sample Document

```bash
# 1. Copy any small PDF to data/raw/
mkdir data\raw

# 2. Ingest it
python scripts/ingest.py --file "path/to/your/small_document.pdf"

# 3. Query it
python scripts/query.py --interactive
```

---

## About GPU Acceleration

### Current Setup (CPU-only)
- **Embedding model**: `all-MiniLM-L6-v2` (small, fast, CPU-friendly)
- **Speed**: ~50-100 chunks/second on CPU
- **Memory**: ~500MB RAM

### When to Add GPU
GPU acceleration helps when:
- Processing large documents (500+ pages)
- Need faster embedding (10x speedup)
- Running many queries per second

### How to Enable GPU Later

```bash
# 1. Install PyTorch with CUDA (check your CUDA version first)
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 2. Change device in code
embed_config = EmbeddingConfig(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    device="cuda"  # Changed from "cpu"
)
```

### GPU Models (Optional Upgrade)
For better quality (but slower without GPU):
- `all-mpnet-base-v2` - Higher quality, 768 dimensions
- `e5-large-v2` - Best quality, but needs GPU

---

## Testing Workflow Summary

```
┌──────────────────────────────────────────────────────────────────────┐
│                    SIMPLE TEST WORKFLOW                               │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. Find a small PDF (5-20 pages)                                    │
│     └── Put in data/raw/                                             │
│                                                                      │
│  2. Ingest:                                                          │
│     └── python scripts/ingest.py --file "data/raw/test.pdf"          │
│                                                                      │
│  3. Query:                                                           │
│     └── python scripts/query.py --interactive                        │
│                                                                      │
│  4. Check results                                                    │
│     └── Does it find relevant content?                               │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Where Things Are Stored

```
chatbot_v1/
├── data/
│   ├── raw/              ← PUT YOUR PDFs HERE
│   ├── indices/          ← Processed chunks & embeddings (auto-created)
│   │   ├── documents_chunks.json
│   │   └── documents_embeddings.npy
│   └── outputs/          ← Excel analysis outputs
├── scripts/
│   ├── ingest.py         ← Run this to process PDFs
│   └── query.py          ← Run this to ask questions
```

---

## Common Issues

### "No indexed data found"
Run ingestion first:
```bash
python scripts/ingest.py --file "your_document.pdf"
```

### "LLM not available"
The system works without LLM (shows search results only).
To enable full answers:
```bash
# Start Ollama
ollama serve

# Pull a model
ollama pull llama3.2:3b
```

### Slow embedding
- First run downloads model (~90MB)
- Subsequent runs are faster (model cached)
- For large docs, consider GPU

---

## Example Session

```
$ python scripts/ingest.py --file "data/raw/tax_guide.pdf" --preset legal

2024-12-04 10:00:00 - INFO - Processing: tax_guide.pdf
2024-12-04 10:00:01 - INFO - [1/4] Extracting text from PDF...
2024-12-04 10:00:02 - INFO -   Extracted 45 pages, 89,234 characters
2024-12-04 10:00:02 - INFO - [2/4] Chunking with legal preset...
2024-12-04 10:00:02 - INFO -   Created 156 chunks
2024-12-04 10:00:02 - INFO - [3/4] Creating embeddings...
2024-12-04 10:00:08 - INFO -   Created 156 embeddings (dim=384)
2024-12-04 10:00:08 - INFO - [4/4] Storing in vector database...
2024-12-04 10:00:08 - INFO -   Stored 156 documents in 'documents'

==================================================
INGESTION COMPLETE
==================================================
  File: tax_guide.pdf
  Pages: 45
  Chunks: 156
  Collection: documents


$ python scripts/query.py --interactive

============================================================
RAG Chatbot - Interactive Mode
Collection: documents
Type 'quit' to exit
============================================================

You: What is Section 54 exemption?