# RAG Chatbot Architecture Documentation

## Overview

This is a **Retrieval-Augmented Generation (RAG) chatbot** designed to answer questions from documents (PDFs, Markdown, Excel) using a local LLM (Ollama). It also includes an **MCP (Model Context Protocol) module** for safe code execution on Excel data.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         RAG CHATBOT SYSTEM                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│   │  INGESTION   │    │   RETRIEVAL  │    │  GENERATION  │                  │
│   │   Pipeline   │───▶│   Pipeline   │───▶│   Pipeline   │                  │
│   └──────────────┘    └──────────────┘    └──────────────┘                  │
│         │                    │                    │                          │
│         ▼                    ▼                    ▼                          │
│   ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│   │  PDF/MD/XLS  │    │ Hybrid Search│    │  Local LLM   │                  │
│   │  Extraction  │    │ BM25+Semantic│    │   (Ollama)   │                  │
│   └──────────────┘    └──────────────┘    └──────────────┘                  │
│                                                                              │
│   ┌──────────────────────────────────────────────────────┐                  │
│   │              MCP CODE EXECUTION MODULE               │                  │
│   │   Excel Analysis → LLM Code Gen → Sandbox Execute    │                  │
│   └──────────────────────────────────────────────────────┘                  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## System Components

### 1. Document Ingestion Pipeline

**Purpose:** Convert documents into searchable chunks with embeddings.

**Flow:**
```
PDF/MD/Excel → Extract Text → Chunk → Embed → Store (JSON + NumPy)
```

**Key Files:**
- `scripts/ingest.py` - Main ingestion script
- `src/pipeline/chunking.py` - PDF extraction, text chunking
- `src/pipeline/embeddings.py` - Embedding model wrapper

**Supported Formats:**
- `.pdf` - PDFs with tables and images
- `.md`, `.txt` - Markdown and text files
- `.xlsx`, `.xls` - Excel files (all sheets)

**Chunking Presets:**
- `generic` - Default for most documents
- `legal` - Legal documents, acts, regulations
- `academic` - Research papers, textbooks
- `technical` - Manuals, technical docs

**Storage:**
- `data/indices/{collection}_chunks.json` - Chunk text + metadata
- `data/indices/{collection}_embeddings.npy` - NumPy embedding vectors

---

### 2. Retrieval Pipeline

**Purpose:** Find relevant chunks for a given query using hybrid search.

**Flow:**
```
Query → Embed Query → BM25 Search + Semantic Search → RRF Fusion → Top-K Results
```

**Search Methods:**
1. **BM25 (Keyword)** - Traditional keyword matching using `rank_bm25`
2. **Semantic (Vector)** - Cosine similarity on embeddings
3. **RRF Fusion** - Reciprocal Rank Fusion to combine scores

**Key Files:**
- `scripts/query.py` - Query interface with SimpleRAG class
- `src/pipeline/bm25_search.py` - BM25 index wrapper
- `src/pipeline/retrieval.py` - Hybrid retrieval logic

**Embedding Model:**
- `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, CPU-friendly)

---

### 3. Generation Pipeline

**Purpose:** Generate answers using retrieved context + LLM.

**Flow:**
```
Query + Retrieved Chunks → Build Prompt → LLM → Answer
```

**Key Files:**
- `src/llm/base.py` - Abstract LLM provider interface
- `src/llm/ollama_provider.py` - Ollama integration
- `src/llm/openai_provider.py` - OpenAI integration
- `src/llm/factory.py` - Provider factory (reads from .env)

**Supported LLM Providers:**
1. **Ollama (Local)** - Default, runs on localhost:11434
   - Models: `mistral:7b`, `llama3.2:3b`, `phi3:mini`
2. **OpenAI (Cloud)** - Optional, requires API key
   - Models: `gpt-3.5-turbo`, `gpt-4`

**Configuration (.env):**
```env
LLM_PROVIDER=local
LOCAL_LLM_URL=http://localhost:11434
LOCAL_LLM_MODEL=mistral:7b
```

---

### 4. MCP Code Execution Module

**Purpose:** Analyze Excel data using LLM-generated Python code with safe execution.

**Flow:**
```
Excel → Load as DataFrame → User Question → LLM Generates Code →
Validate Code (AST) → Execute in Sandbox → Return Results
```

**Key Files:**
- `scripts/excel_analyze.py` - Interactive Excel analyzer
- `src/mcp/code_validator.py` - AST-based code safety validation
- `src/mcp/sandbox_executor.py` - Restricted code execution

**Safety Features:**
- Whitelist-only imports (pandas, numpy, datetime, math)
- Blocked operations: file I/O, network, system calls, eval/exec
- Execution timeout (30 seconds default)
- Restricted builtins

**Approved Libraries:**
```python
APPROVED = {"pandas", "numpy", "datetime", "decimal", "math", "json"}
FORBIDDEN = {"os", "sys", "subprocess", "requests", "socket", "pickle"}
```

---

## Directory Structure

```
chatbot_v1/
├── config/
│   └── mcp/
│       └── approved_libs.yaml      # MCP library whitelist
├── data/
│   ├── raw/                        # PUT YOUR SOURCE FILES HERE
│   ├── indices/                    # Generated chunks & embeddings
│   │   ├── documents_chunks.json
│   │   └── documents_embeddings.npy
│   └── outputs/                    # Excel analysis outputs
├── scripts/
│   ├── ingest.py                   # Document ingestion
│   ├── query.py                    # RAG query interface
│   └── excel_analyze.py            # MCP Excel analyzer
├── src/
│   ├── __init__.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py                 # Abstract LLM interface
│   │   ├── factory.py              # Provider factory
│   │   ├── ollama_provider.py      # Ollama integration
│   │   └── openai_provider.py      # OpenAI integration
│   ├── mcp/
│   │   ├── __init__.py
│   │   ├── code_validator.py       # AST code validation
│   │   └── sandbox_executor.py     # Safe code execution
│   └── pipeline/
│       ├── __init__.py
│       ├── chunking.py             # PDF extraction & chunking
│       ├── embeddings.py           # Embedding model wrapper
│       ├── bm25_search.py          # BM25 keyword search
│       └── retrieval.py            # Hybrid retrieval
├── tests/                          # Unit tests
├── .env                            # Configuration (gitignored)
├── .env.example                    # Example configuration
├── requirements.txt                # Python dependencies
├── QUICKSTART.md                   # Quick start guide
├── PROGRESS.md                     # Development progress
└── ARCHITECTURE.md                 # This file
```

---

## Data Flow Diagrams

### Ingestion Flow
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   PDF/MD/   │     │   Extract   │     │    Chunk    │     │   Create    │
│   Excel     │────▶│    Text     │────▶│   (800chr)  │────▶│  Embeddings │
│   Files     │     │             │     │             │     │   (384dim)  │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                                                                    │
                                                                    ▼
                                              ┌─────────────────────────────┐
                                              │  Save to data/indices/      │
                                              │  - chunks.json              │
                                              │  - embeddings.npy           │
                                              └─────────────────────────────┘
```

### Query Flow
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│    User     │     │   Embed     │     │   Hybrid    │     │    Build    │
│   Query     │────▶│   Query     │────▶│   Search    │────▶│   Context   │
│             │     │             │     │ BM25+Cosine │     │             │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                                                                    │
                                                                    ▼
┌─────────────┐     ┌─────────────┐                    ┌─────────────────┐
│   Return    │     │     LLM     │◀───────────────────│  Prompt with    │
│   Answer    │◀────│   Generate  │                    │  Context+Query  │
│             │     │             │                    │                 │
└─────────────┘     └─────────────┘                    └─────────────────┘
```

### MCP Excel Analysis Flow
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Excel     │     │  Load as    │     │    User     │     │    LLM      │
│   File      │────▶│  DataFrame  │────▶│  Question   │────▶│ Generates   │
│             │     │    (df)     │     │             │     │   Code      │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                                                                    │
                                                                    ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Return    │     │   Execute   │     │  Validate   │◀────│  Extract    │
│   Result    │◀────│  in Sandbox │◀────│  (AST Check)│     │  Code Block │
│             │     │             │     │             │     │             │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
```

---

## Usage Commands

### 1. Ingest Documents
```bash
# Single file
python scripts/ingest.py --file "document.pdf"

# Folder with multiple files
python scripts/ingest.py --folder "data/raw/" --collection my_docs

# With preset
python scripts/ingest.py --file "paper.pdf" --preset academic
```

### 2. Query Documents
```bash
# Interactive mode
python scripts/query.py --interactive

# Single question
python scripts/query.py "What is linear programming?"

# Specific collection
python scripts/query.py --interactive --collection my_docs
```

### 3. Excel Analysis (MCP)
```bash
# Interactive analysis
python scripts/excel_analyze.py "data.xlsx" --interactive

# Single question
python scripts/excel_analyze.py "data.xlsx" --question "What is the total sales?"
```

---

## Current Configuration

### LLM Settings (.env)
```env
LLM_PROVIDER=local
LOCAL_LLM_URL=http://localhost:11434
LOCAL_LLM_MODEL=mistral:7b
```

### Embedding Settings
- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: 384
- Device: CPU

### Chunking Settings
- Chunk size: 800 characters
- Chunk overlap: 100 characters
- Strategy: Recursive

---

## Current Limitations

1. **CPU-only Embedding** - Slower for large documents
2. **No Persistent Vector DB** - Uses file-based storage (JSON + NumPy)
3. **Single Collection Query** - Can't search across multiple collections at once
4. **No Conversation Memory** - Each query is independent
5. **No Streaming Responses** - Waits for full LLM response
6. **No Re-ranking** - Uses simple RRF fusion

---

## Potential Improvements

### Short-term
- [ ] Add Qdrant/ChromaDB for persistent vector storage
- [ ] Implement streaming LLM responses
- [ ] Add conversation memory/context
- [ ] Cross-collection search

### Medium-term
- [ ] GPU acceleration for embeddings
- [ ] Re-ranking with cross-encoder
- [ ] RAPTOR hierarchical indexing
- [ ] FastAPI web interface

### Long-term
- [ ] Multi-modal support (images in PDFs)
- [ ] Agent-based query decomposition
- [ ] Fine-tuned embedding models
- [ ] Evaluation metrics dashboard

---

## Dependencies

### Core
- `fastapi`, `uvicorn` - API framework
- `pydantic` - Data validation
- `python-dotenv` - Environment config

### Document Processing
- `pypdf2`, `pdfplumber` - PDF extraction
- `pandas`, `openpyxl` - Excel/CSV handling

### ML/Embeddings
- `sentence-transformers` - Embedding models
- `torch` - PyTorch backend
- `numpy` - Numerical operations

### Search
- `rank-bm25` - BM25 keyword search

### LLM
- `httpx` - Ollama API client
- `openai` - OpenAI API client

---

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Test LLM provider
python -m src.llm.factory

# Test specific module
python -m pytest tests/test_llm_provider.py -v
```

---

## Quick Reference

| Task | Command |
|------|---------|
| Ingest PDF | `python scripts/ingest.py --file doc.pdf` |
| Ingest folder | `python scripts/ingest.py --folder data/raw/` |
| Query (interactive) | `python scripts/query.py --interactive` |
| Query (single) | `python scripts/query.py "question"` |
| Excel analyze | `python scripts/excel_analyze.py data.xlsx -i` |
| Check Ollama | `ollama list` |
| Start Ollama | `ollama serve` |
| Pull model | `ollama pull mistral:7b` |

---

*Last Updated: December 2024*
*Version: 1.0*
