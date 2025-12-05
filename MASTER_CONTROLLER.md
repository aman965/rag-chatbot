# 🎯 RAG SYSTEM MASTER CONTROLLER
## Indian CA/Tax Domain - Development Tracker

**Project**: Enterprise RAG for Indian Chartered Accountants  
**Started**: November 2024  
**Last Updated**: 2024-11-28T08:30:00Z  
**Current Phase**: Phase 1 - Foundation  
**Overall Progress**: ░░░░░░░░░░ 0%

---

## 📋 QUICK STATUS

| Component | Status | Last Run | Notes |
|-----------|--------|----------|-------|
| Document Processing | ⬜ NOT STARTED | - | PDF 1 |
| Embeddings & Vector DB | ⬜ NOT STARTED | - | PDF 2 |
| Hierarchical Indexing | ⬜ NOT STARTED | - | PDF 3 |
| Hybrid Search | ⬜ NOT STARTED | - | PDF 4 |
| Branch-and-Bound | ⬜ NOT STARTED | - | PDF 5 |
| Query & Generation | ⬜ NOT STARTED | - | PDF 6 |
| Client Data Fusion | ⬜ NOT STARTED | - | PDF 7 |
| API & Deployment | ⬜ NOT STARTED | - | PDF 8 |
| **MCP & Local Execution** | ⬜ NOT STARTED | - | **PDF 9 (NEW)** |

**Status Legend**: ⬜ Not Started | 🔄 In Progress | ✅ Done | ⚠️ Blocked | 🔧 Needs Fix

---

## 🚀 EXECUTION PLAN

### PHASE 1: FOUNDATION (Current)

Execute tasks in this order. Each task references specific PDF sections.

#### BLOCK 1: Data Preparation
```
PRIORITY: HIGHEST
ESTIMATED TIME: 2-3 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 1.1 | Setup project structure | PDF 8, Sec 2.5 | ⬜ TODO | - |
| 1.2 | Install dependencies | PDF 8, Sec 3.2 | ⬜ TODO | - |
| 1.3 | Configure environment | PDF 8, Sec 3.3 | ⬜ TODO | - |
| 1.4 | Place source PDFs in data/raw/ | PDF 1, Sec 1 | ⬜ TODO | - |
| 1.5 | Test PDF text extraction | PDF 1, Sec 2 | ⬜ TODO | logs/block1_extraction.txt |

**Claude Code Instructions for Block 1:**
```
READ: PDF 8, Section 2.5 (Project Structure)
THEN: Create directory structure as specified
THEN: READ PDF 8, Section 3.2 (Docker Compose)
THEN: Create docker-compose.yml
THEN: READ PDF 8, Section 3.3 (Environment)
THEN: Create .env.example file
LOG TO: logs/block1_setup.txt
```

---

#### BLOCK 2: Document Processing (PDF 1)
```
PRIORITY: HIGH
DEPENDS ON: Block 1
ESTIMATED TIME: 3-4 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 2.1 | Implement PDF text extraction | PDF 1, Sec 2.1 | ⬜ TODO | logs/block2_extraction.txt |
| 2.2 | Implement structure detection | PDF 1, Sec 2.2 | ⬜ TODO | logs/block2_structure.txt |
| 2.3 | Implement legal chunking | PDF 1, Sec 3 | ⬜ TODO | logs/block2_chunking.txt |
| 2.4 | Implement table extraction | PDF 1, Sec 4 | ⬜ TODO | logs/block2_tables.txt |
| 2.5 | Test with Income Tax Act sample | PDF 1 | ⬜ TODO | logs/block2_test.txt |
| 2.6 | Generate chunks.json output | PDF 1, Sec 5 | ⬜ TODO | logs/block2_output.txt |

**Claude Code Instructions for Block 2:**
```
READ: PDF 1 completely before starting
IMPLEMENT: src/pipeline/chunking.py
  - extract_text_from_pdf()
  - detect_structure()
  - chunk_legal_document()
  - extract_tables()
TEST: With sample Income Tax Act sections
OUTPUT: data/processed/{doc_name}/chunks.json
LOG EACH STEP TO: logs/block2_*.txt
```

**Expected Output Format (chunks.json):**
```json
{
  "document": "income_tax_act",
  "processed_at": "2024-11-28T10:00:00Z",
  "chunks": [
    {
      "chunk_id": "ita-sec54-001",
      "text": "Section 54(1) - For the purposes of...",
      "metadata": {
        "section": "54",
        "subsection": "1",
        "act": "Income Tax Act, 1961",
        "chapter": "IV",
        "type": "provision"
      },
      "parent_id": null,
      "children": ["ita-sec54-001a", "ita-sec54-001b"]
    }
  ],
  "stats": {
    "total_chunks": 150,
    "avg_chunk_size": 450,
    "sections_found": 25
  }
}
```

---

#### BLOCK 3: Embeddings & Vector Storage (PDF 2)
```
PRIORITY: HIGH
DEPENDS ON: Block 2
ESTIMATED TIME: 2-3 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 3.1 | Setup Qdrant (local/Docker) | PDF 2, Sec 2 | ⬜ TODO | logs/block3_qdrant.txt |
| 3.2 | Implement embedding generation | PDF 2, Sec 3 | ⬜ TODO | logs/block3_embed.txt |
| 3.3 | Implement batch embedding | PDF 2, Sec 3.3 | ⬜ TODO | logs/block3_batch.txt |
| 3.4 | Store embeddings in Qdrant | PDF 2, Sec 4 | ⬜ TODO | logs/block3_store.txt |
| 3.5 | Test similarity search | PDF 2, Sec 5 | ⬜ TODO | logs/block3_search.txt |

**Claude Code Instructions for Block 3:**
```
READ: PDF 2 completely
SETUP: Qdrant via Docker (see PDF 8, Sec 3.2)
IMPLEMENT: src/pipeline/embeddings.py
  - load_embedding_model()
  - generate_embedding()
  - batch_embed_chunks()
  - store_in_qdrant()
  - search_similar()
TEST: Embed 10 chunks, search for "Section 54 exemption"
LOG TO: logs/block3_*.txt
```

---

#### BLOCK 4: Hierarchical Indexing (PDF 3)
```
PRIORITY: HIGH
DEPENDS ON: Block 3
ESTIMATED TIME: 3-4 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 4.1 | Build parent-child relationships | PDF 3, Sec 2 | ⬜ TODO | logs/block4_hierarchy.txt |
| 4.2 | Implement summary generation | PDF 3, Sec 3 | ⬜ TODO | logs/block4_summary.txt |
| 4.3 | Create hierarchical tree | PDF 3, Sec 4 | ⬜ TODO | logs/block4_tree.txt |
| 4.4 | Embed summaries | PDF 3, Sec 5 | ⬜ TODO | logs/block4_embed.txt |
| 4.5 | Test multi-level retrieval | PDF 3, Sec 6 | ⬜ TODO | logs/block4_retrieval.txt |

**Claude Code Instructions for Block 4:**
```
READ: PDF 3 completely
IMPLEMENT: src/pipeline/hierarchy.py
  - build_hierarchy_from_chunks()
  - generate_node_summary()
  - create_tree_structure()
  - embed_all_levels()
OUTPUT: data/processed/{doc_name}/hierarchy.json
LOG TO: logs/block4_*.txt
```

---

#### BLOCK 5: BM25 Index (PDF 4 - Part 1)
```
PRIORITY: MEDIUM
DEPENDS ON: Block 2
ESTIMATED TIME: 1-2 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 5.1 | Implement BM25 indexing | PDF 4, Sec 2 | ⬜ TODO | logs/block5_bm25.txt |
| 5.2 | Test keyword search | PDF 4, Sec 2.3 | ⬜ TODO | logs/block5_search.txt |
| 5.3 | Save/load BM25 index | PDF 4, Sec 2.4 | ⬜ TODO | logs/block5_persist.txt |

**Claude Code Instructions for Block 5:**
```
READ: PDF 4, Sections 1-2
IMPLEMENT: src/pipeline/bm25_search.py
  - build_bm25_index()
  - search_bm25()
  - save_index() / load_index()
OUTPUT: data/indices/bm25_index.pkl
LOG TO: logs/block5_*.txt
```

---

#### BLOCK 6: Hybrid Search & Re-ranking (PDF 4 - Part 2)
```
PRIORITY: MEDIUM
DEPENDS ON: Block 3, Block 5
ESTIMATED TIME: 2-3 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 6.1 | Implement RRF fusion | PDF 4, Sec 3 | ⬜ TODO | logs/block6_fusion.txt |
| 6.2 | Implement cross-encoder reranking | PDF 4, Sec 4 | ⬜ TODO | logs/block6_rerank.txt |
| 6.3 | Test hybrid search pipeline | PDF 4, Sec 5 | ⬜ TODO | logs/block6_test.txt |

**Claude Code Instructions for Block 6:**
```
READ: PDF 4, Sections 3-5
IMPLEMENT: src/pipeline/retrieval.py
  - rrf_fusion()
  - cross_encoder_rerank()
  - hybrid_search()
TEST: "What is Section 54?" should return relevant chunks
LOG TO: logs/block6_*.txt
```

---

#### BLOCK 7: Branch-and-Bound Multi-Solution (PDF 5)
```
PRIORITY: MEDIUM
DEPENDS ON: Block 6
ESTIMATED TIME: 3-4 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 7.1 | Implement ambiguity detection | PDF 5, Sec 2 | ⬜ TODO | logs/block7_ambiguity.txt |
| 7.2 | Implement branch-and-bound | PDF 5, Sec 3 | ⬜ TODO | logs/block7_bnb.txt |
| 7.3 | Implement confidence scoring | PDF 5, Sec 4 | ⬜ TODO | logs/block7_confidence.txt |
| 7.4 | Test multi-solution retrieval | PDF 5, Sec 5 | ⬜ TODO | logs/block7_test.txt |

**Claude Code Instructions for Block 7:**
```
READ: PDF 5 completely
IMPLEMENT: src/pipeline/branch_bound.py
  - detect_ambiguity()
  - branch_and_bound_search()
  - score_confidence()
  - format_alternatives()
TEST: Ambiguous query should return multiple interpretations
LOG TO: logs/block7_*.txt
```

---

#### BLOCK 8: Query Processing & Generation (PDF 6)
```
PRIORITY: HIGH
DEPENDS ON: Block 7
ESTIMATED TIME: 3-4 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 8.1 | Implement query classification | PDF 6, Sec 1 | ⬜ TODO | logs/block8_classify.txt |
| 8.2 | Implement context assembly | PDF 6, Sec 2 | ⬜ TODO | logs/block8_context.txt |
| 8.3 | Create prompt templates | PDF 6, Sec 3 | ⬜ TODO | logs/block8_prompts.txt |
| 8.4 | Implement LLM generation | PDF 6, Sec 4 | ⬜ TODO | logs/block8_generate.txt |
| 8.5 | Implement citation verification | PDF 6, Sec 5 | ⬜ TODO | logs/block8_citations.txt |
| 8.6 | Test end-to-end query | PDF 6, Sec 7 | ⬜ TODO | logs/block8_e2e.txt |

**Claude Code Instructions for Block 8:**
```
READ: PDF 6 completely
IMPLEMENT: src/pipeline/generation.py
  - classify_query()
  - assemble_context()
  - build_prompt()
  - generate_response()
  - verify_citations()
CREATE: config/prompts/system_prompt.txt
TEST: Full query-to-answer pipeline
LOG TO: logs/block8_*.txt
```

---

#### BLOCK 9: Instrumentation Framework (PDF 7)
```
PRIORITY: MEDIUM
DEPENDS ON: Block 1
ESTIMATED TIME: 1-2 days
CAN RUN IN PARALLEL with other blocks
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 9.1 | Implement InstrumentationManager | PDF 7, Sec 4.3 | ⬜ TODO | logs/block9_instr.txt |
| 9.2 | Add timing to all pipeline stages | PDF 7, Sec 4.4 | ⬜ TODO | logs/block9_timing.txt |
| 9.3 | Test ON/OFF toggle | PDF 7, Sec 4.6 | ⬜ TODO | logs/block9_toggle.txt |

**Claude Code Instructions for Block 9:**
```
READ: PDF 7, Section 4
IMPLEMENT: src/instrumentation/metrics.py
  - InstrumentationManager class
  - start_request(), start_stage(), end_stage(), end_request()
INTEGRATE: Add to all pipeline modules
OUTPUT: logs/metrics/*.json
```

---

#### BLOCK 10: API Layer (PDF 8)
```
PRIORITY: HIGH
DEPENDS ON: Block 8
ESTIMATED TIME: 2-3 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 10.1 | Create FastAPI app structure | PDF 8, Sec 2.5 | ⬜ TODO | logs/block10_api.txt |
| 10.2 | Implement /query endpoint | PDF 8, Sec 2.2 | ⬜ TODO | logs/block10_query.txt |
| 10.3 | Implement /upload endpoints | PDF 8, Sec 2.3 | ⬜ TODO | logs/block10_upload.txt |
| 10.4 | Implement /feedback endpoint | PDF 8, Sec 2.4 | ⬜ TODO | logs/block10_feedback.txt |
| 10.5 | Add authentication | PDF 8, Sec 3.3 | ⬜ TODO | logs/block10_auth.txt |
| 10.6 | Test all endpoints | PDF 8 | ⬜ TODO | logs/block10_test.txt |

**Claude Code Instructions for Block 10:**
```
READ: PDF 8, Section 2
IMPLEMENT: 
  - src/api/main.py
  - src/api/routes/query.py
  - src/api/routes/upload.py
  - src/api/schemas/*.py
TEST: curl commands for each endpoint
LOG TO: logs/block10_*.txt
```

---

#### BLOCK 11: Excel Processing (PDF 7)
```
PRIORITY: LOW (for Phase 1)
DEPENDS ON: Block 10
ESTIMATED TIME: 2-3 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 11.1 | Implement Excel schema detection | PDF 7, Sec 2.1 | ⬜ TODO | logs/block11_schema.txt |
| 11.2 | Implement computation templates | PDF 7, Sec 2.2 | ⬜ TODO | logs/block11_compute.txt |
| 11.3 | Integrate with query pipeline | PDF 7, Sec 2.3 | ⬜ TODO | logs/block11_integrate.txt |

---

#### BLOCK 12: Monitoring & Evaluation (PDF 8)
```
PRIORITY: MEDIUM
DEPENDS ON: Block 10
ESTIMATED TIME: 2-3 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 12.1 | Setup Prometheus metrics | PDF 8, Sec 4.3 | ⬜ TODO | logs/block12_prom.txt |
| 12.2 | Create test set (20 questions) | PDF 8, Sec 5.2 | ⬜ TODO | logs/block12_testset.txt |
| 12.3 | Implement evaluation script | PDF 8, Sec 5.3 | ⬜ TODO | logs/block12_eval.txt |

---

#### BLOCK 13: MCP & Local Execution (PDF 9) ⭐ NEW
```
PRIORITY: HIGH (for SaaS chatbot)
DEPENDS ON: Block 8, Block 10
ESTIMATED TIME: 3-4 days
```

| Task ID | Task | PDF Reference | Status | Log File |
|---------|------|---------------|--------|----------|
| 13.1 | Create MCP config structure | PDF 9, Sec 1.3 | ⬜ TODO | logs/block13_config.txt |
| 13.2 | Create system prompt template | PDF 9, Sec 2 | ⬜ TODO | logs/block13_prompt.txt |
| 13.3 | Define approved libraries YAML | PDF 9, Sec 3.2 | ⬜ TODO | logs/block13_libs.txt |
| 13.4 | Create input/output schemas | PDF 9, Sec 4 | ⬜ TODO | logs/block13_schemas.txt |
| 13.5 | Implement code validator | PDF 9, Sec 6.1 | ⬜ TODO | logs/block13_validator.txt |
| 13.6 | Implement sandbox executor | PDF 9, Sec 6.2 | ⬜ TODO | logs/block13_sandbox.txt |
| 13.7 | Implement conversation manager | PDF 9, Sec 5 | ⬜ TODO | logs/block13_convo.txt |
| 13.8 | Implement context assembler | PDF 9, Sec 5.2 | ⬜ TODO | logs/block13_context.txt |
| 13.9 | Test MCP flow end-to-end | PDF 9, Sec 7 | ⬜ TODO | logs/block13_test.txt |

**Claude Code Instructions for Block 13:**
```
READ: PDF 9 completely - MCP & Local Execution Framework
CREATE: config/mcp/ directory structure
  - system_prompt.txt (chatbot role)
  - approved_libs.yaml (library whitelist)
  - schemas.yaml (input/output Excel schemas)
IMPLEMENT: src/mcp/
  - code_validator.py (validates LLM-generated code)
  - sandbox_executor.py (safe code execution)
  - conversation_manager.py (chat & detailed records)
  - context_assembler.py (builds MCP context)
TEST: Full flow - query with Excel upload, code generation, execution
LOG TO: logs/block13_*.txt
```

**Key Concept - MCP Pattern:**
```
User Query → Context Assembly → LLM Decision
                                    ↓
                    [Direct Answer] OR [Generate Python Code]
                                              ↓
                                    Code Validation → Sandbox Execution
                                              ↓
                              Results + Explanation → User Response
```

---

## 📝 EXECUTION LOG

### Session History

| Date | Session | Blocks Worked | Notes |
|------|---------|---------------|-------|
| 2024-11-28 | Initial | Setup | Created master controller, all 8 PDFs complete |

### Detailed Log

```
=== SESSION: 2024-11-28 ===
[08:30] Master controller created
[08:30] All 8 technical PDFs generated
[08:30] Ready to begin Block 1: Setup

NEXT ACTION: Execute Block 1 - Project Setup
```

---

## 🔮 DEFERRED FEATURES (Phase 2+)

These items are **intentionally NOT included** in Phase 1 to reduce complexity:

### Deferred to Phase 2

| Feature | Reason | Dependency | Est. Effort |
|---------|--------|------------|-------------|
| Fine-tuned Embeddings | Need usage data first | Phase 1 complete | 2 weeks |
| Knowledge Graph (GraphRAG) | Adds complexity | Phase 1 stable | 3 weeks |
| Agent Workflows | Multi-step complex | Core RAG working | 2 weeks |
| Client Vault (Permanent) | Needs auth system | API complete | 2 weeks |
| Hindi Language Support | Multilingual embeddings | Core working | 1 week |
| Voice Input | Nice-to-have | UI complete | 1 week |
| Mobile App | Secondary platform | Web complete | 4 weeks |

### Explicitly Out of Scope (Phase 1)

- [ ] Multi-tenant architecture
- [ ] SSO / OAuth integration
- [ ] Real-time collaboration
- [ ] Document version control
- [ ] Automated knowledge base updates
- [ ] Custom model fine-tuning
- [ ] Advanced analytics dashboard
- [ ] Billing/subscription system

### Technical Debt to Address Later

- [ ] Optimize embedding batch size for GPU
- [ ] Implement caching layer (Redis)
- [ ] Add circuit breaker for LLM calls
- [ ] Implement retry logic with exponential backoff
- [ ] Add request queuing for high load

---

## 📊 METRICS & TARGETS

### Phase 1 Success Criteria

| Metric | Target | Current | Status |
|--------|--------|---------|--------|
| Retrieval Recall@5 | > 80% | - | ⬜ |
| Answer Accuracy | > 85% | - | ⬜ |
| Citation Accuracy | > 95% | - | ⬜ |
| p50 Latency | < 2s | - | ⬜ |
| p99 Latency | < 5s | - | ⬜ |
| Test Questions Passing | > 80/100 | - | ⬜ |

---

## 🔧 CONFIGURATION

### Current Environment

```yaml
LLM_PROVIDER: openai  # or ollama for local
EMBEDDING_MODEL: sentence-transformers/all-mpnet-base-v2
VECTOR_DB: qdrant
INSTRUMENTATION: enabled
LOG_LEVEL: DEBUG
```

### File Locations

```
PROJECT_ROOT/
├── data/
│   ├── raw/                 # Source PDFs
│   ├── processed/           # Chunks, hierarchies
│   └── indices/             # Vector and BM25 indices
├── logs/
│   ├── block*_*.txt         # Development logs
│   └── metrics/             # Instrumentation output
├── src/
│   ├── api/                 # FastAPI
│   ├── pipeline/            # Core RAG
│   └── instrumentation/     # Metrics
├── tests/
│   └── test_cases.json      # Evaluation set
└── config/
    └── prompts/             # Prompt templates
```

---

## 📞 QUICK REFERENCE

### How to Resume Work

1. Read this file's **QUICK STATUS** section
2. Find the first ⬜ TODO task
3. Read the **Claude Code Instructions** for that block
4. Check the referenced PDF sections
5. Implement and log to specified file
6. Update status in this file

### How to Update This File

After completing a task:
1. Change status: ⬜ TODO → ✅ DONE
2. Add timestamp to log file column
3. Update the **Execution Log** section
4. Update **Overall Progress** percentage

### Log File Format

Each log file should follow this format:
```
=== BLOCK X: [NAME] ===
Started: [TIMESTAMP]
PDF Reference: [PDF NUMBER, SECTIONS]

--- STEP X.Y: [TASK NAME] ---
[TIMESTAMP] Starting...
[TIMESTAMP] [Details of what was done]
[TIMESTAMP] Output: [file path or result summary]
[TIMESTAMP] Status: SUCCESS/FAILED
[TIMESTAMP] Notes: [any observations]

--- STEP X.Y COMPLETE ---
Duration: [time taken]
```

---

## 🎯 NEXT ACTION

```
╔════════════════════════════════════════════════════════════════╗
║  NEXT: Execute BLOCK 1 - Project Setup                         ║
║                                                                 ║
║  1. READ: PDF 8, Section 2.5 (Project Structure)               ║
║  2. CREATE: Directory structure                                 ║
║  3. CREATE: docker-compose.yml                                  ║
║  4. CREATE: .env.example                                        ║
║  5. LOG TO: logs/block1_setup.txt                              ║
║  6. UPDATE: This file with ✅ status                           ║
╚════════════════════════════════════════════════════════════════╝
```

---

*Last Updated: 2024-11-28T08:30:00Z by Claude*
*Document Version: 1.0*
