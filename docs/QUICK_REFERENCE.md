# 🚀 CLAUDE CODE QUICK REFERENCE
## RAG System Development - Session Starter

---

## ⚡ FIRST STEPS EVERY SESSION

```
1. READ: /mnt/user-data/outputs/MASTER_CONTROLLER.md
2. FIND: First ⬜ TODO task
3. READ: Referenced PDF sections
4. IMPLEMENT: Following the Claude Code Instructions
5. LOG: To specified log file
6. UPDATE: MASTER_CONTROLLER.md status
```

---

## 📁 KEY FILE LOCATIONS

| File | Purpose |
|------|---------|
| `MASTER_CONTROLLER.md` | Central tracker - READ FIRST |
| `LOGGING_FRAMEWORK.md` | How to log progress |
| `PDF1-8_*.pdf` | Technical specifications |
| `logs/block*_*.txt` | Development logs |

---

## 📝 LOG FILE FORMAT (Quick)

```
================================================================================
STEP [X.Y]: [TASK NAME]
================================================================================
[TIMESTAMP] STATUS: STARTED
[TIMESTAMP] [What you're doing]
[TIMESTAMP] OUTPUT:
----------------------------------------
[Results here]
----------------------------------------
[TIMESTAMP] STATUS: SUCCESS/FAILED
Duration: [time]
================================================================================
```

---

## ✅ AFTER COMPLETING A TASK

1. **Update log file** with OUTPUT and STATUS
2. **Update MASTER_CONTROLLER.md**:
   - Change `⬜ TODO` → `✅ DONE`
   - Add date to "Last Run" column
   - Update "Overall Progress" percentage
   - Add note to "Execution Log" section

---

## 🎯 CURRENT STATUS

Check MASTER_CONTROLLER.md → "QUICK STATUS" table

---

## 📋 BLOCK DEPENDENCIES

```
Block 1 (Setup) 
    ↓
Block 2 (Document Processing) → Block 5 (BM25)
    ↓                              ↓
Block 3 (Embeddings)          Block 6 (Hybrid Search)
    ↓                              ↓
Block 4 (Hierarchy)      ←─────────┘
    ↓
Block 7 (Branch-and-Bound)
    ↓
Block 8 (Query & Generation)
    ↓
Block 9 (Instrumentation) - Can run parallel
    ↓
Block 10 (API)
    ↓
Block 11 (Excel) & Block 12 (Monitoring)
```

---

## 🔧 COMMON COMMANDS

```bash
# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Run API
uvicorn src.api.main:app --reload

# Run tests
pytest tests/

# Check logs
tail -f logs/block*_*.txt
```

---

## 📖 PDF QUICK INDEX

| PDF | Topic | Key Sections |
|-----|-------|--------------|
| 1 | Document Processing | Chunking, Structure, Tables |
| 2 | Embeddings | Models, Qdrant, Search |
| 3 | Hierarchy | RAPTOR, Summaries, Tree |
| 4 | Hybrid Search | BM25, Vector, RRF, Rerank |
| 5 | Multi-Solution | Ambiguity, B&B, Confidence |
| 6 | Generation | Query, Prompts, Citations |
| 7 | Client Data | Excel, Instrumentation |
| 8 | System | API, Deploy, Monitor, Eval |

---

## ⚠️ REMEMBER

- **Always log** - Every step should have output in log file
- **Test incrementally** - Don't wait for full pipeline
- **Update status** - Keep MASTER_CONTROLLER.md current
- **Note issues** - Record problems in logs for later

---

*Print this or keep it open during development sessions*
