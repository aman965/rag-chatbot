# 📋 DEVELOPMENT LOGGING FRAMEWORK
## Stack-Style Logging for RAG System Development

This document describes the logging framework for recording development progress.

---

## 🎯 PURPOSE

1. **Inspect output after every major step** - See what each stage produces
2. **Validate intermediate results** - Catch issues early
3. **Test individual blocks** - Don't wait for full pipeline
4. **Support UI testing** - Review outputs stage by stage

---

## 📁 LOG FILE STRUCTURE

```
logs/
├── block1_setup.txt           # Project setup
├── block2_extraction.txt      # PDF text extraction
├── block2_structure.txt       # Structure detection
├── block2_chunking.txt        # Chunking output
├── block2_tables.txt          # Table extraction
├── block2_test.txt            # Block 2 testing
├── block2_output.txt          # Final chunks.json
├── block3_qdrant.txt          # Qdrant setup
├── block3_embed.txt           # Embedding generation
├── block3_batch.txt           # Batch processing
├── block3_store.txt           # Vector storage
├── block3_search.txt          # Search testing
├── block4_hierarchy.txt       # Hierarchy building
├── block4_summary.txt         # Summary generation
├── block4_tree.txt            # Tree structure
├── block4_embed.txt           # Summary embeddings
├── block4_retrieval.txt       # Multi-level retrieval
├── block5_bm25.txt            # BM25 indexing
├── block5_search.txt          # Keyword search
├── block5_persist.txt         # Index persistence
├── block6_fusion.txt          # RRF fusion
├── block6_rerank.txt          # Re-ranking
├── block6_test.txt            # Hybrid search test
├── block7_ambiguity.txt       # Ambiguity detection
├── block7_bnb.txt             # Branch-and-bound
├── block7_confidence.txt      # Confidence scoring
├── block7_test.txt            # Multi-solution test
├── block8_classify.txt        # Query classification
├── block8_context.txt         # Context assembly
├── block8_prompts.txt         # Prompt templates
├── block8_generate.txt        # LLM generation
├── block8_citations.txt       # Citation verification
├── block8_e2e.txt             # End-to-end test
├── block9_instr.txt           # Instrumentation
├── block9_timing.txt          # Timing integration
├── block9_toggle.txt          # ON/OFF testing
├── block10_api.txt            # API setup
├── block10_query.txt          # Query endpoint
├── block10_upload.txt         # Upload endpoints
├── block10_feedback.txt       # Feedback endpoint
├── block10_auth.txt           # Authentication
├── block10_test.txt           # API testing
├── block11_schema.txt         # Excel schema
├── block11_compute.txt        # Computation
├── block11_integrate.txt      # Integration
├── block12_prom.txt           # Prometheus
├── block12_testset.txt        # Test set creation
├── block12_eval.txt           # Evaluation
└── metrics/                   # Runtime metrics
    └── *.json
```

---

## 📝 LOG FILE FORMAT

### Standard Template

```
================================================================================
BLOCK [X]: [BLOCK NAME]
================================================================================
Started: [YYYY-MM-DD HH:MM:SS]
PDF Reference: PDF [N], Sections [X.Y, X.Z]
Dependencies: Block [N] (must be complete)
================================================================================

================================================================================
STEP [X.Y]: [TASK NAME]
================================================================================
[YYYY-MM-DD HH:MM:SS] STATUS: STARTED
[YYYY-MM-DD HH:MM:SS] Reading PDF reference...
[YYYY-MM-DD HH:MM:SS] Implementation details:
  - Created file: src/pipeline/[filename].py
  - Functions implemented: [list]
  - Lines of code: [N]

[YYYY-MM-DD HH:MM:SS] Testing:
  - Test input: [description]
  - Test command: [command]
  - Expected output: [description]
  - Actual output: [description]
  - Match: YES/NO

[YYYY-MM-DD HH:MM:SS] OUTPUT:
----------------------------------------
[Actual output or summary - can be multiline]
[Include sample data, statistics, etc.]
----------------------------------------

[YYYY-MM-DD HH:MM:SS] STATUS: SUCCESS/FAILED
[YYYY-MM-DD HH:MM:SS] Notes: [Any observations, issues, or follow-ups]

Duration: [X minutes Y seconds]
================================================================================
STEP [X.Y] COMPLETE
================================================================================


================================================================================
STEP [X.Z]: [NEXT TASK NAME]
================================================================================
...

================================================================================
BLOCK [X] SUMMARY
================================================================================
Total Duration: [X hours Y minutes]
Steps Completed: [N/M]
Status: COMPLETE/PARTIAL/FAILED

Files Created:
  - [file1]
  - [file2]

Key Outputs:
  - [output1]: [location]
  - [output2]: [location]

Issues Found:
  - [issue1]: [resolution or TODO]

Next Block: Block [N+1] - [Name]
================================================================================
```

---

## 🐍 PYTHON LOGGING UTILITY

```python
# src/utils/dev_logger.py

import os
from datetime import datetime
from pathlib import Path

class DevLogger:
    """Stack-style development logger for tracking progress."""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.current_file = None
        self.current_block = None
        self.current_step = None
        self.step_start_time = None
    
    def _timestamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def _write(self, content: str):
        if self.current_file:
            with open(self.current_file, "a") as f:
                f.write(content + "\n")
            # Also print to console
            print(content)
    
    def start_block(self, block_num: int, block_name: str, 
                    pdf_ref: str, dependencies: str = "None"):
        """Start logging a new block."""
        self.current_block = block_num
        self.current_file = self.log_dir / f"block{block_num}_{block_name.lower().replace(' ', '_')}.txt"
        
        header = f"""
================================================================================
BLOCK {block_num}: {block_name.upper()}
================================================================================
Started: {self._timestamp()}
PDF Reference: {pdf_ref}
Dependencies: {dependencies}
================================================================================
"""
        self._write(header)
    
    def start_step(self, step_id: str, task_name: str):
        """Start a new step within the current block."""
        self.current_step = step_id
        self.step_start_time = datetime.now()
        
        header = f"""
================================================================================
STEP {step_id}: {task_name}
================================================================================
[{self._timestamp()}] STATUS: STARTED"""
        self._write(header)
    
    def log(self, message: str):
        """Log a message with timestamp."""
        self._write(f"[{self._timestamp()}] {message}")
    
    def log_output(self, output: str, label: str = "OUTPUT"):
        """Log output with formatting."""
        self._write(f"""
[{self._timestamp()}] {label}:
----------------------------------------
{output}
----------------------------------------""")
    
    def log_test(self, test_input: str, expected: str, actual: str):
        """Log test results."""
        match = "YES" if expected.strip() == actual.strip() else "NO"
        self._write(f"""
[{self._timestamp()}] Testing:
  - Test input: {test_input}
  - Expected: {expected}
  - Actual: {actual}
  - Match: {match}""")
    
    def end_step(self, status: str = "SUCCESS", notes: str = ""):
        """End the current step."""
        duration = datetime.now() - self.step_start_time
        self._write(f"""
[{self._timestamp()}] STATUS: {status}
[{self._timestamp()}] Notes: {notes}

Duration: {duration}
================================================================================
STEP {self.current_step} COMPLETE
================================================================================
""")
        self.current_step = None
    
    def end_block(self, steps_completed: str, files_created: list, 
                  key_outputs: dict, issues: list = None, next_block: str = ""):
        """End the current block with summary."""
        issues_text = "\n  - ".join(issues) if issues else "None"
        files_text = "\n  - ".join(files_created)
        outputs_text = "\n  - ".join([f"{k}: {v}" for k, v in key_outputs.items()])
        
        summary = f"""
================================================================================
BLOCK {self.current_block} SUMMARY
================================================================================
Completed: {self._timestamp()}
Steps Completed: {steps_completed}
Status: COMPLETE

Files Created:
  - {files_text}

Key Outputs:
  - {outputs_text}

Issues Found:
  - {issues_text}

Next Block: {next_block}
================================================================================
"""
        self._write(summary)
        self.current_block = None
        self.current_file = None


# Global instance
dev_logger = DevLogger()


# Convenience functions
def start_block(block_num, block_name, pdf_ref, dependencies="None"):
    dev_logger.start_block(block_num, block_name, pdf_ref, dependencies)

def start_step(step_id, task_name):
    dev_logger.start_step(step_id, task_name)

def log(message):
    dev_logger.log(message)

def log_output(output, label="OUTPUT"):
    dev_logger.log_output(output, label)

def log_test(test_input, expected, actual):
    dev_logger.log_test(test_input, expected, actual)

def end_step(status="SUCCESS", notes=""):
    dev_logger.end_step(status, notes)

def end_block(steps_completed, files_created, key_outputs, issues=None, next_block=""):
    dev_logger.end_block(steps_completed, files_created, key_outputs, issues, next_block)
```

---

## 📖 USAGE EXAMPLE

```python
from src.utils.dev_logger import (
    start_block, start_step, log, log_output, 
    log_test, end_step, end_block
)

# Start Block 2: Document Processing
start_block(
    block_num=2, 
    block_name="Document Processing",
    pdf_ref="PDF 1, Sections 1-5",
    dependencies="Block 1 (Setup)"
)

# Step 2.1: PDF Text Extraction
start_step("2.1", "Implement PDF text extraction")

log("Reading PDF 1, Section 2.1...")
log("Creating src/pipeline/chunking.py")
log("Implementing extract_text_from_pdf() function")

# Test the function
test_text = extract_text_from_pdf("data/raw/income_tax_act.pdf")
log_output(test_text[:500] + "...", "EXTRACTED TEXT (first 500 chars)")

log_test(
    test_input="income_tax_act.pdf, page 1",
    expected="Contains 'Income Tax Act'",
    actual="Income Tax Act, 1961" if "Income Tax" in test_text else "Not found"
)

end_step(status="SUCCESS", notes="Text extraction working. Some tables need special handling.")

# Step 2.2: Structure Detection
start_step("2.2", "Implement structure detection")
# ... more implementation ...
end_step(status="SUCCESS")

# End the block
end_block(
    steps_completed="2/6",
    files_created=["src/pipeline/chunking.py", "tests/test_chunking.py"],
    key_outputs={
        "extract_text_from_pdf()": "Working",
        "detect_structure()": "Working"
    },
    issues=["Table extraction needs improvement for complex tables"],
    next_block="Block 2 continues with Step 2.3: Legal Chunking"
)
```

---

## 🔄 INTEGRATION WITH MASTER CONTROLLER

After completing each step/block:

1. **Update log file** - Automatically done by DevLogger
2. **Update MASTER_CONTROLLER.md**:
   - Change ⬜ TODO to ✅ DONE
   - Add timestamp
   - Update progress percentage
   - Add entry to Execution Log

### Auto-Update Script (Optional)

```python
# src/utils/update_master.py

import re
from datetime import datetime

def update_task_status(task_id: str, status: str = "✅ DONE"):
    """Update task status in MASTER_CONTROLLER.md"""
    with open("MASTER_CONTROLLER.md", "r") as f:
        content = f.read()
    
    # Find and replace task status
    pattern = rf"(\| {task_id} \|[^|]+\|[^|]+\|) ⬜ TODO"
    replacement = rf"\1 {status}"
    content = re.sub(pattern, replacement, content)
    
    # Update last modified timestamp
    content = re.sub(
        r"\*\*Last Updated\*\*: [^\n]+",
        f"**Last Updated**: {datetime.now().isoformat()}Z",
        content
    )
    
    with open("MASTER_CONTROLLER.md", "w") as f:
        f.write(content)

def add_to_execution_log(message: str):
    """Add entry to execution log in MASTER_CONTROLLER.md"""
    timestamp = datetime.now().strftime("%H:%M")
    entry = f"[{timestamp}] {message}\n"
    
    with open("MASTER_CONTROLLER.md", "r") as f:
        content = f.read()
    
    # Find the execution log section and append
    marker = "NEXT ACTION:"
    content = content.replace(marker, f"{entry}\n{marker}")
    
    with open("MASTER_CONTROLLER.md", "w") as f:
        f.write(content)
```

---

## ✅ CHECKLIST FOR EACH STEP

Before marking a step as DONE:

- [ ] Code implemented and saved
- [ ] Basic test performed
- [ ] Output logged with log_output()
- [ ] Test results logged with log_test()
- [ ] Notes added for any issues
- [ ] Duration recorded
- [ ] Log file saved and readable

---

*This framework ensures every development step is traceable and testable.*
