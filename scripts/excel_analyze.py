"""
Excel Analysis with MCP (Model Context Protocol)

This script enables:
1. Load Excel files into DataFrame
2. Ask natural language questions
3. LLM generates Python code
4. Code executes safely in sandbox
5. Returns results

Usage:
    python scripts/excel_analyze.py "path/to/file.xlsx"
    python scripts/excel_analyze.py "path/to/file.xlsx" --interactive
"""

import argparse
import sys
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables
load_dotenv(project_root / ".env")

from src.llm import get_llm_provider
from src.mcp.sandbox_executor import SandboxExecutor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ExcelAnalyzer:
    """Interactive Excel analysis using LLM-generated code"""

    SYSTEM_PROMPT = """You are a data analysis assistant. You help users analyze Excel/DataFrame data using Python.

IMPORTANT RULES:
1. Write ONLY Python code - no explanations before or after
2. The DataFrame is already loaded as `df` - DO NOT load it again
3. Use pandas and numpy for analysis
4. Store your final result in a variable called `result`
5. For numerical answers, result should be the number
6. For table results, result should be the DataFrame
7. Keep code simple and focused

Available in sandbox:
- df: The loaded DataFrame
- pd: pandas
- np: numpy
- datetime, math, json

Example response format:
```python
result = df['column'].sum()
```

Or for filtering:
```python
result = df[df['Sales'] > 1000]
```
"""

    def __init__(self, excel_path: str):
        self.excel_path = Path(excel_path)
        self.df = None
        self.llm = None
        self.executor = SandboxExecutor(timeout_seconds=30)
        self.schema_info = ""

    def load(self):
        """Load Excel file and initialize LLM"""
        # Load Excel
        if not self.excel_path.exists():
            raise FileNotFoundError(f"File not found: {self.excel_path}")

        logger.info(f"Loading Excel: {self.excel_path.name}")

        if self.excel_path.suffix.lower() in [".xlsx", ".xls"]:
            self.df = pd.read_excel(self.excel_path)
        elif self.excel_path.suffix.lower() == ".csv":
            self.df = pd.read_csv(self.excel_path)
        else:
            raise ValueError(f"Unsupported format: {self.excel_path.suffix}")

        logger.info(f"  Loaded {len(self.df)} rows, {len(self.df.columns)} columns")

        # Build schema info for LLM
        self.schema_info = self._build_schema_info()

        # Load LLM
        try:
            self.llm = get_llm_provider()
            logger.info(f"LLM: {self.llm.provider_name} / {self.llm.model_name}")
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            raise

    def _build_schema_info(self) -> str:
        """Build schema information for LLM context"""
        info = []
        info.append(f"DataFrame Shape: {self.df.shape[0]} rows x {self.df.shape[1]} columns")
        info.append("\nColumns:")
        for col in self.df.columns:
            dtype = self.df[col].dtype
            sample = self.df[col].dropna().head(3).tolist()
            info.append(f"  - {col}: {dtype} (sample: {sample})")

        info.append(f"\nFirst 3 rows:\n{self.df.head(3).to_string()}")

        return "\n".join(info)

    def analyze(self, question: str) -> dict:
        """
        Analyze data based on natural language question.

        Returns:
            Dict with 'answer', 'code', 'success', 'error'
        """
        # Build prompt with schema context
        prompt = f"""{self.SYSTEM_PROMPT}

DATA SCHEMA:
{self.schema_info}

USER QUESTION: {question}

Write Python code to answer this question. Remember:
- DataFrame is already loaded as `df`
- Store final result in `result` variable
- Write ONLY the code, no explanations

```python
"""

        # Get code from LLM
        try:
            response = self.llm.generate(prompt)
            code = self._extract_code(response.content)
        except Exception as e:
            return {
                "success": False,
                "error": f"LLM generation failed: {e}",
                "code": None,
                "answer": None
            }

        if not code:
            return {
                "success": False,
                "error": "No valid code generated",
                "code": response.content,
                "answer": None
            }

        # Execute in sandbox
        exec_result = self.executor.execute(
            code,
            dataframe=self.df,
            extra_context={"question": question}
        )

        if exec_result.success:
            result_data = exec_result.result_data
            if result_data is None and "result" in exec_result.output:
                # Try to extract from output
                result_data = exec_result.output

            return {
                "success": True,
                "answer": result_data,
                "answer_type": exec_result.result_type,
                "code": code,
                "output": exec_result.output,
                "execution_time_ms": exec_result.execution_time_ms
            }
        else:
            return {
                "success": False,
                "error": exec_result.error,
                "code": code,
                "answer": None
            }

    def _extract_code(self, text: str) -> str:
        """Extract Python code from LLM response"""
        import re

        # Try to find code block
        pattern = r"```(?:python)?\s*\n?(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[0].strip()

        # If no code block, check if entire response is code
        lines = text.strip().split("\n")
        code_lines = []
        for line in lines:
            # Skip explanation lines
            if line.strip() and not line.startswith("#") and "=" in line or line.strip().startswith("result") or line.strip().startswith("df"):
                code_lines.append(line)

        if code_lines:
            return "\n".join(code_lines)

        return text.strip()


def main():
    parser = argparse.ArgumentParser(description="Excel Analysis with LLM")
    parser.add_argument("file", help="Excel or CSV file to analyze")
    parser.add_argument("--question", "-q", help="Single question to ask")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    # Initialize analyzer
    analyzer = ExcelAnalyzer(args.file)

    try:
        analyzer.load()
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("EXCEL ANALYZER - MCP Code Execution")
    print("=" * 60)
    print(f"File: {analyzer.excel_path.name}")
    print(f"Shape: {analyzer.df.shape[0]} rows x {analyzer.df.shape[1]} columns")
    print(f"Columns: {', '.join(analyzer.df.columns[:5])}{'...' if len(analyzer.df.columns) > 5 else ''}")
    print("=" * 60)

    if args.question:
        # Single question mode
        print(f"\nQuestion: {args.question}\n")
        result = analyzer.analyze(args.question)

        if result["success"]:
            print("Generated Code:")
            print("-" * 40)
            print(result["code"])
            print("-" * 40)
            print(f"\nAnswer ({result['answer_type']}):")
            print(result["answer"])
            print(f"\n[Execution time: {result['execution_time_ms']:.1f}ms]")
        else:
            print(f"Error: {result['error']}")
            if result["code"]:
                print(f"Generated code:\n{result['code']}")

    elif args.interactive:
        # Interactive mode
        print("\nType your questions about the data. Type 'quit' to exit.")
        print("Type 'schema' to see data structure.\n")

        while True:
            try:
                question = input("You: ").strip()
                if not question:
                    continue
                if question.lower() in ["quit", "exit", "q"]:
                    print("Goodbye!")
                    break
                if question.lower() == "schema":
                    print(f"\n{analyzer.schema_info}\n")
                    continue

                result = analyzer.analyze(question)

                if result["success"]:
                    print(f"\n[Code]:\n{result['code']}\n")
                    print(f"[Answer] ({result['answer_type']}):")
                    if isinstance(result["answer"], pd.DataFrame):
                        print(result["answer"].to_string())
                    else:
                        print(result["answer"])
                    print(f"[Time: {result['execution_time_ms']:.1f}ms]\n")
                else:
                    print(f"\nError: {result['error']}")
                    if result["code"]:
                        print(f"Code attempted:\n{result['code']}\n")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    else:
        parser.error("Either --question or --interactive is required")


if __name__ == "__main__":
    main()
