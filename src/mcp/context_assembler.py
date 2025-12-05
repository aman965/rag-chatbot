"""
Context Assembler - Builds LLM prompts with system context and data

Responsible for:
1. Loading system prompt
2. Assembling context from RAG retrieval
3. Including Excel data schema when available
4. Building final prompts for LLM
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, Any
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


@dataclass
class ExcelContext:
    """Context for Excel data analysis"""
    dataframe: pd.DataFrame
    filename: str
    schema: dict = field(default_factory=dict)
    row_count: int = 0
    column_info: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.dataframe is not None:
            self.row_count = len(self.dataframe)
            self.column_info = self._extract_column_info()

    def _extract_column_info(self) -> list[dict]:
        """Extract column information from DataFrame"""
        info = []
        for col in self.dataframe.columns:
            dtype = str(self.dataframe[col].dtype)
            if "int" in dtype or "float" in dtype:
                col_type = "numeric"
            elif "datetime" in dtype:
                col_type = "datetime"
            elif "bool" in dtype:
                col_type = "boolean"
            else:
                col_type = "text"

            info.append({
                "name": str(col),
                "type": col_type,
                "dtype": dtype,
                "null_count": int(self.dataframe[col].isnull().sum()),
                "sample_values": self.dataframe[col].dropna().head(3).tolist()
            })
        return info

    def to_description(self) -> str:
        """Generate human-readable description of Excel data"""
        lines = [
            f"## Excel Data: {self.filename}",
            f"- Rows: {self.row_count}",
            f"- Columns: {len(self.column_info)}",
            "",
            "### Column Details:"
        ]

        for col in self.column_info:
            null_info = f" ({col['null_count']} nulls)" if col['null_count'] > 0 else ""
            samples = ", ".join(str(v) for v in col['sample_values'][:3])
            lines.append(f"- **{col['name']}** ({col['type']}){null_info}: e.g., {samples}")

        return "\n".join(lines)


@dataclass
class AssembledContext:
    """Complete context for LLM prompt"""
    system_prompt: str
    user_query: str
    rag_context: str = ""
    excel_context: str = ""
    conversation_history: str = ""
    additional_instructions: str = ""

    def to_full_prompt(self) -> str:
        """Build complete prompt for LLM"""
        sections = [self.system_prompt]

        if self.rag_context:
            sections.append(f"\n## Retrieved Context\n{self.rag_context}")

        if self.excel_context:
            sections.append(f"\n{self.excel_context}")

        if self.conversation_history:
            sections.append(f"\n## Conversation History\n{self.conversation_history}")

        if self.additional_instructions:
            sections.append(f"\n## Additional Instructions\n{self.additional_instructions}")

        sections.append(f"\n## User Query\n{self.user_query}")

        return "\n".join(sections)


class ContextAssembler:
    """
    Assembles context for LLM prompts.

    Combines:
    - System prompt (chatbot role and instructions)
    - RAG-retrieved context
    - Excel data descriptions
    - Conversation history
    """

    def __init__(
        self,
        system_prompt_path: Optional[str] = None,
        schemas_path: Optional[str] = None
    ):
        """
        Initialize context assembler.

        Args:
            system_prompt_path: Path to system_prompt.txt
            schemas_path: Path to schemas.yaml for Excel validation
        """
        self.system_prompt = self._load_system_prompt(system_prompt_path)
        self.schemas = self._load_schemas(schemas_path)

    def _load_system_prompt(self, path: Optional[str]) -> str:
        """Load system prompt from file"""
        if path:
            prompt_path = Path(path)
        else:
            # Default location
            prompt_path = Path(__file__).parent.parent.parent / "config" / "mcp" / "system_prompt.txt"

        if prompt_path.exists():
            try:
                return prompt_path.read_text(encoding="utf-8")
            except Exception as e:
                logger.warning(f"Failed to load system prompt: {e}")

        # Fallback default prompt
        return """You are a Tax & Financial Chatbot assistant specializing in Indian tax regulations.
Provide accurate, well-cited answers to tax-related questions.
When generating code, use only approved libraries: pandas, numpy, matplotlib."""

    def _load_schemas(self, path: Optional[str]) -> dict:
        """Load Excel schemas from YAML"""
        if path:
            schema_path = Path(path)
        else:
            schema_path = Path(__file__).parent.parent.parent / "config" / "mcp" / "schemas.yaml"

        if schema_path.exists():
            try:
                with open(schema_path, "r") as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning(f"Failed to load schemas: {e}")

        return {}

    def create_excel_context(
        self,
        dataframe: pd.DataFrame,
        filename: str
    ) -> ExcelContext:
        """
        Create Excel context from DataFrame.

        Args:
            dataframe: Pandas DataFrame
            filename: Original filename

        Returns:
            ExcelContext with schema information
        """
        return ExcelContext(
            dataframe=dataframe,
            filename=filename,
            schema=self._detect_schema_match(dataframe)
        )

    def _detect_schema_match(self, df: pd.DataFrame) -> dict:
        """Try to match DataFrame columns to known schemas"""
        if not self.schemas.get("input_schemas"):
            return {}

        columns = set(str(c).lower() for c in df.columns)
        best_match = None
        best_score = 0

        for schema_name, schema in self.schemas["input_schemas"].items():
            schema_cols = set(c["name"].lower() for c in schema.get("columns", []))
            overlap = len(columns & schema_cols)

            if overlap > best_score:
                best_score = overlap
                best_match = schema_name

        if best_match and best_score >= 2:  # At least 2 matching columns
            return {
                "matched_schema": best_match,
                "schema_details": self.schemas["input_schemas"][best_match]
            }

        return {}

    def assemble(
        self,
        query: str,
        rag_results: Optional[list[dict]] = None,
        excel_context: Optional[ExcelContext] = None,
        conversation_history: Optional[list[dict]] = None,
        additional_instructions: Optional[str] = None
    ) -> AssembledContext:
        """
        Assemble complete context for LLM.

        Args:
            query: User's query
            rag_results: Retrieved documents from RAG
            excel_context: Excel data context if available
            conversation_history: Previous turns in conversation
            additional_instructions: Any extra instructions

        Returns:
            AssembledContext ready for LLM
        """
        # Format RAG context
        rag_context = ""
        if rag_results:
            rag_context = self._format_rag_results(rag_results)

        # Format Excel context
        excel_context_str = ""
        if excel_context:
            excel_context_str = excel_context.to_description()

            # Add schema match info if detected
            if excel_context.schema.get("matched_schema"):
                excel_context_str += f"\n\n*Note: This data appears to match the '{excel_context.schema['matched_schema']}' schema.*"

        # Format conversation history
        history_str = ""
        if conversation_history:
            history_str = self._format_conversation_history(conversation_history)

        return AssembledContext(
            system_prompt=self.system_prompt,
            user_query=query,
            rag_context=rag_context,
            excel_context=excel_context_str,
            conversation_history=history_str,
            additional_instructions=additional_instructions or ""
        )

    def _format_rag_results(self, results: list[dict]) -> str:
        """Format RAG retrieval results for context"""
        if not results:
            return ""

        formatted = []
        for i, result in enumerate(results, 1):
            text = result.get("text", result.get("content", ""))
            source = result.get("source", result.get("document", "Unknown"))
            score = result.get("score", result.get("relevance", 0))

            formatted.append(f"[Source {i}: {source} (relevance: {score:.2f})]\n{text}")

        return "\n\n".join(formatted)

    def _format_conversation_history(self, history: list[dict]) -> str:
        """Format conversation history"""
        if not history:
            return ""

        formatted = []
        for turn in history[-5:]:  # Last 5 turns
            role = turn.get("role", "unknown")
            content = turn.get("content", "")

            # Truncate long responses
            if len(content) > 500:
                content = content[:500] + "..."

            formatted.append(f"**{role.title()}**: {content}")

        return "\n\n".join(formatted)

    def assemble_for_code_generation(
        self,
        query: str,
        excel_context: ExcelContext,
        task_description: Optional[str] = None
    ) -> AssembledContext:
        """
        Assemble context specifically for code generation tasks.

        Args:
            query: User's request
            excel_context: Excel data context
            task_description: Optional specific task description

        Returns:
            AssembledContext optimized for code generation
        """
        code_instructions = """
## Code Generation Instructions
Generate Python code to accomplish the user's request. Follow these rules:

1. Use ONLY these libraries: pandas (as pd), numpy (as np), matplotlib.pyplot (as plt)
2. The DataFrame is available as variable `df`
3. Store your final result in a variable called `result`
4. Add comments explaining the logic
5. Handle potential edge cases (empty data, missing values)
6. DO NOT use: os, sys, subprocess, requests, open(), eval(), exec()

Example structure:
```python
import pandas as pd
import numpy as np

# Your code here working with df
# ...

result = your_final_output
```
"""

        additional = code_instructions
        if task_description:
            additional += f"\n## Specific Task\n{task_description}"

        return self.assemble(
            query=query,
            excel_context=excel_context,
            additional_instructions=additional
        )
