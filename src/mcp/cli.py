"""
CLI Interface - Command-line chatbot interface

Provides an interactive command-line interface for:
1. Chat interactions with the RAG pipeline
2. Excel file loading and analysis
3. Code execution and output display
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from .code_validator import CodeValidator
from .sandbox_executor import SandboxExecutor
from .context_assembler import ContextAssembler, ExcelContext
from .conversation_manager import ConversationManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ChatbotCLI:
    """
    Interactive command-line chatbot interface.

    Commands:
    - /load <file>  - Load Excel/CSV file
    - /schema       - Show loaded data schema
    - /execute      - Execute last code block
    - /history      - Show conversation history
    - /clear        - Clear conversation
    - /help         - Show help
    - /quit         - Exit
    """

    def __init__(self, session_id: Optional[str] = None):
        """Initialize CLI with optional session ID"""
        self.validator = CodeValidator()
        self.executor = SandboxExecutor()
        self.assembler = ContextAssembler()
        self.conversation = ConversationManager()

        self.session = self.conversation.get_or_create_session(session_id)
        self.excel_context: Optional[ExcelContext] = None
        self.dataframe: Optional[pd.DataFrame] = None
        self.last_code: Optional[str] = None

        # Try to load LLM provider
        self.llm = None
        try:
            from src.llm import get_llm_provider
            self.llm = get_llm_provider()
            logger.info("LLM provider loaded successfully")
        except Exception as e:
            logger.warning(f"LLM provider not available: {e}")

    def _print_header(self) -> None:
        """Print CLI header"""
        print("\n" + "=" * 60)
        print("  RAG Chatbot - MCP Local Execution Framework")
        print("  Session: " + self.session.session_id)
        print("=" * 60)
        print("\nCommands:")
        print("  /load <file>  - Load Excel/CSV file for analysis")
        print("  /schema       - Show loaded data schema")
        print("  /execute      - Execute last code block")
        print("  /history      - Show conversation history")
        print("  /clear        - Clear conversation")
        print("  /help         - Show this help")
        print("  /quit         - Exit")
        print("\nType your question or command:")
        print("-" * 60)

    def _print_response(self, text: str) -> None:
        """Print formatted response"""
        print("\n" + "-" * 40)
        print("Assistant:")
        print("-" * 40)
        print(text)
        print("-" * 40 + "\n")

    def _handle_load(self, filepath: str) -> None:
        """Handle /load command"""
        path = Path(filepath.strip())

        if not path.exists():
            print(f"Error: File not found: {path}")
            return

        ext = path.suffix.lower()
        if ext not in [".xlsx", ".xls", ".csv"]:
            print(f"Error: Unsupported file type: {ext}")
            print("Supported: .xlsx, .xls, .csv")
            return

        try:
            if ext == ".csv":
                self.dataframe = pd.read_csv(path)
            else:
                self.dataframe = pd.read_excel(path)

            self.excel_context = self.assembler.create_excel_context(
                self.dataframe,
                path.name
            )

            # Update session
            self.conversation.set_excel_context(
                self.session.session_id,
                str(path),
                path.name
            )

            print(f"\nLoaded: {path.name}")
            print(f"  Rows: {len(self.dataframe)}")
            print(f"  Columns: {len(self.dataframe.columns)}")
            print("\nUse /schema to see column details")

        except Exception as e:
            print(f"Error loading file: {e}")

    def _handle_schema(self) -> None:
        """Handle /schema command"""
        if self.excel_context is None:
            print("No data loaded. Use /load <file> first.")
            return

        print(self.excel_context.to_description())

    def _handle_execute(self) -> None:
        """Handle /execute command"""
        if self.last_code is None:
            print("No code to execute. Ask a question that generates code first.")
            return

        print("\nExecuting code...")
        print("-" * 40)
        print(self.last_code)
        print("-" * 40)

        result = self.executor.execute(
            self.last_code,
            dataframe=self.dataframe
        )

        if result.success:
            print("\nExecution successful!")
            if result.output:
                print("\nOutput:")
                print(result.output)
            if result.result_data is not None:
                print(f"\nResult ({result.result_type}):")
                print(result.result_data)
            print(f"\nExecution time: {result.execution_time_ms:.1f}ms")
        else:
            print(f"\nExecution failed: {result.error}")

        if result.warnings:
            print("\nWarnings:")
            for warning in result.warnings:
                print(f"  - {warning}")

    def _handle_history(self) -> None:
        """Handle /history command"""
        history = self.session.get_history()

        if not history:
            print("No conversation history.")
            return

        print("\nConversation History:")
        print("-" * 40)
        for i, msg in enumerate(history, 1):
            role = msg["role"].title()
            content = msg["content"][:200]
            if len(msg["content"]) > 200:
                content += "..."
            print(f"\n[{i}] {role}:")
            print(f"    {content}")
        print("-" * 40)

    def _handle_clear(self) -> None:
        """Handle /clear command"""
        self.session.messages.clear()
        self.excel_context = None
        self.dataframe = None
        self.last_code = None
        print("Conversation cleared.")

    def _handle_help(self) -> None:
        """Handle /help command"""
        self._print_header()

    def _process_query(self, query: str) -> str:
        """Process user query and generate response"""
        # Add to conversation history
        self.conversation.add_user_message(self.session.session_id, query)

        # Assemble context
        history = self.session.get_history(last_n=5)

        context = self.assembler.assemble(
            query=query,
            excel_context=self.excel_context,
            conversation_history=history
        )

        # Generate response
        if self.llm:
            try:
                prompt = context.to_full_prompt()
                response = self.llm.generate(prompt)
            except Exception as e:
                logger.error(f"LLM generation failed: {e}")
                response = self._generate_demo_response(query)
        else:
            response = self._generate_demo_response(query)

        # Extract and store any code blocks
        code_blocks = self.validator.extract_code_blocks(response)
        if code_blocks:
            self.last_code = code_blocks[-1]  # Store last code block

        # Add response to history
        self.conversation.add_assistant_message(
            self.session.session_id,
            response,
            {"has_code": len(code_blocks) > 0}
        )

        return response

    def _generate_demo_response(self, query: str) -> str:
        """Generate demo response when LLM not available"""
        query_lower = query.lower()

        if self.dataframe is not None:
            if "sum" in query_lower or "total" in query_lower:
                numeric_cols = self.dataframe.select_dtypes(include="number").columns
                if len(numeric_cols) > 0:
                    col = numeric_cols[0]
                    return f"""Based on your data, here's how to calculate the sum:

```python
import pandas as pd

# Calculate sum of {col}
result = df['{col}'].sum()
print(f"Total {col}: {{result}}")
```

Use /execute to run this code."""

            if "average" in query_lower or "mean" in query_lower:
                numeric_cols = self.dataframe.select_dtypes(include="number").columns
                if len(numeric_cols) > 0:
                    col = numeric_cols[0]
                    return f"""Here's how to calculate the average:

```python
import pandas as pd

# Calculate mean of {col}
result = df['{col}'].mean()
print(f"Average {col}: {{result:.2f}}")
```

Use /execute to run this code."""

        # Default demo response
        return f"""[Demo Mode - LLM not available]

Your query: "{query}"

To get full responses, ensure Ollama is running:
1. Start Ollama: ollama serve
2. Pull a model: ollama pull llama2

If you have data loaded, try asking:
- "Calculate the sum of [column]"
- "Show average of [column]"
- "Generate a summary of the data"
"""

    def run(self) -> None:
        """Run the interactive CLI loop"""
        self._print_header()

        while True:
            try:
                user_input = input("\nYou: ").strip()

                if not user_input:
                    continue

                # Handle commands
                if user_input.startswith("/"):
                    parts = user_input.split(maxsplit=1)
                    command = parts[0].lower()
                    args = parts[1] if len(parts) > 1 else ""

                    if command == "/quit" or command == "/exit":
                        print("Goodbye!")
                        break
                    elif command == "/load":
                        if args:
                            self._handle_load(args)
                        else:
                            print("Usage: /load <filepath>")
                    elif command == "/schema":
                        self._handle_schema()
                    elif command == "/execute":
                        self._handle_execute()
                    elif command == "/history":
                        self._handle_history()
                    elif command == "/clear":
                        self._handle_clear()
                    elif command == "/help":
                        self._handle_help()
                    else:
                        print(f"Unknown command: {command}")
                        print("Type /help for available commands")
                else:
                    # Process as query
                    response = self._process_query(user_input)
                    self._print_response(response)

            except KeyboardInterrupt:
                print("\n\nInterrupted. Type /quit to exit.")
            except EOFError:
                print("\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}", exc_info=True)
                print(f"Error: {e}")


def main():
    """Main entry point for CLI"""
    parser = argparse.ArgumentParser(
        description="RAG Chatbot CLI - Interactive command-line interface"
    )
    parser.add_argument(
        "--session",
        "-s",
        help="Session ID to resume"
    )
    parser.add_argument(
        "--load",
        "-l",
        help="Excel/CSV file to load on startup"
    )
    parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="Enable debug logging"
    )

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    cli = ChatbotCLI(session_id=args.session)

    if args.load:
        cli._handle_load(args.load)

    cli.run()


if __name__ == "__main__":
    main()
