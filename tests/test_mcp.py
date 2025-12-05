"""
MCP Tests - Test MCP framework components
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone


class TestCodeValidator:
    """Test code validation functionality"""

    def test_validator_init(self):
        """Test validator initialization"""
        from src.mcp import CodeValidator
        validator = CodeValidator()
        assert validator is not None
        assert len(validator.approved_libraries) > 0

    def test_valid_pandas_code(self):
        """Test validation of valid pandas code"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        code = """
import pandas as pd
import numpy as np

df['total'] = df['a'] + df['b']
result = df.groupby('category').sum()
"""
        result = validator.validate(code)
        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_invalid_os_import(self):
        """Test rejection of os import"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        code = "import os\nos.system('echo hello')"
        result = validator.validate(code)
        assert result.is_valid is False
        assert any("os" in e.lower() for e in result.errors)

    def test_invalid_subprocess(self):
        """Test rejection of subprocess"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        code = "import subprocess\nsubprocess.run(['ls'])"
        result = validator.validate(code)
        assert result.is_valid is False

    def test_invalid_eval(self):
        """Test rejection of eval"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        code = "eval('print(1)')"
        result = validator.validate(code)
        assert result.is_valid is False

    def test_invalid_open(self):
        """Test rejection of open()"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        code = "with open('file.txt', 'r') as f: data = f.read()"
        result = validator.validate(code)
        assert result.is_valid is False

    def test_syntax_error(self):
        """Test handling of syntax errors"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        code = "def broken( print('hello')"
        result = validator.validate(code)
        assert result.is_valid is False
        assert any("syntax" in e.lower() for e in result.errors)

    def test_extract_code_blocks(self):
        """Test extraction of code blocks from text"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        text = """
Here's how to do it:

```python
import pandas as pd
df = pd.DataFrame({'a': [1,2,3]})
```

And that's it!
"""
        blocks = validator.extract_code_blocks(text)
        assert len(blocks) == 1
        assert "import pandas" in blocks[0]

    def test_multiple_code_blocks(self):
        """Test extraction of multiple code blocks"""
        from src.mcp import CodeValidator
        validator = CodeValidator()

        text = """
First block:
```python
x = 1
```

Second block:
```python
y = 2
```
"""
        blocks = validator.extract_code_blocks(text)
        assert len(blocks) == 2


class TestSandboxExecutor:
    """Test sandbox execution functionality"""

    def test_executor_init(self):
        """Test executor initialization"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()
        assert executor is not None
        assert executor.timeout_seconds > 0

    def test_simple_calculation(self):
        """Test simple calculation execution"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        code = "result = 2 + 2"
        result = executor.execute(code, skip_validation=True)
        assert result.success is True
        assert result.result_data == 4

    def test_pandas_operation(self):
        """Test pandas operation execution"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
        code = "result = df['a'].sum()"

        result = executor.execute(code, dataframe=df)
        assert result.success is True
        assert result.result_data == 6

    def test_numpy_operation(self):
        """Test numpy operation execution"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        code = """
import numpy as np
result = np.mean([1, 2, 3, 4, 5])
"""
        result = executor.execute(code)
        assert result.success is True
        assert result.result_data == 3.0

    def test_forbidden_code_rejected(self):
        """Test that forbidden code is rejected"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        code = "import os\nos.getcwd()"
        result = executor.execute(code)
        assert result.success is False
        assert result.validation_result is not None
        assert not result.validation_result.is_valid

    def test_dataframe_modification(self):
        """Test DataFrame modification in sandbox"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        df = pd.DataFrame({'a': [1, 2, 3]})
        code = """
df['b'] = df['a'] * 2
result = df
"""
        result = executor.execute(code, dataframe=df)
        assert result.success is True
        assert result.result_type == "dataframe"
        assert 'b' in result.result_data.columns

    def test_print_captured(self):
        """Test that print output is captured"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        code = "print('Hello, World!')"
        result = executor.execute(code, skip_validation=True)
        assert result.success is True
        assert "Hello, World!" in result.output

    def test_runtime_error_handled(self):
        """Test handling of runtime errors"""
        from src.mcp import SandboxExecutor
        executor = SandboxExecutor()

        code = "result = 1 / 0"
        result = executor.execute(code, skip_validation=True)
        assert result.success is False
        assert "ZeroDivision" in result.error


class TestContextAssembler:
    """Test context assembly functionality"""

    def test_assembler_init(self):
        """Test assembler initialization"""
        from src.mcp import ContextAssembler
        assembler = ContextAssembler()
        assert assembler is not None
        assert len(assembler.system_prompt) > 0

    def test_create_excel_context(self):
        """Test Excel context creation"""
        from src.mcp import ContextAssembler
        assembler = ContextAssembler()

        df = pd.DataFrame({
            'name': ['Alice', 'Bob'],
            'amount': [100.0, 200.0],
            'date': pd.to_datetime(['2024-01-01', '2024-01-02'])
        })

        context = assembler.create_excel_context(df, "test.xlsx")
        assert context.filename == "test.xlsx"
        assert context.row_count == 2
        assert len(context.column_info) == 3

    def test_excel_context_description(self):
        """Test Excel context description generation"""
        from src.mcp import ContextAssembler, ExcelContext
        df = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})

        context = ExcelContext(df, "test.csv")
        description = context.to_description()

        assert "test.csv" in description
        assert "Rows: 2" in description
        assert "Columns: 2" in description

    def test_assemble_basic(self):
        """Test basic context assembly"""
        from src.mcp import ContextAssembler
        assembler = ContextAssembler()

        context = assembler.assemble(
            query="What is the tax rate?",
            rag_results=[{"text": "The tax rate is 30%", "source": "doc1", "score": 0.9}]
        )

        assert context.user_query == "What is the tax rate?"
        assert "30%" in context.rag_context
        assert len(context.system_prompt) > 0

    def test_assemble_with_excel(self):
        """Test context assembly with Excel data"""
        from src.mcp import ContextAssembler
        assembler = ContextAssembler()

        df = pd.DataFrame({'income': [50000, 60000]})
        excel_context = assembler.create_excel_context(df, "salary.xlsx")

        context = assembler.assemble(
            query="Calculate total income",
            excel_context=excel_context
        )

        assert "salary.xlsx" in context.excel_context
        assert "income" in context.excel_context.lower()

    def test_full_prompt_generation(self):
        """Test full prompt generation"""
        from src.mcp import ContextAssembler
        assembler = ContextAssembler()

        context = assembler.assemble(
            query="Test query",
            additional_instructions="Be concise"
        )

        full_prompt = context.to_full_prompt()
        assert "Test query" in full_prompt
        assert "Be concise" in full_prompt


class TestConversationManager:
    """Test conversation management functionality"""

    def test_manager_init(self):
        """Test manager initialization"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            assert manager is not None

    def test_create_session(self):
        """Test session creation"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            session = manager.create_session()

            assert session is not None
            assert session.session_id.startswith("session-")

    def test_add_messages(self):
        """Test adding messages to session"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            session = manager.create_session()

            manager.add_user_message(session.session_id, "Hello")
            manager.add_assistant_message(session.session_id, "Hi there!")

            history = session.get_history()
            assert len(history) == 2
            assert history[0]["role"] == "user"
            assert history[1]["role"] == "assistant"

    def test_session_persistence(self):
        """Test session persistence to disk"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create session and add messages
            manager1 = ConversationManager(storage_dir=tmpdir)
            session = manager1.create_session("test-session")
            manager1.add_user_message("test-session", "Hello")

            # Create new manager and load session
            manager2 = ConversationManager(storage_dir=tmpdir)
            loaded_session = manager2.get_session("test-session")

            assert loaded_session is not None
            assert len(loaded_session.messages) == 1

    def test_set_excel_context(self):
        """Test setting Excel context for session"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            session = manager.create_session()

            manager.set_excel_context(
                session.session_id,
                "/path/to/file.xlsx",
                "file.xlsx"
            )

            assert session.excel_file_path == "/path/to/file.xlsx"
            assert session.excel_filename == "file.xlsx"

    def test_update_context(self):
        """Test updating session context"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            session = manager.create_session()

            manager.update_context(session.session_id, "key1", "value1")
            result = manager.get_context(session.session_id, "key1")

            assert result == "value1"

    def test_delete_session(self):
        """Test session deletion"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            session = manager.create_session()
            session_id = session.session_id

            deleted = manager.delete_session(session_id)
            assert deleted is True

            retrieved = manager.get_session(session_id)
            assert retrieved is None

    def test_list_sessions(self):
        """Test listing sessions"""
        from src.mcp import ConversationManager
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ConversationManager(storage_dir=tmpdir)
            manager.create_session("session-1")
            manager.create_session("session-2")

            sessions = manager.list_sessions()
            assert len(sessions) == 2


class TestIntegration:
    """Integration tests for MCP components"""

    def test_full_code_execution_flow(self):
        """Test complete code validation and execution flow"""
        from src.mcp import CodeValidator, SandboxExecutor

        validator = CodeValidator()
        executor = SandboxExecutor(validator=validator)

        # Simulate LLM response with code
        llm_response = """
Here's how to calculate the total:

```python
import pandas as pd
import numpy as np

# Calculate sum
total = df['amount'].sum()
average = df['amount'].mean()

result = {
    'total': total,
    'average': average,
    'count': len(df)
}
```
"""

        # Extract and validate code
        code_blocks, results = validator.validate_and_extract(llm_response)
        assert len(code_blocks) == 1
        assert results[0].is_valid is True

        # Execute code
        df = pd.DataFrame({'amount': [100, 200, 300]})
        exec_result = executor.execute(code_blocks[0], dataframe=df)

        assert exec_result.success is True
        assert exec_result.result_data['total'] == 600
        assert exec_result.result_data['average'] == 200.0

    def test_context_to_execution_flow(self):
        """Test flow from context assembly to execution"""
        from src.mcp import ContextAssembler, SandboxExecutor

        assembler = ContextAssembler()
        executor = SandboxExecutor()

        # Create Excel context
        df = pd.DataFrame({
            'income': [50000, 60000, 70000],
            'deductions': [5000, 6000, 7000]
        })
        excel_context = assembler.create_excel_context(df, "tax_data.xlsx")

        # Verify context created correctly
        assert excel_context.row_count == 3

        # Execute tax calculation
        code = """
import pandas as pd

# Calculate taxable income
df['taxable_income'] = df['income'] - df['deductions']
df['tax'] = df['taxable_income'] * 0.30  # 30% tax rate

result = {
    'total_income': df['income'].sum(),
    'total_deductions': df['deductions'].sum(),
    'total_tax': df['tax'].sum()
}
"""
        result = executor.execute(code, dataframe=df)

        assert result.success is True
        assert result.result_data['total_income'] == 180000
        assert result.result_data['total_tax'] == (180000 - 18000) * 0.30


def run_tests():
    """Run all tests"""
    pytest.main([__file__, "-v", "--tb=short"])


if __name__ == "__main__":
    run_tests()
