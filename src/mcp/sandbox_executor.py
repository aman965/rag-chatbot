"""
Sandbox Executor - Safe execution of validated Python code

Provides:
1. Restricted execution environment
2. Resource limits (time, memory)
3. DataFrame injection for Excel analysis
4. Output capture and formatting
"""

import io
import re
import sys
import logging
import traceback
import threading
from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone

import pandas as pd
import numpy as np

from .code_validator import CodeValidator, ValidationResult

logger = logging.getLogger(__name__)

# Pre-loaded modules that don't need import statements
PRELOADED_MODULES = {
    "pandas", "pd", "numpy", "np", "datetime", "decimal", "math", "json"
}


@dataclass
class ExecutionResult:
    """Result of code execution"""
    success: bool
    output: str = ""
    error: Optional[str] = None
    result_data: Optional[Any] = None
    result_type: str = "none"
    execution_time_ms: float = 0.0
    validation_result: Optional[ValidationResult] = None
    warnings: list[str] = field(default_factory=list)


class TimeoutException(Exception):
    """Raised when code execution exceeds time limit"""
    pass


class SandboxExecutor:
    """
    Executes validated Python code in a restricted sandbox.

    Features:
    - Code validation before execution
    - Restricted globals (only approved modules)
    - Time limit enforcement
    - DataFrame injection for Excel data
    - Output capture
    """

    # Approved modules for sandbox globals
    SANDBOX_MODULES = {
        "pandas": pd,
        "pd": pd,
        "numpy": np,
        "np": np,
        "datetime": __import__("datetime"),
        "decimal": __import__("decimal"),
        "math": __import__("math"),
        "json": __import__("json"),
    }

    # Safe built-in functions
    SAFE_BUILTINS = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "zip": zip,
    }

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_output_rows: int = 10000,
        output_dir: Optional[str] = None,
        validator: Optional[CodeValidator] = None,
    ):
        """
        Initialize sandbox executor.

        Args:
            timeout_seconds: Maximum execution time
            max_output_rows: Maximum rows in output DataFrame
            output_dir: Directory for saving output files
            validator: Optional pre-configured CodeValidator
        """
        self.timeout_seconds = timeout_seconds
        self.max_output_rows = max_output_rows
        self.output_dir = Path(output_dir) if output_dir else Path("./data/outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.validator = validator or CodeValidator()

    def _strip_preloaded_imports(self, code: str) -> str:
        """
        Remove import statements for modules that are already pre-loaded.

        Since the sandbox provides pandas, numpy, etc. directly in globals,
        import statements for these modules are unnecessary and would fail
        because __import__ is not available in the restricted environment.
        """
        lines = code.split('\n')
        filtered_lines = []

        for line in lines:
            stripped = line.strip()

            # Check for 'import X' or 'import X as Y'
            import_match = re.match(r'^import\s+(\w+)(?:\s+as\s+\w+)?$', stripped)
            if import_match:
                module = import_match.group(1)
                if module in PRELOADED_MODULES:
                    continue  # Skip this line

            # Check for 'from X import Y'
            from_match = re.match(r'^from\s+(\w+(?:\.\w+)?)\s+import\s+.+$', stripped)
            if from_match:
                module = from_match.group(1).split('.')[0]
                if module in PRELOADED_MODULES:
                    continue  # Skip this line

            filtered_lines.append(line)

        return '\n'.join(filtered_lines)

    def _create_sandbox_globals(
        self,
        dataframe: Optional[pd.DataFrame] = None,
        extra_context: Optional[dict] = None
    ) -> dict:
        """Create restricted globals for sandbox execution"""
        sandbox_globals = {
            "__builtins__": self.SAFE_BUILTINS,
            **self.SANDBOX_MODULES,
        }

        # Inject DataFrame if provided
        if dataframe is not None:
            sandbox_globals["df"] = dataframe.copy()

        # Add any extra context
        if extra_context:
            for key, value in extra_context.items():
                # Only allow safe types
                if isinstance(value, (str, int, float, bool, list, dict, pd.DataFrame)):
                    sandbox_globals[key] = value

        return sandbox_globals

    def _execute_with_timeout(
        self,
        code: str,
        sandbox_globals: dict,
        sandbox_locals: dict
    ) -> tuple[Any, str, str]:
        """Execute code with timeout enforcement"""
        result = [None]
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        exception = [None]

        def target():
            try:
                with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                    exec(code, sandbox_globals, sandbox_locals)
                    # Capture last expression result if exists
                    if "result" in sandbox_locals:
                        result[0] = sandbox_locals["result"]
                    elif "output" in sandbox_locals:
                        result[0] = sandbox_locals["output"]
            except Exception as e:
                exception[0] = e

        thread = threading.Thread(target=target)
        thread.start()
        thread.join(timeout=self.timeout_seconds)

        if thread.is_alive():
            # Thread still running - timeout occurred
            raise TimeoutException(
                f"Code execution exceeded {self.timeout_seconds}s timeout"
            )

        if exception[0]:
            raise exception[0]

        return result[0], stdout_capture.getvalue(), stderr_capture.getvalue()

    def execute(
        self,
        code: str,
        dataframe: Optional[pd.DataFrame] = None,
        extra_context: Optional[dict] = None,
        skip_validation: bool = False
    ) -> ExecutionResult:
        """
        Execute Python code in sandbox.

        Args:
            code: Python code to execute
            dataframe: Optional DataFrame to inject as 'df'
            extra_context: Optional additional context variables
            skip_validation: Skip code validation (use with caution)

        Returns:
            ExecutionResult with output and any errors
        """
        start_time = datetime.now(timezone.utc)

        # Step 1: Validate code
        if not skip_validation:
            validation_result = self.validator.validate(code)
            if not validation_result.is_valid:
                return ExecutionResult(
                    success=False,
                    error=f"Validation failed: {'; '.join(validation_result.errors)}",
                    validation_result=validation_result,
                    execution_time_ms=0.0
                )
        else:
            validation_result = None

        # Step 2: Create sandbox environment
        sandbox_globals = self._create_sandbox_globals(dataframe, extra_context)
        sandbox_locals = {}

        # Step 2.5: Strip pre-loaded imports (since modules are already in globals)
        code = self._strip_preloaded_imports(code)

        # Step 3: Execute code
        try:
            result, stdout, stderr = self._execute_with_timeout(
                code, sandbox_globals, sandbox_locals
            )

            # Calculate execution time
            end_time = datetime.now(timezone.utc)
            execution_time_ms = (end_time - start_time).total_seconds() * 1000

            # Process result
            output = stdout
            if stderr:
                output += f"\n[stderr]: {stderr}"

            result_data = None
            result_type = "none"

            if result is not None:
                result_data, result_type = self._process_result(result)
            elif "df" in sandbox_locals and sandbox_locals["df"] is not dataframe:
                # DataFrame was modified
                result_data = sandbox_locals["df"]
                result_type = "dataframe"

            # Collect warnings
            warnings = []
            if validation_result and validation_result.warnings:
                warnings.extend(validation_result.warnings)

            return ExecutionResult(
                success=True,
                output=output,
                result_data=result_data,
                result_type=result_type,
                execution_time_ms=execution_time_ms,
                validation_result=validation_result,
                warnings=warnings
            )

        except TimeoutException as e:
            return ExecutionResult(
                success=False,
                error=str(e),
                execution_time_ms=self.timeout_seconds * 1000,
                validation_result=validation_result
            )

        except Exception as e:
            end_time = datetime.now(timezone.utc)
            execution_time_ms = (end_time - start_time).total_seconds() * 1000

            error_msg = f"{type(e).__name__}: {str(e)}"
            tb = traceback.format_exc()
            logger.error(f"Sandbox execution error: {error_msg}\n{tb}")

            return ExecutionResult(
                success=False,
                error=error_msg,
                execution_time_ms=execution_time_ms,
                validation_result=validation_result
            )

    def _process_result(self, result: Any) -> tuple[Any, str]:
        """Process and format execution result"""
        if isinstance(result, pd.DataFrame):
            # Limit rows if needed
            if len(result) > self.max_output_rows:
                result = result.head(self.max_output_rows)
            return result, "dataframe"

        elif isinstance(result, pd.Series):
            return result.to_frame(), "series"

        elif isinstance(result, dict):
            return result, "dict"

        elif isinstance(result, (list, tuple)):
            return list(result), "list"

        elif isinstance(result, bool):
            # Check bool before int since bool is a subclass of int
            return result, "boolean"

        elif isinstance(result, (int, float, np.integer, np.floating)):
            # Handle both Python and numpy numeric types
            # Convert numpy types to Python types for consistency
            if isinstance(result, np.integer):
                return int(result), "number"
            elif isinstance(result, np.floating):
                return float(result), "number"
            return result, "number"

        elif isinstance(result, str):
            return result, "string"

        else:
            return str(result), "string"

    def execute_and_save(
        self,
        code: str,
        dataframe: Optional[pd.DataFrame] = None,
        output_filename: Optional[str] = None,
        extra_context: Optional[dict] = None
    ) -> ExecutionResult:
        """
        Execute code and save result to file if applicable.

        Args:
            code: Python code to execute
            dataframe: Optional DataFrame to inject
            output_filename: Optional filename for saving result
            extra_context: Optional additional context

        Returns:
            ExecutionResult with saved file path if applicable
        """
        result = self.execute(code, dataframe, extra_context)

        if result.success and result.result_data is not None:
            if result.result_type == "dataframe":
                # Generate filename if not provided
                if not output_filename:
                    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                    output_filename = f"output_{timestamp}.xlsx"

                output_path = self.output_dir / output_filename

                try:
                    result.result_data.to_excel(output_path, index=False)
                    result.output += f"\n[Saved to: {output_path}]"
                except Exception as e:
                    result.warnings.append(f"Failed to save output: {e}")

        return result

    def execute_from_llm_response(
        self,
        llm_response: str,
        dataframe: Optional[pd.DataFrame] = None,
        extra_context: Optional[dict] = None
    ) -> list[ExecutionResult]:
        """
        Extract and execute all code blocks from LLM response.

        Args:
            llm_response: LLM response text containing code blocks
            dataframe: Optional DataFrame to inject
            extra_context: Optional additional context

        Returns:
            List of ExecutionResult for each code block
        """
        code_blocks = self.validator.extract_code_blocks(llm_response)
        results = []

        for code in code_blocks:
            result = self.execute(code, dataframe, extra_context)
            results.append(result)

        return results
