"""
Code Validator - AST-based validation for LLM-generated code

Ensures code safety by:
1. Parsing code using AST
2. Checking against approved library whitelist
3. Detecting forbidden patterns and dangerous operations
4. Validating code structure
"""

import ast
import re
import logging
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of code validation"""
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    imports_used: list[str] = field(default_factory=list)
    functions_called: list[str] = field(default_factory=list)


class CodeValidator:
    """
    Validates LLM-generated Python code for safety.

    Uses AST parsing to ensure:
    - Only approved libraries are imported
    - No forbidden patterns (eval, exec, file I/O, etc.)
    - No dangerous function calls
    """

    # Default approved libraries if config not loaded
    DEFAULT_APPROVED = {
        "pandas", "pd",
        "numpy", "np",
        "matplotlib", "matplotlib.pyplot", "plt",
        "openpyxl",
        "datetime",
        "decimal",
        "math",
        "json",
    }

    # Always forbidden - cannot be overridden
    ALWAYS_FORBIDDEN = {
        "os", "sys", "subprocess", "shutil", "pathlib",
        "requests", "urllib", "http", "socket",
        "pickle", "marshal", "importlib",
        "__builtins__", "__import__",
    }

    # Forbidden built-in functions
    FORBIDDEN_BUILTINS = {
        "eval", "exec", "compile", "open", "file",
        "input", "raw_input", "globals", "locals",
        "vars", "dir", "getattr", "setattr", "delattr",
        "__import__", "breakpoint",
    }

    # Forbidden patterns in code (string matching)
    FORBIDDEN_PATTERNS = [
        r"os\.system",
        r"subprocess\.(run|call|Popen|check_output)",
        r"socket\.",
        r"requests\.(get|post|put|delete)",
        r"urllib\.",
        r"open\s*\(",
        r"\.read\s*\(",
        r"\.write\s*\(",
        r"__import__\s*\(",
        r"eval\s*\(",
        r"exec\s*\(",
        r"compile\s*\(",
    ]

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize validator with optional config file.

        Args:
            config_path: Path to approved_libs.yaml config file
        """
        self.approved_libraries = set(self.DEFAULT_APPROVED)
        self.forbidden_libraries = set(self.ALWAYS_FORBIDDEN)
        self.forbidden_patterns = list(self.FORBIDDEN_PATTERNS)

        if config_path:
            self._load_config(config_path)
        else:
            # Try to load from default location
            default_config = Path(__file__).parent.parent.parent / "config" / "mcp" / "approved_libs.yaml"
            if default_config.exists():
                self._load_config(str(default_config))

    def _load_config(self, config_path: str) -> None:
        """Load configuration from YAML file"""
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

            # Load approved libraries
            if "approved_libraries" in config:
                for lib in config["approved_libraries"]:
                    self.approved_libraries.add(lib["name"])
                    if lib.get("alias"):
                        self.approved_libraries.add(lib["alias"])

            # Load forbidden libraries
            if "forbidden_libraries" in config:
                self.forbidden_libraries.update(config["forbidden_libraries"])

            # Load forbidden patterns
            if "forbidden_patterns" in config:
                # Convert string patterns to regex
                for pattern in config["forbidden_patterns"]:
                    # Escape special chars and convert to regex
                    regex_pattern = re.escape(pattern).replace(r"\(", r"\s*\(")
                    self.forbidden_patterns.append(regex_pattern)

            logger.info(f"Loaded MCP config from {config_path}")

        except Exception as e:
            logger.warning(f"Failed to load config from {config_path}: {e}")

    def validate(self, code: str) -> ValidationResult:
        """
        Validate Python code for safety.

        Args:
            code: Python code string to validate

        Returns:
            ValidationResult with is_valid flag and any errors/warnings
        """
        result = ValidationResult(is_valid=True)

        # Step 1: Check for forbidden patterns (string-based)
        self._check_forbidden_patterns(code, result)

        # Step 2: Parse AST
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            result.is_valid = False
            result.errors.append(f"Syntax error: {e.msg} (line {e.lineno})")
            return result

        # Step 3: Validate imports
        self._validate_imports(tree, result)

        # Step 4: Check function calls
        self._validate_function_calls(tree, result)

        # Step 5: Check for dangerous AST nodes
        self._validate_ast_nodes(tree, result)

        return result

    def _check_forbidden_patterns(self, code: str, result: ValidationResult) -> None:
        """Check for forbidden patterns using regex"""
        for pattern in self.forbidden_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                result.is_valid = False
                result.errors.append(f"Forbidden pattern detected: {pattern}")

    def _validate_imports(self, tree: ast.AST, result: ValidationResult) -> None:
        """Validate all import statements"""
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module_name = alias.name.split(".")[0]
                    result.imports_used.append(alias.name)

                    if module_name in self.forbidden_libraries:
                        result.is_valid = False
                        result.errors.append(f"Forbidden import: {alias.name}")
                    elif module_name not in self.approved_libraries:
                        result.is_valid = False
                        result.errors.append(f"Unapproved import: {alias.name}")

            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    module_name = node.module.split(".")[0]
                    result.imports_used.append(node.module)

                    if module_name in self.forbidden_libraries:
                        result.is_valid = False
                        result.errors.append(f"Forbidden import: from {node.module}")
                    elif module_name not in self.approved_libraries:
                        result.is_valid = False
                        result.errors.append(f"Unapproved import: from {node.module}")

    def _validate_function_calls(self, tree: ast.AST, result: ValidationResult) -> None:
        """Validate function calls for forbidden built-ins"""
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = self._get_call_name(node)
                if func_name:
                    result.functions_called.append(func_name)

                    # Check for forbidden built-ins
                    base_name = func_name.split(".")[0]
                    if base_name in self.FORBIDDEN_BUILTINS:
                        result.is_valid = False
                        result.errors.append(f"Forbidden function: {func_name}")

                    # Check for dangerous attribute access
                    if "." in func_name:
                        parts = func_name.split(".")
                        if parts[0] in self.forbidden_libraries:
                            result.is_valid = False
                            result.errors.append(f"Call to forbidden module: {func_name}")

    def _get_call_name(self, node: ast.Call) -> Optional[str]:
        """Extract function name from Call node"""
        if isinstance(node.func, ast.Name):
            return node.func.id
        elif isinstance(node.func, ast.Attribute):
            parts = []
            current = node.func
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                parts.append(current.id)
            return ".".join(reversed(parts))
        return None

    def _validate_ast_nodes(self, tree: ast.AST, result: ValidationResult) -> None:
        """Check for dangerous AST node types"""
        dangerous_nodes = {
            ast.Global: "Use of 'global' statement",
            ast.Nonlocal: "Use of 'nonlocal' statement",
        }

        for node in ast.walk(tree):
            for node_type, message in dangerous_nodes.items():
                if isinstance(node, node_type):
                    result.warnings.append(message)

            # Check for dangerous attribute access
            if isinstance(node, ast.Attribute):
                if node.attr.startswith("__") and node.attr.endswith("__"):
                    if node.attr not in {"__init__", "__str__", "__repr__", "__len__"}:
                        result.is_valid = False
                        result.errors.append(f"Access to dunder attribute: {node.attr}")

    def extract_code_blocks(self, text: str) -> list[str]:
        """
        Extract Python code blocks from LLM response text.

        Args:
            text: Text potentially containing code blocks

        Returns:
            List of extracted code strings
        """
        code_blocks = []

        # Pattern for ```python ... ``` blocks
        pattern = r"```(?:python)?\s*\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL | re.IGNORECASE)
        code_blocks.extend(matches)

        # If no code blocks found, check if the entire text is code
        if not code_blocks and self._looks_like_code(text):
            code_blocks.append(text.strip())

        return code_blocks

    def _looks_like_code(self, text: str) -> bool:
        """Check if text looks like Python code"""
        code_indicators = [
            r"^import\s+\w+",
            r"^from\s+\w+\s+import",
            r"^def\s+\w+\s*\(",
            r"^class\s+\w+",
            r"^\s*if\s+.*:",
            r"^\s*for\s+\w+\s+in\s+",
            r"^\s*while\s+.*:",
            r"=\s*pd\.read_excel",
            r"df\[.*\]",
        ]

        for pattern in code_indicators:
            if re.search(pattern, text, re.MULTILINE):
                return True
        return False

    def validate_and_extract(self, text: str) -> tuple[list[str], list[ValidationResult]]:
        """
        Extract and validate all code blocks from text.

        Args:
            text: Text containing code blocks

        Returns:
            Tuple of (valid_code_blocks, validation_results)
        """
        code_blocks = self.extract_code_blocks(text)
        valid_blocks = []
        results = []

        for code in code_blocks:
            result = self.validate(code)
            results.append(result)

            if result.is_valid:
                valid_blocks.append(code)
            else:
                logger.warning(f"Code validation failed: {result.errors}")

        return valid_blocks, results
