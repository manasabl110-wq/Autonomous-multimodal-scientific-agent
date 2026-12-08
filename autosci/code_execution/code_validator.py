"""Static safety validation of AI-generated code (runs BEFORE Docker).

We never execute the code here. We only parse it into an AST (a tree of the
program's structure) and look for risky constructs:

* imports outside a small allow-list
* dangerous built-ins (eval, exec, open, ...)
* file / network helper methods (read_csv, savefig, ...)
* "dunder" tricks such as ``().__class__.__subclasses__()``
* a missing result line (the pipeline needs it)

IMPORTANT: this is a *first* line of defence that also gives the LLM fast
feedback. A clever attacker may bypass static checks, which is exactly why
the code still runs inside a locked-down Docker container afterwards.
"""

from __future__ import annotations

import ast

from autosci.config import Settings, get_settings
from autosci.models import RESULT_MARKER, ValidationReport

# Top-level modules the generated code may import.
ALLOWED_MODULES = frozenset({
    # scientific stack installed in the sandbox image
    "numpy", "pandas", "scipy", "sklearn",
    # harmless standard-library modules
    "__future__", "abc", "bisect", "collections", "contextlib", "copy",
    "dataclasses", "datetime", "decimal", "enum", "fractions", "functools",
    "heapq", "itertools", "json", "math", "numbers", "operator", "random",
    "re", "statistics", "string", "textwrap", "time", "typing", "warnings",
})

# Built-in functions that must never be used.
BLOCKED_NAMES = frozenset({
    "eval", "exec", "compile", "open", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
})

# Method / function names that read or write files or touch the network.
BLOCKED_ATTRIBUTES = frozenset({
    # pandas I/O
    "read_csv", "read_excel", "read_json", "read_pickle", "read_parquet",
    "read_sql", "read_table", "read_html", "read_clipboard",
    "to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "to_hdf",
    "to_feather", "to_clipboard",
    # numpy I/O
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt",
    "genfromtxt", "fromfile", "tofile",
    # plotting to disk / OS access
    "savefig", "system", "popen", "urlopen", "urlretrieve",
})

# Dunder attributes that are harmless (everything else like __class__ is blocked).
SAFE_DUNDER_ATTRIBUTES = frozenset({"__version__", "__name__"})


class _SafetyVisitor(ast.NodeVisitor):
    """Walks the syntax tree and records every risky construct it finds."""

    def __init__(self) -> None:
        self.report = ValidationReport()

    # --- helpers ---
    def _error(self, node: ast.AST, message: str) -> None:
        self.report.add("error", message, getattr(node, "lineno", None))

    def _warn(self, node: ast.AST, message: str) -> None:
        self.report.add("warning", message, getattr(node, "lineno", None))

    def _check_module(self, module_name: str, node: ast.AST) -> None:
        top_level = module_name.split(".")[0]
        if top_level not in ALLOWED_MODULES:
            self._error(node, f"Import of '{top_level}' is not allowed in the sandbox.")

    # --- imports ---
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(alias.name, node)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0 or node.module is None:
            self._error(node, "Relative imports are not allowed.")
        else:
            self._check_module(node.module, node)
        for alias in node.names:
            if alias.name == "*":
                self._warn(node, "Avoid 'import *'; import names explicitly.")
            elif alias.name in BLOCKED_ATTRIBUTES:
                self._error(node, f"Importing '{alias.name}' is not allowed (file/OS access).")
        self.generic_visit(node)

    # --- names such as eval / open / __builtins__ ---
    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id in BLOCKED_NAMES:
            self._error(node, f"Use of '{node.id}' is not allowed.")
        elif node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__":
            self._error(node, f"Access to '{node.id}' is not allowed.")
        self.generic_visit(node)

    # --- attribute access such as pd.read_csv / obj.__class__ ---
    def visit_Attribute(self, node: ast.Attribute) -> None:
        attr = node.attr
        if attr in BLOCKED_ATTRIBUTES:
            self._error(node, f"Use of '.{attr}' is not allowed (file/OS access).")
        elif attr.startswith("fetch_"):
            self._error(node, f"Use of '.{attr}' is not allowed (it downloads data).")
        elif attr.startswith("__") and attr.endswith("__") and attr not in SAFE_DUNDER_ATTRIBUTES:
            self._error(node, f"Access to '.{attr}' is not allowed.")
        self.generic_visit(node)

    # --- infinite loops (only a warning; the Docker timeout is the real guard) ---
    def visit_While(self, node: ast.While) -> None:
        is_while_true = isinstance(node.test, ast.Constant) and node.test.value is True
        has_break = any(isinstance(child, ast.Break) for child in ast.walk(node))
        if is_while_true and not has_break:
            self._warn(node, "'while True' without 'break' will hit the execution timeout.")
        self.generic_visit(node)


class CodeValidator:
    """Validate generated code before it is sent to the Docker sandbox."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def validate(self, code: str) -> ValidationReport:
        report = ValidationReport()

        # 1. Basic sanity checks
        if not code or not code.strip():
            report.add("error", "The generated code is empty.")
            return report
        if len(code) > self.settings.max_code_chars:
            report.add("error", f"Code is too long (limit: {self.settings.max_code_chars} characters).")
            return report

        # 2. Must be valid Python
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            report.add("error", f"Syntax error: {exc.msg}", exc.lineno)
            return report

        # 3. Security scan
        visitor = _SafetyVisitor()
        visitor.visit(tree)
        report.issues.extend(visitor.report.issues)

        # 4. Output contract: the pipeline needs the result line
        if RESULT_MARKER not in code:
            report.add(
                "error",
                f'The script must print a final line: "{RESULT_MARKER}" + json.dumps(results).',
            )
        return report
