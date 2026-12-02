"""Require docstrings on every package function and class, including private helpers.

pydocstyle checks public docstrings and their style; this check also covers
nested functions and private names, as in oblako's package checks.
"""

import ast
import pathlib
import unittest


class TestDocstrings(unittest.TestCase):
    """Keep the entire package documented as it grows."""

    def test_every_function_and_class_has_a_docstring(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        missing = []
        for path in sorted((root / "src" / "wrencode").rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if (
                    isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                    and ast.get_docstring(node) is None
                ):
                    missing.append(
                        f"{path.relative_to(root)}:{node.lineno} {node.name}"
                    )
        self.assertEqual(missing, [], "Missing docstrings:\n" + "\n".join(missing))
