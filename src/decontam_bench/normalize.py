"""Text normalization, Unicode NFKC canonicalization, n-gram shingling, and Python AST identifier canonicalization."""

from __future__ import annotations

import ast
import builtins
import re
import unicodedata

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_tokens(text: str) -> list[str]:
    """NFKC-normalize, lowercase, and tokenize alphanumeric terms."""
    norm = unicodedata.normalize("NFKC", text).lower()
    return _WORD_RE.findall(norm)


def word_ngrams(tokens: list[str], n: int = 8) -> set[tuple[str, ...]]:
    """Extract contiguous word n-gram tuples (falls back to full tuple if len < n)."""
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def char_shingles(text: str, k: int = 5) -> set[str]:
    """Extract normalized overlapping character k-shingles resilient to light word edits."""
    compact = " ".join(normalize_tokens(text))
    if not compact:
        return set()
    if len(compact) < k:
        return {compact}
    return {compact[i : i + k] for i in range(len(compact) - k + 1)}


class _IdentifierCanonicalizer(ast.NodeTransformer):
    """Renames local identifiers and function names deterministically (v0, v1, ...) to catch code refactoring leaks."""

    def __init__(self) -> None:
        self._map: dict[str, str] = {}
        self._builtins = frozenset(dir(builtins))

    def _alias(self, name: str) -> str:
        if name in self._builtins:
            return name
        if name not in self._map:
            self._map[name] = f"v{len(self._map)}"
        return self._map[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._alias(node.name)
        for arg in node.args.args:
            arg.arg = self._alias(arg.arg)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._alias(node.id)
        return node


def canonicalize_python_ast(source: str) -> str | None:
    """Parse Python code and return an identifier-canonicalized AST structural string, or None if not valid Python."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    canon = _IdentifierCanonicalizer().visit(tree)
    ast.fix_missing_locations(canon)
    return ast.dump(canon, annotate_fields=False, include_attributes=False)
