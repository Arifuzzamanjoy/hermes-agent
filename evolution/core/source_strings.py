"""Find string constants in Python source and rewrite them in place.

Tool descriptions and system prompt sections in hermes-agent are plain string
constants: a literal, an implicit concatenation of literals inside
parentheses (often with maintainer comments between the pieces), a ``+`` of
literals, or a module-level name bound to one of those. This module locates
such an expression without importing the file, so evolving a target never
executes hermes-agent code, and replaces exactly that expression's source
span with a new literal.

A rewrite keeps the comments that sat between the old pieces (they hold
maintainer notes) as comment lines above the new text, keeps the parentheses
the expression already had, and is verified: the new file must parse and the
same lookup must read back exactly the new text.
"""

from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class StringSite:
    """Where a string constant's expression sits in a source file (1-based lines, 0-based columns)."""

    text: str
    lineno: int
    col: int
    end_lineno: int
    end_col: int
    via_name: Optional[str] = None  # set when the value came from a module-level NAME = "..." binding


def literal_value(node: ast.AST) -> Optional[str]:
    """The string an expression evaluates to, if it is built only from string literals."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = literal_value(node.left), literal_value(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def module_string_constants(tree: ast.Module) -> dict[str, ast.AST]:
    """Top-level ``NAME = <literal string expression>`` bindings (the last binding wins)."""
    found: dict[str, ast.AST] = {}
    for stmt in tree.body:
        targets, value = [], None
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        for target in targets:
            if isinstance(target, ast.Name):
                if value is not None and literal_value(value) is not None:
                    found[target.id] = value
                else:
                    found.pop(target.id, None)
    return found


def resolve_site(node: ast.AST, constants: dict[str, ast.AST]) -> Optional[StringSite]:
    """The editable site behind an expression: the literal itself, or the literal a name is bound to."""
    via = None
    if isinstance(node, ast.Name) and node.id in constants:
        via, node = node.id, constants[node.id]
    text = literal_value(node)
    if text is None:
        return None
    return StringSite(text, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, via)


def _offsets(source: str) -> list[int]:
    starts, pos = [0], 0
    for line in source.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def _span(source: str, site: StringSite) -> tuple[int, int]:
    """Character offsets of a site. AST columns are UTF-8 byte offsets, so convert per line."""
    lines = source.splitlines(keepends=True)
    starts = _offsets(source)

    def char_col(lineno: int, byte_col: int) -> int:
        return len(lines[lineno - 1].encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))

    return (starts[site.lineno - 1] + char_col(site.lineno, site.col),
            starts[site.end_lineno - 1] + char_col(site.end_lineno, site.end_col))


def comments_in_span(source: str, site: StringSite) -> list[str]:
    """Comments that sit inside the expression (between concatenated pieces)."""
    start, end = _span(source, site)
    fragment = source[start:end]
    found = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO("(" + fragment + "\n)").readline):
            if tok.type == tokenize.COMMENT:
                found.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return found


def _own_parens(source: str, start: int, end: int) -> bool:
    """True when the expression sits directly inside its own parentheses (``X = ( "a" "b" )``).

    The parenthesis of a call (``foo("a")``) does not count. Comment lines
    between the parenthesis and the first piece are skipped.
    """
    before_lines = source[:start].rstrip().splitlines()
    while before_lines and before_lines[-1].lstrip().startswith("#"):
        before_lines.pop()
    before = "\n".join(before_lines).rstrip()
    after = ""
    for line in source[end:].splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            after = stripped
            break
    if not (before.endswith("(") and after.startswith(")")):
        return False
    head = before[:-1].rstrip()
    return not (head and (head[-1].isalnum() or head[-1] in "_])"))


def quote(text: str) -> str:
    """A Python string literal for ``text``, in double quotes unless the text itself has one."""
    literal = repr(text)
    if literal.startswith("'") and '"' not in text:
        return '"' + literal[1:-1] + '"'
    return literal


def _chunks(text: str, limit: int) -> list[str]:
    """Split at spaces and newlines so each piece's literal stays under ``limit``; joining restores ``text``."""
    if not text:
        return [""]
    pieces, current = [], ""
    for word in _split_keep(text):
        if current and len(quote(current + word)) > limit:
            pieces.append(current)
            current = ""
        current += word
        if word.endswith("\n"):
            pieces.append(current)
            current = ""
    if current:
        pieces.append(current)
    return pieces


def _split_keep(text: str) -> list[str]:
    words, current = [], ""
    for ch in text:
        current += ch
        if ch in " \n":
            words.append(current)
            current = ""
    if current:
        words.append(current)
    return words


def _pieces(text: str, room: int) -> list[str]:
    return [quote(p) for p in _chunks(text, max(20, room))]


def replace_site(source: str, site: StringSite, new_text: str, width: int = 100) -> str:
    """Return ``source`` with the expression at ``site`` replaced by a literal for ``new_text``."""
    start, end = _span(source, site)
    line_start = source.rfind("\n", 0, start) + 1
    lead = source[line_start:start]
    line_indent = lead[: len(lead) - len(lead.lstrip(" \t"))]
    comments = comments_in_span(source, site)
    if _own_parens(source, start, end):
        # Keep the parentheses already there; one piece per line at the first piece's indent.
        indent = lead if not lead.strip() else line_indent + "    "
        lines = comments + _pieces(new_text, width - len(indent))
        return source[:start] + ("\n" + indent).join(lines) + source[end:]
    pieces = _pieces(new_text, width - len(line_indent) - 4)
    if len(pieces) == 1 and not comments:
        return source[:start] + pieces[0] + source[end:]
    inner = line_indent + "    "
    body = "\n".join(inner + line for line in comments + pieces)
    return source[:start] + "(\n" + body + "\n" + line_indent + ")" + source[end:]


def verify_rewrite(new_source: str, lookup, expected: str) -> Optional[str]:
    """Parse ``new_source`` and check ``lookup(tree)`` reads back ``expected``; returns an error or None."""
    try:
        tree = ast.parse(new_source)
    except SyntaxError as e:
        return f"rewritten source does not parse: {e}"
    site = lookup(tree)
    if site is None:
        return "rewritten source no longer exposes the string"
    if site.text != expected:
        return "rewritten source reads back different text"
    return None
