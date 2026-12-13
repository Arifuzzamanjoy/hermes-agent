"""LLM mutation of one source file through SEARCH/REPLACE edits.

The model sees the file, the failures to fix (failing tests with their
messages) and notes on what earlier attempts in this lineage tried and how
they scored. It answers with edits, not a whole file, so a long module is
not retyped (and silently changed) on every call:

    SUMMARY: one line on what the change does
    <<<<<<< SEARCH
    exact lines from the file
    =======
    replacement lines
    >>>>>>> REPLACE
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from evolution.core.llm import LLMClient

SYSTEM_PROMPT = """You improve the code of one Python file in an AI agent's tool.
The file's tests and the tool registry must keep working: keep every public function, class and method
signature, keep every registry.register(...) call and tool schema exactly as they are, keep error handling,
add no new imports beyond small standard-library modules, run no shell commands and touch no network.
Make the smallest change that fixes the failures you are shown.

Answer with one line "SUMMARY: <what you changed>", then one or more edits in exactly this form:
<<<<<<< SEARCH
<lines copied exactly from the file>
=======
<new lines>
>>>>>>> REPLACE
Each SEARCH block must match the file exactly once."""

_EDIT = re.compile(r"<<<<<<< SEARCH\n(.*?)^=======\n(.*?)^>>>>>>> REPLACE", re.DOTALL | re.MULTILINE)


class EditError(ValueError):
    pass


@dataclass
class Failure:
    id: str
    kind: str  # "objective", "regression", "gate", "score", "error"
    detail: str = ""


@dataclass
class Mutation:
    source: Optional[str]
    summary: str
    error: Optional[str] = None


def parse_edits(text: str) -> list[tuple[str, str]]:
    return [(search, replace) for search, replace in _EDIT.findall(text)]


def _trim_blank_edges(block: str) -> str:
    """Drop leading and trailing blank lines, keeping the block's final newline."""
    lines = block.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines) + "\n" if lines else ""


def apply_edits(source: str, edits: list[tuple[str, str]]) -> str:
    if not edits:
        raise EditError("the reply had no SEARCH/REPLACE edit")
    out = source
    for i, (search, replace) in enumerate(edits, 1):
        if not search.strip():
            raise EditError(f"edit {i} has an empty SEARCH block")
        count = out.count(search)
        if count == 0:
            # Models often add or drop a blank line at the edge of a block; retry with
            # blank edge lines trimmed from both sides (still needs exactly one match).
            trimmed = _trim_blank_edges(search)
            if trimmed.strip() and out.count(trimmed) == 1:
                search, replace, count = trimmed, _trim_blank_edges(replace), 1
        if count != 1:
            raise EditError(f"edit {i}: SEARCH block matches {count} places, needs exactly 1")
        out = out.replace(search, replace, 1)
    if out == source:
        raise EditError("the edits change nothing")
    return out


def build_prompt(path: str, source: str, failures: list[Failure], notes: list[str], max_detail: int = 1500) -> str:
    parts = [f"File: {path}\n```python\n{source}\n```"]
    if failures:
        parts.append("Failures to fix:\n" + "\n\n".join(
            f"- {f.id} ({f.kind})\n{f.detail[:max_detail]}" for f in failures))
    if notes:
        parts.append("Earlier attempts on this line of changes and how they did:\n" + "\n".join(
            f"- {n}" for n in notes[-8:]))
    return "\n\n".join(parts)


def _summary(text: str) -> str:
    m = re.search(r"^SUMMARY:\s*(.+)$", text, re.MULTILINE)
    return m.group(1).strip()[:300] if m else "(no summary)"


@dataclass
class LLMMutator:
    client: LLMClient
    path: str
    max_tokens: int = 4000

    def __call__(self, source: str, failures: list[Failure], notes: list[str]) -> list[Mutation]:
        reply = self.client.complete(build_prompt(self.path, source, failures, notes), system_prompt=SYSTEM_PROMPT,
                                     max_tokens=self.max_tokens)
        summary = _summary(reply)
        try:
            return [Mutation(apply_edits(source, parse_edits(reply)), summary)]
        except EditError as e:
            return [Mutation(None, summary, str(e))]
