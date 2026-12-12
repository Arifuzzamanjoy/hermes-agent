"""Several texts optimized together as one markdown document.

The optimizer backends evolve one string. Tool descriptions (Phase 2) and
system prompt sections (Phase 3) are several texts that have to be judged
together (the agent sees all tool descriptions at once; the system prompt is
the sum of its sections), so they are rendered as one document, one ``##``
section per text:

    ## read_file
    Parameters (fixed): path: string, required; offset: integer
    Read a text file ...

    ## search_files
    ...

The heading is the slot's key and the ``(fixed)`` lines are context the
optimizer must leave alone (a tool's parameter schema, for example). Every
candidate is parsed back; a candidate that renames, drops, adds or reorders a
section, or touches a fixed line, is rejected by ``parse_bundle``. TextGrad's
section mode rewrites one ``##`` section per step, which maps to one slot per
step here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

FIXED_MARK = "(fixed):"


@dataclass
class TextSlot:
    """One evolvable text.

    ``max_chars``: hard size limit. A baseline already over it may not grow.
    ``fixed_lines``: shown to the optimizer and the agent, never changed.
    ``meta``: where the text came from (file, line, kind), for write-back and reports.
    """

    key: str
    text: str
    max_chars: int
    fixed_lines: list[str] = field(default_factory=list)
    kind: str = "text"
    meta: dict = field(default_factory=dict)

    @property
    def limit(self) -> int:
        """The size this slot may reach: ``max_chars``, or its own size when it already exceeds that."""
        return max(self.max_chars, len(self.text))


def fixed_line(label: str, value: str) -> str:
    return f"{label} {FIXED_MARK} {value}"


def render_bundle(slots: list[TextSlot]) -> str:
    """The document the optimizer sees. Keys must be unique and free of newlines."""
    keys = [s.key for s in slots]
    if len(set(keys)) != len(keys):
        raise ValueError("slot keys must be unique")
    parts = []
    for slot in slots:
        if "\n" in slot.key:
            raise ValueError(f"slot key {slot.key!r} contains a newline")
        lines = [f"## {slot.key}", *slot.fixed_lines, slot.text.strip()]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


@dataclass
class ParsedBundle:
    texts: dict[str, str]
    errors: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors


def parse_bundle(document: str, slots: list[TextSlot]) -> ParsedBundle:
    """Read each slot's text back out of a candidate document, with every structural error found."""
    errors: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    preamble: list[str] = []
    in_fence = False
    for line in (document or "").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif sections:
            sections[-1][1].append(line)
        else:
            preamble.append(line)
    if any(p.strip() for p in preamble):
        errors.append("text before the first section")

    expected = [s.key for s in slots]
    found = [key for key, _ in sections]
    missing = [k for k in expected if k not in found]
    extra = [k for k in found if k not in expected]
    duplicated = sorted({k for k in found if found.count(k) > 1})
    if missing:
        errors.append("missing section(s): " + ", ".join(missing))
    if extra:
        errors.append("unknown section(s): " + ", ".join(extra))
    if duplicated:
        errors.append("duplicated section(s): " + ", ".join(duplicated))
    if not (missing or extra or duplicated) and found != expected:
        errors.append("sections were reordered")

    by_key = {s.key: s for s in slots}
    texts: dict[str, str] = {}
    for key, lines in sections:
        slot = by_key.get(key)
        if slot is None or key in texts:
            continue
        body_lines = list(lines)
        for fixed in slot.fixed_lines:
            if fixed in (ln.strip() for ln in body_lines):
                body_lines = [ln for ln in body_lines if ln.strip() != fixed]
            else:
                errors.append(f"{key}: fixed line changed or removed: {fixed[:60]}")
        stray = [ln for ln in body_lines if FIXED_MARK in ln]
        if stray:
            errors.append(f"{key}: added or altered a fixed line")
        texts[key] = "\n".join(body_lines).strip()
    return ParsedBundle(texts=texts, errors=errors)


def changed_slots(slots: list[TextSlot], texts: dict[str, str]) -> list[str]:
    return [s.key for s in slots if texts.get(s.key, s.text).strip() != s.text.strip()]


def slot_size_failures(slots: list[TextSlot], texts: dict[str, str], max_growth: Optional[float]) -> list[str]:
    """Per-slot size, growth and emptiness checks."""
    failures = []
    for slot in slots:
        text = texts.get(slot.key)
        if text is None:
            continue
        if not text.strip():
            failures.append(f"{slot.key}: empty")
            continue
        if len(text) > slot.limit:
            note = " (baseline is already over the limit, so it may not grow)" if slot.limit > slot.max_chars else ""
            failures.append(f"{slot.key}: {len(text)} chars, limit {slot.limit}{note}")
        if max_growth is not None and slot.text.strip():
            growth = (len(text) - len(slot.text)) / len(slot.text)
            if growth > max_growth:
                failures.append(f"{slot.key}: grew {growth:+.0%} (max {max_growth:+.0%})")
    return failures


def make_bundle_gate(slots: list[TextSlot], *, max_growth: Optional[float] = None,
                     max_total_chars: Optional[int] = None, allowed_identifiers=(),
                     required_phrases: Optional[dict[str, list[str]]] = None):
    """The hard gate for a bundle candidate: structure, per-slot size and growth,
    total size, and the text guards (safety rules, identifiers, placeholders,
    required phrases) on every slot that changed. Returns failure messages."""
    from evolution.core.guards import text_guard_failures

    required_phrases = required_phrases or {}
    baseline_total = sum(len(s.text) for s in slots)
    total_limit = max(max_total_chars, baseline_total) if max_total_chars is not None else None

    def gate(document: str) -> list[str]:
        parsed = parse_bundle(document, slots)
        failures = list(parsed.errors)
        failures += slot_size_failures(slots, parsed.texts, max_growth)
        if total_limit is not None:
            total = sum(len(parsed.texts.get(s.key, s.text)) for s in slots)
            if total > total_limit:
                failures.append(f"total {total} chars, limit {total_limit}")
        for slot in slots:
            text = parsed.texts.get(slot.key)
            if text is None or text.strip() == slot.text.strip():
                continue
            failures += text_guard_failures(slot.text, text, allowed_identifiers=allowed_identifiers,
                                            required_phrases=required_phrases.get(slot.key, ()), label=slot.key)
        return failures

    return gate
