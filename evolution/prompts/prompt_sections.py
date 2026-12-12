"""Read system prompt sections out of a hermes-agent checkout, and write evolved ones back.

Hermes assembles its system prompt in ``agent/prompt_builder.py`` from
module-level string constants (``DEFAULT_AGENT_IDENTITY``,
``TASK_COMPLETION_GUIDANCE``, ...) and dicts of strings (``PLATFORM_HINTS``,
one entry per surface). Constants built from literals are evolvable; ones
built at runtime (``MEMORY_GUIDANCE = build_memory_guidance(...)``,
f-strings) are listed as skipped. Nothing in the target is imported.

Write-back replaces only the chosen string expressions and re-reads the
module: the chosen sections must read back the new text, every other section
must be unchanged, and the module's AST with the chosen strings blanked out
must equal the original's, so no code can change.
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from evolution.core.source_strings import StringSite, literal_value, replace_site, resolve_site

DEFAULT_MODULE = "agent/prompt_builder.py"
_UPPER = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass
class PromptSection:
    key: str  # NAME, or NAME[entry] for a dict entry
    text: str
    file: str
    site: StringSite

    def to_dict(self) -> dict:
        return {"key": self.key, "file": self.file, "line": self.site.lineno, "chars": len(self.text)}


@dataclass
class SkippedSection:
    key: str
    reason: str


def _site(node: ast.AST) -> Optional[StringSite]:
    return resolve_site(node, {})


def sections_in_source(source: str, rel: str, min_chars: int = 80) -> tuple[list[PromptSection], list[SkippedSection]]:
    """Module-level UPPER_CASE string constants and dict-of-string entries at least ``min_chars`` long."""
    tree = ast.parse(source)
    found, skipped = [], []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        for target in targets:
            if not (isinstance(target, ast.Name) and _UPPER.match(target.id)):
                continue
            name = target.id
            if isinstance(value, ast.Dict):
                for k, v in zip(value.keys, value.values):
                    if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                        continue
                    key = f"{name}[{k.value}]"
                    site = _site(v)
                    if site is None:
                        if isinstance(v, (ast.JoinedStr, ast.Call, ast.Name, ast.BinOp)):
                            skipped.append(SkippedSection(key, f"built at runtime ({type(v).__name__})"))
                    elif len(site.text) >= min_chars:
                        found.append(PromptSection(key, site.text, rel, site))
                continue
            site = _site(value)
            if site is not None:
                if len(site.text) >= min_chars:
                    found.append(PromptSection(name, site.text, rel, site))
            elif isinstance(value, (ast.JoinedStr, ast.Call, ast.BinOp)) and name.endswith(("GUIDANCE", "HINT",
                                                                                            "IDENTITY", "NOTE")):
                skipped.append(SkippedSection(name, f"built at runtime ({type(value).__name__})"))
    last: dict[str, PromptSection] = {}
    for section in found:  # a rebound name: the last binding is the one the module exports
        last[section.key] = section
    return list(last.values()), skipped


def extract_sections(hermes_repo: Path, keys: Optional[Iterable[str]] = None, module: str = DEFAULT_MODULE,
                     min_chars: int = 80) -> tuple[list[PromptSection], list[SkippedSection]]:
    source = (Path(hermes_repo) / module).read_text(encoding="utf-8")
    found, skipped = sections_in_source(source, module, min_chars=0 if keys else min_chars)
    if not keys:
        return found, skipped
    wanted = list(keys)
    by_key = {s.key: s for s in found}
    skipped_keys = {s.key for s in skipped}
    chosen = [by_key[k] for k in wanted if k in by_key]
    missing = [SkippedSection(k, "not found" if k not in skipped_keys else next(
        s.reason for s in skipped if s.key == k)) for k in wanted if k not in by_key]
    return chosen, missing


def _blanked_dump(source: str, sites: list[StringSite]) -> str:
    """The module's AST with the given string expressions replaced by a marker."""
    tree = ast.parse(source)
    spots = {(s.lineno, s.col) for s in sites}

    class Blank(ast.NodeTransformer):
        def generic_visit(self, node):
            if (getattr(node, "lineno", None), getattr(node, "col_offset", None)) in spots and \
                    literal_value(node) is not None:
                return ast.Constant(value="<evolved>")
            return super().generic_visit(node)

    return ast.dump(Blank().visit(tree), annotate_fields=False, include_attributes=False)


class WriteBackError(RuntimeError):
    pass


def rewrite_sections(hermes_repo: Path, sections: list[PromptSection], new_texts: dict[str, str]) -> dict[str, str]:
    """New file contents for every module whose sections changed. Nothing is written."""
    by_file: dict[str, list[PromptSection]] = {}
    for section in sections:
        if section.key in new_texts and new_texts[section.key] != section.text:
            by_file.setdefault(section.file, []).append(section)
    outputs = {}
    for rel, changed in by_file.items():
        original = (Path(hermes_repo) / rel).read_text(encoding="utf-8")
        before, _ = sections_in_source(original, rel, min_chars=0)
        now = {s.key: s for s in before}
        stale = [c.key for c in changed if c.key not in now or now[c.key].text != c.text]
        if stale:
            raise WriteBackError(f"{rel} changed since the sections were read ({', '.join(stale)}); run again")
        changed = [now[c.key] for c in changed]
        source = original
        for section in sorted(changed, key=lambda s: (s.site.lineno, s.site.col), reverse=True):
            source = replace_site(source, section.site, new_texts[section.key])
        try:
            after, _ = sections_in_source(source, rel, min_chars=0)
            compile(source, rel, "exec")
        except SyntaxError as e:
            raise WriteBackError(f"{rel}: rewritten module does not parse: {e}") from e
        after_by_key = {s.key: s for s in after}
        for section in before:
            want = new_texts[section.key] if section.key in {c.key for c in changed} else section.text
            got = after_by_key.get(section.key)
            if got is None or got.text != want:
                raise WriteBackError(f"{rel}: {section.key} does not read back as expected")
        new_sites = [after_by_key[c.key].site for c in changed]
        if _blanked_dump(original, [c.site for c in changed]) != _blanked_dump(source, new_sites):
            raise WriteBackError(f"{rel}: the rewrite changed code, not only the chosen strings")
        outputs[rel] = source
    return outputs


def unified_patch(hermes_repo: Path, new_files: dict[str, str]) -> str:
    chunks = []
    for rel, new in sorted(new_files.items()):
        old = (Path(hermes_repo) / rel).read_text(encoding="utf-8")
        chunks.append("".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                                   fromfile=f"a/{rel}", tofile=f"b/{rel}")))
    return "".join(chunks)


_TEST_STRING_MIN = 12
PRODUCT_NAMES = ("Hermes Agent", "Nous Research")  # who the agent says it is never changes


def _phrase_like(text: str) -> bool:
    """A test literal worth pinning: several words, or an identifier, path, URL or tag; not one plain word."""
    return " " in text or bool(re.search(r"[_/:.<>()\[\]#-]", text))


def pinned_phrases(hermes_repo: Path, sections: list[PromptSection], test_dir: str = "tests",
                   limit: int = 25) -> dict[str, list[str]]:
    """Phrases the target's own tests check in each section.

    For each section, the string literals in test files that mention the
    section's constant name and occur verbatim in the section's text. A
    rewrite that drops one would fail those tests, so the gate requires them.
    """
    root = Path(hermes_repo) / test_dir
    files: list[tuple[str, set[str]]] = []
    if root.is_dir():
        for path in root.rglob("*.py"):
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source)
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            literals = {node.value.strip() for node in ast.walk(tree)
                        if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            literals = {v for v in literals if len(v) >= _TEST_STRING_MIN and "\n" not in v and _phrase_like(v)}
            if literals:
                files.append((source, literals))
    pins = {}
    for section in sections:
        product = [p for p in PRODUCT_NAMES if p in section.text]
        name = section.key.split("[", 1)[0]
        hits = sorted({lit for source, lits in files if name in source for lit in lits if lit in section.text},
                      key=len, reverse=True)
        kept: list[str] = []
        for hit in hits:  # drop phrases contained in a longer pinned one
            if not any(hit in k for k in kept):
                kept.append(hit)
        kept = product + [k for k in kept if k not in product]
        if kept:
            pins[section.key] = kept[:limit]
    return pins
