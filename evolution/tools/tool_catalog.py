"""Read tool descriptions out of a hermes-agent checkout, and write evolved ones back.

Tools register a schema dict (``{"name": ..., "description": ..., "parameters": ...}``)
in ``tools/*.py``. The description is a literal, a concatenation of literals,
or a module-level constant such as ``TERMINAL_TOOL_DESCRIPTION``. Those are
found statically (nothing in hermes-agent is imported or run); descriptions
built at runtime (f-strings, function calls) are listed as not evolvable.

Write-back replaces only the description expression and then re-reads the
file: the schema around it (name, parameters, every other key) must be
byte-for-byte the same AST as before, so only text can change.
"""

from __future__ import annotations

import ast
import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from evolution.core.source_strings import (
    StringSite,
    module_string_constants,
    replace_site,
    resolve_site,
)


@dataclass
class ToolParam:
    name: str
    type: str = ""
    required: bool = False
    description: str = ""


@dataclass
class ToolSpec:
    name: str
    description: str
    params: list[ToolParam] = field(default_factory=list)
    file: Optional[str] = None  # repo-relative path; None for tools loaded from JSON
    site: Optional[StringSite] = None
    fingerprint: str = ""

    @property
    def evolvable_in_source(self) -> bool:
        return self.file is not None and self.site is not None

    def params_line(self) -> str:
        if not self.params:
            return "none"
        parts = []
        for p in self.params:
            bits = [b for b in (p.type, "required" if p.required else "") if b]
            parts.append(f"{p.name}" + (f" ({', '.join(bits)})" if bits else ""))
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": [vars(p) for p in self.params],
            "file": self.file,
            "line": self.site.lineno if self.site else None,
            "via_constant": self.site.via_name if self.site else None,
        }


@dataclass
class SkippedTool:
    name: Optional[str]
    file: str
    reason: str


def _dict_items(node: ast.Dict) -> dict[str, ast.AST]:
    return {k.value: v for k, v in zip(node.keys, node.values)
            if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def _params(node: ast.AST, constants: dict[str, ast.AST]) -> list[ToolParam]:
    """Parameter names, types and required flags from a JSON-schema dict literal (best effort)."""
    if not isinstance(node, ast.Dict):
        return []
    items = _dict_items(node)
    required: set[str] = set()
    req = items.get("required")
    if isinstance(req, (ast.List, ast.Tuple)):
        required = {e.value for e in req.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    props = items.get("properties")
    params = []
    if isinstance(props, ast.Dict):
        for key, value in _dict_items(props).items():
            p = ToolParam(name=key, required=key in required)
            if isinstance(value, ast.Dict):
                inner = _dict_items(value)
                t = inner.get("type")
                if isinstance(t, ast.Constant) and isinstance(t.value, str):
                    p.type = t.value
                d = inner.get("description")
                site = resolve_site(d, constants) if d is not None else None
                p.description = site.text if site else ""
            params.append(p)
    return params


def _fingerprint(node: ast.Dict) -> str:
    """The schema's AST with its top-level description blanked out: what must not change."""
    keys, values = [], []
    for k, v in zip(node.keys, node.values):
        keys.append(k)
        if isinstance(k, ast.Constant) and k.value == "description":
            values.append(ast.Constant(value="<description>"))
        else:
            values.append(v)
    return ast.dump(ast.Dict(keys=keys, values=values), annotate_fields=False, include_attributes=False)


def _schemas(tree: ast.Module):
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            items = _dict_items(node)
            if {"name", "description", "parameters"} <= items.keys():
                yield node, items


def tools_in_source(source: str, rel_path: str) -> tuple[list[ToolSpec], list[SkippedTool]]:
    tree = ast.parse(source)
    constants = module_string_constants(tree)
    found, skipped = [], []
    for node, items in _schemas(tree):
        name_site = resolve_site(items["name"], constants)
        name = name_site.text if name_site else None
        if name is None:
            skipped.append(SkippedTool(None, rel_path, "tool name is not a literal"))
            continue
        site = resolve_site(items["description"], constants)
        if site is None:
            skipped.append(SkippedTool(name, rel_path, "description is built at runtime "
                                                       f"({type(items['description']).__name__})"))
            continue
        found.append(ToolSpec(name=name, description=site.text, params=_params(items["parameters"], constants),
                              file=rel_path, site=site, fingerprint=_fingerprint(node)))
    return found, skipped


def extract_tools(hermes_repo: Path, names: Optional[Iterable[str]] = None,
                  subdir: str = "tools") -> tuple[list[ToolSpec], list[SkippedTool]]:
    """Every statically readable tool schema under ``<repo>/tools``, optionally filtered by name."""
    wanted = set(names) if names else None
    tools, skipped = [], []
    root = Path(hermes_repo)
    for path in sorted((root / subdir).rglob("*.py")):
        rel = str(path.relative_to(root))
        try:
            source = path.read_text(encoding="utf-8")
            found, missed = tools_in_source(source, rel)
        except (SyntaxError, UnicodeDecodeError, OSError) as e:
            skipped.append(SkippedTool(None, rel, f"could not parse: {e.__class__.__name__}"))
            continue
        tools += [t for t in found if wanted is None or t.name in wanted]
        skipped += [s for s in missed if wanted is None or s.name in wanted]
    names_seen: dict[str, ToolSpec] = {}
    unique = []
    for tool in tools:
        if tool.name in names_seen:
            first = names_seen[tool.name].file
            skipped.append(SkippedTool(tool.name, tool.file or "", f"duplicate schema (first in {first})"))
            continue
        names_seen[tool.name] = tool
        unique.append(tool)
    if wanted:
        missing = wanted - {t.name for t in unique} - {s.name for s in skipped}
        skipped += [SkippedTool(n, "", "not found") for n in sorted(missing)]
    return unique, skipped


def load_tools_json(path: Path) -> list[ToolSpec]:
    """Tools from a JSON list of OpenAI-style schemas (``{"name", "description", "parameters"}``,
    optionally wrapped as ``{"type": "function", "function": {...}}``). These can be evolved and
    reported, but not written back to source."""
    data = json.loads(Path(path).read_text())
    tools = []
    for entry in data:
        entry = entry.get("function", entry)
        params_schema = entry.get("parameters") or {}
        required = set(params_schema.get("required") or [])
        params = [ToolParam(name=k, type=str((v or {}).get("type", "")), required=k in required,
                            description=str((v or {}).get("description", "")))
                  for k, v in (params_schema.get("properties") or {}).items()]
        tools.append(ToolSpec(name=entry["name"], description=entry.get("description", ""), params=params))
    return tools


class WriteBackError(RuntimeError):
    pass


def rewrite_descriptions(hermes_repo: Path, tools: list[ToolSpec], new_texts: dict[str, str]) -> dict[str, str]:
    """New file contents for every file whose tool descriptions changed. Nothing is written.

    Edits in one file are applied bottom-up so earlier spans stay valid. Two
    tools that share one description constant must get the same new text.
    Each rewritten file is re-read: the edited tools must read back the new
    text and keep their schema fingerprint, and every other tool in the file
    must be unchanged.
    """
    by_file: dict[str, list[ToolSpec]] = {}
    for tool in tools:
        if tool.name in new_texts and new_texts[tool.name] != tool.description:
            if not tool.evolvable_in_source:
                raise WriteBackError(f"{tool.name}: loaded from JSON, cannot be written to source")
            by_file.setdefault(tool.file, []).append(tool)

    outputs = {}
    root = Path(hermes_repo)
    for rel, changed in by_file.items():
        source = (root / rel).read_text(encoding="utf-8")
        before, _ = tools_in_source(source, rel)
        edits: dict[tuple, tuple[StringSite, str]] = {}
        for tool in changed:
            key = (tool.site.lineno, tool.site.col)
            text = new_texts[tool.name]
            if key in edits and edits[key][1] != text:
                raise WriteBackError(f"{tool.name}: shares its description constant with another tool "
                                     "that got a different text")
            edits[key] = (tool.site, text)
        for site, text in sorted(edits.values(), key=lambda e: (e[0].lineno, e[0].col), reverse=True):
            source = replace_site(source, site, text)
        _verify(rel, source, before, {t.name: new_texts[t.name] for t in changed})
        outputs[rel] = source
    return outputs


def _verify(rel: str, new_source: str, before: list[ToolSpec], expected: dict[str, str]) -> None:
    try:
        after, _ = tools_in_source(new_source, rel)
    except SyntaxError as e:
        raise WriteBackError(f"{rel}: rewritten file does not parse: {e}") from e
    after_by_name = {t.name: t for t in after}
    for tool in before:
        new = after_by_name.get(tool.name)
        if new is None:
            raise WriteBackError(f"{rel}: {tool.name} disappeared after the rewrite")
        if new.fingerprint != tool.fingerprint:
            raise WriteBackError(f"{rel}: {tool.name}'s schema changed beyond its description")
        want = expected.get(tool.name, tool.description)
        if new.description != want:
            raise WriteBackError(f"{rel}: {tool.name} reads back a different description")
    try:
        compile(new_source, rel, "exec")
    except SyntaxError as e:
        raise WriteBackError(f"{rel}: rewritten file does not compile: {e}") from e


def unified_patch(hermes_repo: Path, new_files: dict[str, str]) -> str:
    root = Path(hermes_repo)
    chunks = []
    for rel, new in sorted(new_files.items()):
        old = (root / rel).read_text(encoding="utf-8")
        chunks.append("".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                                   fromfile=f"a/{rel}", tofile=f"b/{rel}")))
    return "".join(chunks)
