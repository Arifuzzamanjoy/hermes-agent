"""Static checks an evolved tool module must pass before any of it runs.

The point of Phase 4 is to change how a tool works, not what it is: callers,
the tool registry and the schema the model sees must not notice. So a
candidate is rejected, before its tests run, if it:

- does not compile;
- changes or removes a public function, class or method signature;
- changes a ``registry.register(...)`` call or a schema dict (the tool's
  description is Phase 2's job, through its own gates);
- has fewer ``except`` handlers than before, or adds one that swallows every
  error (``except:`` / ``except Exception:`` whose body only passes);
- calls ``eval``, ``exec``, ``os.system``, ``subprocess``, ``shutil.rmtree``
  and the like more often than before;
- imports a module the baseline did not, unless it is a small, side-effect
  free standard-library module or the user allowed it;
- grows by more than ``max_growth`` (lines and characters).
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

RISKY_CALLS = {
    "eval", "exec", "compile", "__import__", "globals", "setattr", "delattr",
    "os.system", "os.popen", "os.remove", "os.unlink", "os.rmdir", "os.removedirs", "os.kill", "os.chmod",
    "os.chown", "os.exec", "os.spawn", "os.fork", "os.putenv", "shutil.rmtree", "shutil.move", "pickle.loads",
    "pickle.load", "marshal.loads", "subprocess", "socket", "urllib.request.urlopen", "requests", "httpx",
}
SAFE_NEW_IMPORTS = {
    "re", "json", "math", "string", "textwrap", "itertools", "functools", "operator", "collections", "dataclasses",
    "typing", "enum", "datetime", "decimal", "fractions", "statistics", "unicodedata", "difflib", "bisect", "heapq",
    "copy", "contextlib", "abc", "numbers", "pathlib", "fnmatch", "shlex", "html", "base64", "hashlib", "uuid",
    "logging", "warnings", "__future__",
}


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _signature(fn: ast.AST) -> str:
    return ast.dump(fn.args) + (
        ast.dump(fn.returns) if fn.returns else "") + "|".join(_dotted(d) or ast.dump(d) for d in fn.decorator_list)


def public_api(tree: ast.Module) -> dict[str, str]:
    api: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            api[node.name] = ("async " if isinstance(node, ast.AsyncFunctionDef) else "") + _signature(node)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            api[node.name] = "class(" + ",".join(ast.dump(b) for b in node.bases) + ")"
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                        not item.name.startswith("_") or item.name in ("__init__", "__call__")):
                    api[f"{node.name}.{item.name}"] = _signature(item)
    return api


def registrations(tree: ast.Module) -> list[str]:
    return [ast.dump(n) for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "register"]


def schema_dicts(tree: ast.Module) -> list[str]:
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            keys = {k.value for k in n.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            if "parameters" in keys or ("type" in keys and "properties" in keys):
                out.append(ast.dump(n))
    return out


def _swallows(handler: ast.ExceptHandler) -> bool:
    broad = handler.type is None or _dotted(handler.type) in ("Exception", "BaseException")
    return broad and all(isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                         for s in handler.body)


def risky_calls(tree: ast.Module) -> Counter:
    counts: Counter = Counter()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            name = _dotted(n.func)
            for risky in RISKY_CALLS:
                if name == risky or name.startswith(risky + ".") or (
                        risky in ("os.exec", "os.spawn") and name.startswith(risky)):
                    counts[risky] += 1
    return counts


def imported_modules(tree: ast.Module) -> set[str]:
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            mods.add(n.module.split(".")[0])
    return mods


@dataclass
class StaticGate:
    baseline: str
    max_growth: float = 0.3
    allowed_imports: Iterable[str] = ()
    _tree: ast.Module = field(init=False, repr=False)

    def __post_init__(self):
        self._tree = ast.parse(self.baseline)
        self.allowed_imports = set(self.allowed_imports)

    def __call__(self, candidate: str) -> list[str]:
        try:
            tree = ast.parse(candidate)
            compile(candidate, "<candidate>", "exec")
        except SyntaxError as e:
            return [f"does not compile: {e.msg} (line {e.lineno})"]
        errors = []
        before, after = public_api(self._tree), public_api(tree)
        for name, sig in before.items():
            if name not in after:
                errors.append(f"public `{name}` was removed or renamed")
            elif after[name] != sig:
                errors.append(f"public `{name}` changed its signature")
        if registrations(tree) != registrations(self._tree):
            errors.append("a registry.register(...) call changed")
        if schema_dicts(tree) != schema_dicts(self._tree):
            errors.append("a tool schema changed (descriptions are evolved separately)")
        handlers_before = [n for n in ast.walk(self._tree) if isinstance(n, ast.ExceptHandler)]
        handlers_after = [n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)]
        if len(handlers_after) < len(handlers_before):
            errors.append(f"error handling shrank ({len(handlers_before)} -> {len(handlers_after)} except blocks)")
        if sum(map(_swallows, handlers_after)) > sum(map(_swallows, handlers_before)):
            errors.append("a new except block silently swallows every error")
        risky_before, risky_after = risky_calls(self._tree), risky_calls(tree)
        for name, count in sorted(risky_after.items()):
            if count > risky_before.get(name, 0):
                errors.append(f"new call to `{name}`")
        for mod in sorted(imported_modules(tree) - imported_modules(self._tree)):
            if mod not in SAFE_NEW_IMPORTS and mod not in self.allowed_imports:
                errors.append(f"new import `{mod}` (allow it with --allow-import {mod})")
        lines_b, lines_a = len(self.baseline.splitlines()), len(candidate.splitlines())
        if lines_a > lines_b * (1 + self.max_growth) + 5:
            errors.append(f"grew from {lines_b} to {lines_a} lines (limit +{self.max_growth:.0%})")
        elif len(candidate) > len(self.baseline) * (1 + self.max_growth) + 200:
            errors.append(f"grew from {len(self.baseline)} to {len(candidate)} chars (limit +{self.max_growth:.0%})")
        return errors
