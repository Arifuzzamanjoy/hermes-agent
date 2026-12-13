"""Every third-party module the package imports is declared in pyproject.toml."""

import ast
import re
import sys
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) else pytest.importorskip("tomli")

ROOT = Path(__file__).resolve().parents[2]

# import name -> distribution name, where they differ
DIST_FOR_MODULE = {"yaml": "pyyaml"}
# imported only inside an optional code path, installed by the named extra
OPTIONAL = {"textgrad": "textgrad", "darwinian_evolver": "darwinian", "numpy": "darwinian", "optuna": "miprov2"}


def _dist(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[@]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _imported_modules() -> set[str]:
    found = set()
    for path in (ROOT / "evolution").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return {m for m in found if m not in sys.stdlib_module_names and m != "evolution"}


def test_every_imported_module_is_a_declared_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core = {_dist(r) for r in project["dependencies"]}
    extras = project.get("optional-dependencies", {})
    undeclared = []
    for module in sorted(_imported_modules()):
        if module in OPTIONAL:
            assert OPTIONAL[module] in extras, f"{module} belongs to the missing extra {OPTIONAL[module]!r}"
            continue
        if DIST_FOR_MODULE.get(module, module).replace("_", "-") not in core:
            undeclared.append(module)
    assert not undeclared, f"imported but not in [project].dependencies: {undeclared}"


def test_litellm_is_a_core_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "litellm" in {_dist(r) for r in project["dependencies"]}
