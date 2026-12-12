"""Score a candidate tool module: static gates, then tests in a throwaway copy.

Every candidate runs in a fresh sandbox (``evolution.core.sandbox``) holding
the target checkout with the candidate file written in, plus the objective
tests copied into ``evolution_objective/``. One pytest run covers both:

- the tool's own tests ("guard" tests) must all pass, or the candidate is
  not viable: Phase 4 never trades a regression for a gain;
- the objective is what should get better: the fraction of objective tests
  that pass (tests that describe a bug or a missing behaviour), or the number
  a ``--score-command`` prints on its last line (higher is better).
"""

from __future__ import annotations

import re
import shlex
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

from evolution.code.mutator import Failure
from evolution.core.sandbox import Sandbox

OBJECTIVE_DIR = "evolution_objective"
_JUNIT = ".evolution-junit.xml"


def module_name(rel: str) -> str:
    return rel[:-3].replace("/", ".") if rel.endswith(".py") else rel.replace("/", ".")


def find_tests(repo: Path, rel: str, test_dir: str = "tests", every_importer: bool = False) -> list[str]:
    """The module's own tests: files under ``test_dir`` that import it and are named after it
    (``test_<module>*.py``). Without such files, or with ``every_importer``, every file that imports it."""
    dotted = module_name(rel)
    parent, _, leaf = dotted.rpartition(".")
    patterns = [rf"^\s*(from|import)\s+{re.escape(dotted)}\b"]
    if parent:
        patterns.append(rf"^\s*from\s+{re.escape(parent)}\s+import\s+([^#\n]*\b)?{re.escape(leaf)}\b")
    rx = re.compile("|".join(patterns), re.MULTILINE)
    root = Path(repo) / test_dir
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.rglob("*.py")):
        try:
            if rx.search(path.read_text(encoding="utf-8", errors="replace")):
                found.append(str(path.relative_to(repo)))
        except OSError:
            continue
    own = [t for t in found if Path(t).name.startswith(f"test_{leaf}")]
    return found if every_importer or not own else own


@dataclass
class TestOutcome:
    id: str
    path: str
    passed: bool
    detail: str = ""


def parse_junit(text: str) -> list[TestOutcome]:
    root = ET.fromstring(text)
    out = []
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            continue
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        classname, name = case.get("classname", ""), case.get("name", "")
        path = case.get("file") or classname.replace(".", "/") + ".py"
        detail = "" if problem is None else ((problem.get("message") or "") + "\n" + (problem.text or "")).strip()
        out.append(TestOutcome(f"{classname}::{name}", path, problem is None, detail[-2000:]))
    return out


@dataclass
class CodeEvaluation:
    score: float
    viable: bool
    failures: list[Failure] = field(default_factory=list)
    gate_errors: list[str] = field(default_factory=list)
    guard_passed: int = 0
    guard_total: int = 0
    objective_passed: int = 0
    objective_total: int = 0
    seconds: float = 0.0
    note: str = ""

    @property
    def trainable(self) -> list[Failure]:
        return [f for f in self.failures if f.kind in ("objective", "score", "regression")]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["failures"] = [asdict(f) for f in self.failures][:20]
        return d


def _last_number(text: str) -> Optional[float]:
    for line in reversed(text.strip().splitlines()):
        m = re.fullmatch(r"\s*(?:score\s*[:=]\s*)?(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)\s*", line, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


@dataclass
class CodeEvaluator:
    repo: Path
    file: str
    guard_tests: Sequence[str]
    gate: Callable[[str], list[str]]
    objective_tests: Sequence[Path] = ()
    score_command: Optional[str] = None
    timeout: float = 600
    python: str = sys.executable  # the interpreter that has the target's dependencies
    pytest_args: Sequence[str] = ("-o", "addopts=", "-p", "no:cacheprovider")

    def __post_init__(self):
        if not self.guard_tests:
            raise ValueError(f"no tests found for {self.file}; Phase 4 needs the tool's own tests as a guard")
        if bool(self.objective_tests) == bool(self.score_command):
            raise ValueError("give objective tests or a score command (exactly one)")
        self.objective_tests = [Path(p) for p in self.objective_tests]

    def _objective_files(self) -> dict[str, str]:
        # renamed so pytest collects them and they cannot clash with a guard test's module name
        return {f"{OBJECTIVE_DIR}/test_objective_{i}_{p.stem}.py": p.read_text(encoding="utf-8")
                for i, p in enumerate(self.objective_tests)}

    def evaluate(self, source: str) -> CodeEvaluation:
        start = time.time()
        gate_errors = self.gate(source)
        if gate_errors:
            return CodeEvaluation(0.0, False, [Failure(f"gate:{i}", "gate", e) for i, e in enumerate(gate_errors)],
                                  gate_errors, seconds=time.time() - start, note="rejected before running")
        files = {self.file: source, **self._objective_files()}
        targets = list(self.guard_tests) + ([OBJECTIVE_DIR] if self.objective_tests else [])
        command = [self.python, "-m", "pytest", "-q", f"--junitxml={_JUNIT}", *self.pytest_args, *targets]
        with Sandbox(self.repo, files) as box:
            run = box.run(command, timeout=self.timeout)
            junit = box.path(_JUNIT)
            outcomes = parse_junit(junit.read_text(encoding="utf-8")) if junit.exists() else []
            score_run = None
            if self.score_command and not run.timed_out:
                score_run = box.run(self.score_command, timeout=self.timeout)
        elapsed = time.time() - start
        if run.timed_out:
            return CodeEvaluation(0.0, False, [Failure("timeout", "error", f"tests timed out after {self.timeout}s")],
                                  seconds=elapsed, note="timed out")
        guard = [o for o in outcomes if not o.path.startswith(OBJECTIVE_DIR)]
        objective = [o for o in outcomes if o.path.startswith(OBJECTIVE_DIR)]
        failures = [Failure(o.id, "regression", o.detail) for o in guard if not o.passed]
        if not guard:
            failures.append(Failure("collection", "error", "no guard test ran:\n" + run.tail(30)))
        if self.objective_tests and not objective:
            failures.append(Failure("objective-collection", "error", "no objective test ran:\n" + run.tail(30)))
        failures += [Failure(o.id, "objective", o.detail) for o in objective if not o.passed]
        passed_objective = sum(o.passed for o in objective)
        viable = not any(f.kind in ("regression", "error") for f in failures)
        if self.score_command:
            value = _last_number(score_run.stdout) if score_run and score_run.ok else None
            if value is None:
                viable = False
                failures.append(Failure("score-command", "error", "score command failed or printed no number:\n"
                                        + (score_run.tail(20) if score_run else "")))
                score = 0.0
            else:
                score = value
                failures.append(Failure("score", "score", f"`{self.score_command}` printed {value}; raise it.\n"
                                        + score_run.tail(20)))
        else:
            score = passed_objective / len(objective) if objective else 0.0
        return CodeEvaluation(
            score if viable else 0.0, viable, failures, [],
            guard_passed=sum(o.passed for o in guard), guard_total=len(guard),
            objective_passed=passed_objective, objective_total=len(objective), seconds=elapsed,
            note=f"{shlex.join(command[3:])}",
        )
