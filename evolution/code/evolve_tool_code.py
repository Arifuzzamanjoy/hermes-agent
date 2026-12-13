"""Evolve a Hermes Agent tool's implementation code.

Point it at a tool (or a file) and at what should get better: objective
tests that fail today (``--objective-tests``) or a command that prints a
score (``--score-command``). Candidates come from an LLM that edits the file;
each one must pass the static gates (``evolution.code.gates``) and then all
of the tool's own tests in a throwaway copy of the checkout. The winner is
evaluated a second time to rule out a flaky pass, can be checked with your
full test suite (``--full-test-command``), and is written as a patch. With
``--apply`` it is written into the working tree; nothing is ever committed.

Usage:
    python -m evolution.code.evolve_tool_code --tool read_file --objective-tests repro/test_read_file_bug.py
    python -m evolution.code.evolve_tool_code --file tools/file_tools.py --score-command "python bench.py" \\
        --engine darwinian --iterations 8
"""

from __future__ import annotations

import difflib
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table

from evolution.code.engines import ENGINES, CodeProblem, EngineUnavailable
from evolution.code.evaluate import CodeEvaluator, find_tests
from evolution.code.gates import StaticGate
from evolution.code.mutator import LLMMutator
from evolution.core.config import resolve_hermes_agent_path
from evolution.core.llm import LLMBudget, LLMClient
from evolution.core.sandbox import CommandGate

console = Console()


@dataclass
class CodeRunSettings:
    engine: str = "builtin"
    iterations: int = 6
    parents_per_iteration: int = 2
    failures_per_mutation: int = 3
    optimizer_model: str = "openai/gpt-4.1"
    max_llm_calls: Optional[int] = 40
    seed: int = 0
    max_growth: float = 0.3
    test_timeout: float = 600
    python: str = sys.executable


def locate(repo: Path, tool: Optional[str], file: Optional[str]) -> str:
    if bool(tool) == bool(file):
        raise click.UsageError("give --tool or --file (exactly one)")
    if file:
        if not (repo / file).is_file():
            raise click.UsageError(f"{file} is not a file in {repo}")
        return file
    from evolution.tools.tool_catalog import extract_tools

    tools, skipped = extract_tools(repo, [tool])
    if not tools:
        reason = skipped[0].reason if skipped else "not found"
        raise click.UsageError(f"tool {tool!r}: {reason}; pass --file instead")
    return tools[0].file


def resolve_objective_tests(repo: Path, paths: list[str], cwd: Optional[Path] = None) -> list[Path]:
    """Find each objective test: an absolute path as given, a relative one in the
    hermes-agent checkout first and then in the current folder."""
    cwd = Path.cwd() if cwd is None else Path(cwd)
    resolved = []
    for raw in paths:
        path = Path(raw).expanduser()
        tried = [path] if path.is_absolute() else [Path(repo) / path, cwd / path]
        found = next((t for t in tried if t.is_file()), None)
        if found is None:
            raise click.UsageError(f"objective test {raw} does not exist (looked in: "
                                   + ", ".join(str(t) for t in tried) + ")")
        resolved.append(found.resolve())
    return resolved


def evolve(
    tool: Optional[str] = None,
    file: Optional[str] = None,
    hermes_repo: Optional[str] = None,
    tests: Optional[list[str]] = None,
    every_importing_test: bool = False,
    objective_tests: Optional[list[str]] = None,
    score_command: Optional[str] = None,
    allow_imports: tuple[str, ...] = (),
    full_test_command: Optional[str] = None,
    settings: Optional[CodeRunSettings] = None,
    output_dir: Optional[str] = None,
    apply: bool = False,
    dry_run: bool = False,
) -> Optional[dict]:
    settings = settings or CodeRunSettings()
    if settings.engine not in ENGINES:
        raise click.UsageError(f"unknown engine {settings.engine!r} (choose from {', '.join(ENGINES)})")
    repo = resolve_hermes_agent_path(hermes_repo)
    console.print("\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving tool code\n")
    rel = locate(repo, tool, file)
    baseline = (repo / rel).read_text(encoding="utf-8")
    guard = list(tests) if tests else find_tests(repo, rel, every_importer=every_importing_test)
    console.print(f"  File: {rel} ({len(baseline.splitlines())} lines)")
    console.print(f"  Guard tests: {', '.join(guard) if guard else '[red]none found[/red]'}")
    if not guard:
        console.print("[red]✗ No tests import this module. Phase 4 only changes code whose own tests can catch a "
                      "regression; pass --tests to name them.[/red]")
        sys.exit(1)
    objective_paths = resolve_objective_tests(repo, objective_tests or [])

    gate = StaticGate(baseline, max_growth=settings.max_growth, allowed_imports=allow_imports)
    try:
        evaluator = CodeEvaluator(repo, rel, guard, gate, objective_tests=objective_paths,
                                  score_command=score_command, timeout=settings.test_timeout,
                                  python=settings.python)
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    console.print("\n[bold]Evaluating the unchanged file[/bold]")
    base_eval = evaluator.evaluate(baseline)
    console.print(f"  Guard tests: {base_eval.guard_passed}/{base_eval.guard_total} passed; "
                  f"objective score {base_eval.score:.3f}"
                  + (f" ({base_eval.objective_passed}/{base_eval.objective_total} tests)"
                     if objective_tests else ""))
    if not base_eval.viable:
        console.print("[red]✗ The tool's own tests (or the score command) already fail on the unchanged file, so "
                      "they cannot tell a good change from a bad one. Fix that first:[/red]")
        for f in [f for f in base_eval.failures if f.kind != "score"][:5]:
            console.print(f"    {f.id}: {f.detail[:300]}")
        sys.exit(1)
    if not base_eval.trainable:
        console.print("[yellow]Nothing to improve: every objective test already passes.[/yellow]")
        return None
    if dry_run:
        console.print("\n[bold green]DRY RUN — baseline checked; nothing evolved.[/bold green]")
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_dir) if output_dir else Path("output") / "code" / f"{timestamp}_{Path(rel).stem}"
    out.mkdir(parents=True, exist_ok=True)
    budget = LLMBudget(max_calls=settings.max_llm_calls)
    mutator = LLMMutator(LLMClient(settings.optimizer_model, budget, role="mutator"), rel)
    problem = CodeProblem(baseline, evaluator.evaluate, mutator, initial_evaluation=base_eval,
                          failures_per_mutation=settings.failures_per_mutation)
    engine = ENGINES[settings.engine]()
    console.print(f"\n[bold cyan]Running the {engine.name} engine[/bold cyan] "
                  f"({settings.iterations} iterations, budget {settings.max_llm_calls} LLM calls)\n")
    start = time.time()
    try:
        result = engine.run(problem, settings.iterations, settings.parents_per_iteration, settings.seed)
    except EngineUnavailable as e:
        console.print(f"[red]✗ {e}[/red]")
        sys.exit(2)
    elapsed = time.time() - start
    for c in result.candidates[1:]:
        mark = "✓" if c.viable else "·"
        detail = (f"score {c.score:.3f}" if c.viable else
                  (c.error or "; ".join((c.evaluation.gate_errors or [f.id for f in c.evaluation.failures
                                                                       if f.kind != "objective"])[:2])))
        console.print(f"  {mark} {c.id} (from {c.parent_id}): {c.summary[:80]} — {detail}")
    console.print(f"  Stopped: {result.stop_reason}")

    best = result.best()
    reasons: list[str] = []
    recheck = None
    if best.id == "c0":
        reasons.append("no candidate passed every gate and test with a higher score")
    elif best.score <= base_eval.score:
        reasons.append(f"best score {best.score:.3f} is not above the baseline {base_eval.score:.3f}")
    else:
        console.print(f"\n[bold]Re-checking {best.id} in a fresh copy[/bold]")
        recheck = evaluator.evaluate(best.source)
        if not recheck.viable or recheck.score < best.score:
            reasons.append(f"second run did not reproduce the result (viable={recheck.viable}, "
                           f"score {recheck.score:.3f})")
    full_note = None
    if not reasons and full_test_command:
        console.print(f"[bold]Running {full_test_command!r} with the evolved file[/bold]")
        ok, full_note = CommandGate(repo, full_test_command, settings.test_timeout).check({rel: best.source})
        console.print(f"  {full_note.splitlines()[0]}")
        if not ok:
            reasons.append(f"full test command: {full_note.splitlines()[0]}")
    accepted = not reasons

    table = Table(title=f"{rel}")
    for col in ("", "Baseline", "Evolved"):
        table.add_column(col)
    table.add_row("objective score", f"{base_eval.score:.3f}", f"{best.score:.3f}" if accepted else "-")
    table.add_row("guard tests", f"{base_eval.guard_passed}/{base_eval.guard_total}",
                  f"{best.evaluation.guard_passed}/{best.evaluation.guard_total}" if accepted else "-")
    console.print(table)

    lineage = [c.to_dict() for c in result.candidates]
    (out / "lineage.json").write_text(json.dumps(lineage, indent=2))
    patch = ""
    if accepted:
        patch = "".join(difflib.unified_diff(baseline.splitlines(keepends=True), best.source.splitlines(keepends=True),
                                             fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        (out / "tool_code.patch").write_text(patch)
        (out / Path(rel).name).write_text(best.source)
        if apply:
            (repo / rel).write_text(best.source, encoding="utf-8")
            console.print(f"  [green]Applied to {rel} in {repo} (not committed)[/green]")
        console.print(f"[bold green]✓ {best.id} improves {rel}.[/bold green] Patch: {out}/tool_code.patch")
    else:
        console.print("[yellow]⚠ Kept the baseline: " + " | ".join(reasons) + "[/yellow]")

    metrics = {
        "target": "tool_code", "file": rel, "tool": tool, "timestamp": timestamp, **asdict(settings),
        "guard_tests": guard, "objective_tests": objective_tests or [], "score_command": score_command,
        "accepted": accepted, "rejection_reasons": reasons, "best": best.id,
        "baseline_score": base_eval.score, "evolved_score": best.score if accepted else base_eval.score,
        "recheck": recheck.to_dict() if recheck else None, "full_test_result": full_note,
        "candidates": len(result.candidates) - 1, "viable_candidates": sum(c.viable for c in result.candidates[1:]),
        "stop_reason": result.stop_reason, "budget": budget.summary(), "elapsed_seconds": elapsed,
        "patch_lines": len(patch.splitlines()),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    console.print(f"\n  Output saved to {out}/")
    return metrics


@click.command()
@click.option("--tool", default=None, help="Tool name; its module is found through the registry")
@click.option("--file", default=None, help="Module path inside the hermes-agent checkout")
@click.option("--hermes-repo", default=None)
@click.option("--tests", "tests", multiple=True, help="Guard test paths (default: tests that import the module)")
@click.option("--every-importing-test", is_flag=True,
              help="Guard with every test that imports the module, not only test_<module>*.py")
@click.option("--objective-tests", multiple=True,
              help="Test files that should pass after the change (repeatable); relative paths are looked up "
                   "in the hermes-agent checkout, then in the current folder")
@click.option("--score-command", default=None, help="Command whose last output line is a score; higher is better")
@click.option("--engine", default="builtin", type=click.Choice(sorted(ENGINES)))
@click.option("--iterations", default=6, type=int)
@click.option("--parents-per-iteration", default=2, type=int)
@click.option("--failures-per-mutation", default=3, type=int)
@click.option("--optimizer-model", default="openai/gpt-4.1", help="Model that writes the edits")
@click.option("--max-llm-calls", default=40, type=int)
@click.option("--max-growth", default=0.3, type=float)
@click.option("--allow-import", "allow_imports", multiple=True, help="Module a candidate may newly import")
@click.option("--test-timeout", default=600, type=float)
@click.option("--python", default=sys.executable, show_default=True,
              help="Interpreter for the tests: one with hermes-agent's dependencies installed")
@click.option("--full-test-command", default=None, help="Command that must also pass with the winner")
@click.option("--seed", default=0, type=int)
@click.option("--output-dir", default=None)
@click.option("--apply", is_flag=True, help="Write an accepted result into the checkout's working tree")
@click.option("--dry-run", is_flag=True, help="Find the file and tests and check the baseline, then stop")
def main(tool, file, hermes_repo, tests, every_importing_test, objective_tests, score_command, allow_imports,
         full_test_command, output_dir, apply, dry_run, **settings):
    """Evolve a Hermes Agent tool's implementation code."""
    evolve(tool=tool, file=file, hermes_repo=hermes_repo, tests=list(tests) or None,
           every_importing_test=every_importing_test,
           objective_tests=list(objective_tests) or None, score_command=score_command, allow_imports=allow_imports,
           full_test_command=full_test_command, settings=CodeRunSettings(**settings), output_dir=output_dir,
           apply=apply, dry_run=dry_run)


if __name__ == "__main__":
    main()
