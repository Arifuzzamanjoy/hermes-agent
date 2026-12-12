"""Evolve a Hermes Agent skill with GEPA, MIPROv2 or TextGrad.

Every backend gets the same dataset split, the same LLM-call budget, the same
LLM judge and the same full-file constraint gate, and the result is scored on
the holdout split by that judge, so runs with different backends compare.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --optimizer gepa
    python -m evolution.skills.evolve_skill --skill arxiv --optimizer textgrad --max-llm-calls 300
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset-path datasets/skills/arxiv/
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import click
from rich.console import Console
from rich.table import Table

from evolution.core.config import EvolutionConfig, resolve_hermes_agent_path
from evolution.core.constraints import ConstraintValidator
from evolution.core.dataset_builder import EvalDataset, GoldenDatasetLoader, SyntheticDatasetBuilder
from evolution.core.external_importers import build_dataset_from_external
from evolution.core.judge import SkillJudge
from evolution.core.llm import LLMBudget, LLMClient
from evolution.core.optimizers.base import OptimizeResult, SkillOptimizer
from evolution.skills.skill_module import find_skill, load_skill, reassemble_skill

console = Console()

OPTIMIZERS = ("gepa", "miprov2", "textgrad")


@dataclass(frozen=True)
class RunSettings:
    """Everything that decides how one optimization run behaves."""

    optimizer: str = "gepa"
    iterations: int = 10
    optimizer_model: str = "openai/gpt-4.1"
    eval_model: str = "openai/gpt-4.1-mini"
    judge_model: Optional[str] = None  # default: eval_model
    max_llm_calls: Optional[int] = 300
    batch_size: int = 3
    seed: int = 0
    textgrad_mode: str = "auto"
    num_threads: int = 1

    @property
    def judge(self) -> str:
        return self.judge_model or self.eval_model

    def role_models(self) -> dict[str, str]:
        """Which model each budget role ran on, for pricing token counts."""
        return {
            "forward": self.eval_model,
            "forward+reflection": self.eval_model,
            "reflection": self.optimizer_model,
            "critique": self.optimizer_model,
            "rewrite": self.optimizer_model,
            "judge": self.judge,
        }


@dataclass
class RunOutcome:
    settings: RunSettings
    result: OptimizeResult
    evolved_body: str
    elapsed_seconds: float


# ── Dataset ────────────────────────────────────────────────────────────────

def default_dataset_dir(skill_name: str) -> Path:
    return Path("datasets") / "skills" / skill_name


def build_dataset(config: EvolutionConfig, skill: dict, skill_name: str, eval_source: str,
                  dataset_path: Optional[str], seed: int, regenerate: bool = False) -> EvalDataset:
    """Load or build the eval dataset.

    ``--dataset-path`` is honoured for every source: with ``synthetic`` it is
    where the generated set is saved, and an existing set there is reused (so
    repeated runs and different backends score on the same examples) unless
    ``regenerate`` is set.
    """
    path = Path(dataset_path) if dataset_path else None

    if eval_source == "golden":
        if not path:
            raise click.UsageError("--eval-source golden needs --dataset-path")
        dataset = GoldenDatasetLoader.load(path, seed=seed)
        console.print(f"  Loaded golden dataset: {len(dataset.all_examples)} examples")
        return dataset

    if eval_source == "sessiondb":
        dataset = build_dataset_from_external(
            skill_name=skill_name,
            skill_text=skill["raw"],
            sources=["claude-code", "copilot", "hermes"],
            output_path=path or default_dataset_dir(skill_name),
            model=config.eval_model,
        )
        if not dataset.all_examples:
            console.print("[red]✗ No relevant examples found from session history[/red]")
            sys.exit(1)
        console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
        return dataset

    save_path = path or default_dataset_dir(skill_name)
    if (save_path / "train.jsonl").exists() and not regenerate:
        dataset = EvalDataset.load(save_path)
        console.print(f"  Reusing dataset at {save_path}/ ({len(dataset.all_examples)} examples; "
                      "--regenerate-dataset to replace it)")
        return dataset
    dataset = SyntheticDatasetBuilder(config).generate(artifact_text=skill["raw"], artifact_type="skill",
                                                       seed=seed)
    dataset.save(save_path)
    console.print(f"  Generated {len(dataset.all_examples)} synthetic examples, saved to {save_path}/")
    return dataset


# ── Backends ───────────────────────────────────────────────────────────────

def make_gate(validator: ConstraintValidator, skill: dict) -> Callable[[str], list[str]]:
    """Hard gate on the reassembled file, so frontmatter and size are checked too."""

    def gate(candidate_body: str) -> list[str]:
        results = validator.validate_all(
            reassemble_skill(skill["frontmatter"], candidate_body), "skill", baseline_text=skill["raw"],
        )
        return [f"{r.constraint_name}: {r.message}" for r in results if not r.passed]

    return gate


def rewrite_token_limit(body: str, max_growth: float) -> int:
    """Room for the rewriter to return the whole (possibly grown) body."""
    return max(4096, int(len(body) * (1 + max_growth) / 3) + 1024)


def build_optimizer(settings: RunSettings, config: EvolutionConfig, skill: dict, budget: LLMBudget,
                    gate: Callable[[str], list[str]], log_dir: Path) -> SkillOptimizer:
    judge = SkillJudge(LLMClient(settings.judge, budget, role="judge"))
    rewrite_tokens = rewrite_token_limit(skill["body"], config.max_prompt_growth)

    if settings.optimizer == "textgrad":
        from evolution.core.optimizers.textgrad_backend import TextGradOptimizer, TextGradSettings

        return TextGradOptimizer(
            skill_name=skill["name"] or skill["path"].parent.name,
            forward=LLMClient(settings.eval_model, budget, role="forward"),
            critic=LLMClient(settings.optimizer_model, budget, role="critique"),
            optimizer=LLMClient(settings.optimizer_model, budget, role="rewrite", max_tokens=rewrite_tokens),
            judge=judge,
            gate=gate,
            max_chars=config.max_skill_size,
            max_growth=config.max_prompt_growth,
            log_dir=log_dir,
            settings=TextGradSettings(steps=settings.iterations, batch_size=settings.batch_size,
                                      seed=settings.seed, mode=settings.textgrad_mode),
        )

    if settings.optimizer in ("gepa", "miprov2"):
        import dspy

        from evolution.core.optimizers.dspy_backend import DSPyOptimizer

        # cache=False: a cached reply would cost nothing but still count against the budget,
        # and would make seeds look less different than they are.
        forward_lm = dspy.LM(settings.eval_model, cache=False, temperature=0.0, max_tokens=4096)
        reflection_lm = dspy.LM(settings.optimizer_model, cache=False, temperature=1.0,
                                max_tokens=rewrite_tokens)
        return DSPyOptimizer(
            name=settings.optimizer,
            forward_lm=forward_lm,
            reflection_lm=reflection_lm,
            judge=judge,
            budget=budget,
            gate=gate,
            iterations=settings.iterations,
            seed=settings.seed,
            minibatch_size=settings.batch_size,
            num_threads=settings.num_threads,
            log_dir=str(log_dir),
        )

    raise click.UsageError(f"unknown optimizer {settings.optimizer!r} (choose from {', '.join(OPTIMIZERS)})")


def run_optimizer(settings: RunSettings, config: EvolutionConfig, skill: dict, dataset: EvalDataset,
                  validator: ConstraintValidator, log_dir: Path) -> RunOutcome:
    budget = LLMBudget(max_calls=settings.max_llm_calls)
    if log_dir.exists() and any(log_dir.iterdir()):
        # GEPA resumes from a gepa_state.bin it finds in its log dir; a rerun into the
        # same output directory must start fresh, not continue the old run's search.
        log_dir = log_dir.with_name(f"{log_dir.name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    backend = build_optimizer(settings, config, skill, budget, make_gate(validator, skill), log_dir)
    start = time.time()
    result = backend.optimize(skill["body"], dataset.train, dataset.val)
    elapsed = time.time() - start
    if not result.budget:
        result.budget = budget.summary()
    return RunOutcome(settings, result, result.evolved_body, elapsed)


# ── Holdout ────────────────────────────────────────────────────────────────

def score_holdout(bodies: dict[str, str], holdout: list, eval_model: str, judge_model: str,
                  ) -> tuple[dict[str, list[float]], dict]:
    """Score each body on every holdout example with the shared LLM judge.

    Holdout scoring has its own budget, so it never eats the optimization
    budget; the returned summary says what it cost.
    """
    budget = LLMBudget()
    forward = LLMClient(eval_model, budget, role="forward")
    judge = SkillJudge(LLMClient(judge_model, budget, role="judge"))
    scores: dict[str, list[float]] = {label: [] for label in bodies}
    for ex in holdout:
        for label, body in bodies.items():
            output = forward.complete(ex.task_input, system_prompt=body)
            scores[label].append(judge.score(ex.task_input, ex.expected_behavior, output, body).composite)
    return scores, budget.summary()


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _print_history(result: OptimizeResult) -> None:
    for h in result.history:
        mark = "[green]✓[/green]" if h.accepted else "[dim]·[/dim]"
        val = f" val={h.val_score:.3f}" if h.val_score is not None else ""
        console.print(f"  {mark} {h.step}: {h.reason}{val}")
    console.print(f"  Val score: {result.baseline_val_score:.3f} → {result.best_val_score:.3f} "
                  f"({result.stopped_reason})")


def _print_constraints(results) -> bool:
    all_pass = True
    for c in results:
        icon, color = ("✓", "green") if c.passed else ("✗", "red")
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        all_pass = all_pass and c.passed
    return all_pass


# ── Main entry ─────────────────────────────────────────────────────────────

def evolve(
    skill_name: str,
    iterations: int = 10,
    eval_source: str = "synthetic",
    dataset_path: Optional[str] = None,
    optimizer_model: str = "openai/gpt-4.1",
    eval_model: str = "openai/gpt-4.1-mini",
    hermes_repo: Optional[str] = None,
    run_tests: bool = False,
    dry_run: bool = False,
    optimizer: str = "gepa",
    judge_model: Optional[str] = None,
    max_llm_calls: Optional[int] = 300,
    batch_size: int = 3,
    seed: int = 0,
    textgrad_mode: str = "auto",
    eval_size: Optional[int] = None,
    regenerate_dataset: bool = False,
    num_threads: int = 1,
    output_dir: Optional[str] = None,
) -> Optional[dict]:
    """Run one optimization and return its metrics (also written to metrics.json)."""
    if optimizer not in OPTIMIZERS:
        raise click.UsageError(f"unknown optimizer {optimizer!r} (choose from {', '.join(OPTIMIZERS)})")

    config = EvolutionConfig(
        hermes_agent_path=resolve_hermes_agent_path(hermes_repo),
        iterations=iterations,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        judge_model=eval_model,  # model used for synthetic dataset generation
        run_pytest=run_tests,
    )
    if eval_size:
        config.eval_dataset_size = eval_size
    settings = RunSettings(
        optimizer=optimizer, iterations=iterations, optimizer_model=optimizer_model, eval_model=eval_model,
        judge_model=judge_model, max_llm_calls=max_llm_calls, batch_size=batch_size, seed=seed,
        textgrad_mode=textgrad_mode, num_threads=num_threads,
    )

    # ── 1. Find and load the skill ──────────────────────────────────────
    console.print(f"\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving skill: [bold]{skill_name}[/bold]\n")
    skill_path = find_skill(skill_name, config.hermes_agent_path)
    if not skill_path:
        console.print(f"[red]✗ Skill '{skill_name}' not found in {config.hermes_agent_path / 'skills'}[/red]")
        sys.exit(1)
    skill = load_skill(skill_path)
    console.print(f"  Loaded: {skill_path.relative_to(config.hermes_agent_path)}")
    console.print(f"  Name: {skill['name']}")
    console.print(f"  Size: {len(skill['raw']):,} chars")
    console.print(f"  Description: {skill['description'][:80]}...")

    if dry_run:
        console.print("\n[bold green]DRY RUN — setup validated successfully.[/bold green]")
        console.print(f"  Would build or load the eval dataset (source: {eval_source})")
        console.print(f"  Would run {optimizer} (budget {max_llm_calls} LLM calls)")
        console.print("  Would validate constraints and save the evolved skill for review")
        return None

    # ── 2. Dataset ──────────────────────────────────────────────────────
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")
    dataset = build_dataset(config, skill, skill_name, eval_source, dataset_path, seed, regenerate_dataset)
    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")
    if not dataset.train or not dataset.val:
        console.print("[red]✗ The dataset needs at least one train and one val example[/red]")
        sys.exit(1)

    # ── 3. Baseline constraints ─────────────────────────────────────────
    console.print("\n[bold]Validating baseline constraints[/bold]")
    validator = ConstraintValidator(config)
    if not _print_constraints(validator.validate_all(skill["raw"], "skill")):
        console.print("[yellow]⚠ Baseline skill has constraint violations — proceeding anyway[/yellow]")

    # ── 4. Optimize ─────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_dir) if output_dir else Path("output") / skill_name / f"{timestamp}_{optimizer}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    console.print(f"\n[bold cyan]Running {optimizer}[/bold cyan] (optimizer model {optimizer_model}, "
                  f"agent model {eval_model}, judge {settings.judge}, budget {max_llm_calls} LLM calls)\n")
    outcome = run_optimizer(settings, config, skill, dataset, validator, out / f"{optimizer}_logs")
    _print_history(outcome.result)
    console.print(f"\n  Optimization completed in {outcome.elapsed_seconds:.1f}s")
    evolved_body = outcome.evolved_body
    evolved_full = reassemble_skill(skill["frontmatter"], evolved_body)

    # ── 5. Validate evolved skill (full file) ───────────────────────────
    console.print("\n[bold]Validating evolved skill[/bold]")
    constraints_passed = _print_constraints(
        validator.validate_all(evolved_full, "skill", baseline_text=skill["raw"]))
    if not constraints_passed:
        console.print("[red]✗ Evolved skill FAILED constraints — keeping the baseline[/red]")
        (out / "evolved_FAILED.md").write_text(evolved_full)
        evolved_body, evolved_full = skill["body"], skill["raw"]

    # ── 6. Holdout ──────────────────────────────────────────────────────
    console.print(f"\n[bold]Evaluating on holdout set ({len(dataset.holdout)} examples)[/bold]")
    unchanged = evolved_body.strip() == skill["body"].strip()
    bodies = {"baseline": skill["body"]} if unchanged else {"baseline": skill["body"], "evolved": evolved_body}
    holdout_scores, holdout_budget = score_holdout(bodies, dataset.holdout, eval_model, settings.judge)
    holdout_scores.setdefault("evolved", list(holdout_scores["baseline"]))
    avg_baseline, avg_evolved = _mean(holdout_scores["baseline"]), _mean(holdout_scores["evolved"])
    improvement = avg_evolved - avg_baseline

    # ── 7. Report ───────────────────────────────────────────────────────
    budget = outcome.result.budget
    table = Table(title="Evolution Results")
    for name, justify in (("Metric", "left"), ("Baseline", "right"), ("Evolved", "right"), ("Change", "right")):
        table.add_column(name, justify=justify, style="bold" if name == "Metric" else None)
    color = "green" if improvement > 0 else "red"
    table.add_row("Holdout score", f"{avg_baseline:.3f}", f"{avg_evolved:.3f}", f"[{color}]{improvement:+.3f}[/{color}]")
    table.add_row("Skill size", f"{len(skill['body']):,} chars", f"{len(evolved_body):,} chars",
                  f"{len(evolved_body) - len(skill['body']):+,} chars")
    table.add_row("Time", "", f"{outcome.elapsed_seconds:.1f}s", "")
    table.add_row("LLM calls (opt)", "", f"{budget.get('llm_calls', 0):,}", "")
    table.add_row("Tokens in/out (opt)", "",
                  f"{budget.get('prompt_tokens', 0):,} / {budget.get('completion_tokens', 0):,}", "")
    console.print()
    console.print(table)

    # ── 8. Save ─────────────────────────────────────────────────────────
    (out / "evolved_skill.md").write_text(evolved_full)
    (out / "baseline_skill.md").write_text(skill["raw"])
    metrics = {
        "skill_name": skill_name,
        "timestamp": timestamp,
        **asdict(settings),
        "judge_model": settings.judge,
        "role_models": settings.role_models(),
        "baseline_score": avg_baseline,
        "evolved_score": avg_evolved,
        "improvement": improvement,
        "holdout_scores": holdout_scores,
        "holdout_metric": "llm_judge",
        "holdout_budget": holdout_budget,
        "baseline_size": len(skill["body"]),
        "evolved_size": len(evolved_body),
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        "holdout_examples": len(dataset.holdout),
        "elapsed_seconds": outcome.elapsed_seconds,
        "constraints_passed": constraints_passed,
        "optimization_budget": budget,
        "optimization": outcome.result.to_dict(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    console.print(f"\n  Output saved to {out}/")

    if improvement > 0:
        console.print(f"\n[bold green]✓ Holdout score improved by {improvement:+.3f}[/bold green]")
        console.print(f"  Review the diff: diff {out}/baseline_skill.md {out}/evolved_skill.md")
    else:
        console.print(f"\n[yellow]⚠ Evolution did not improve the holdout score (change: {improvement:+.3f})[/yellow]")
    return metrics


@click.command()
@click.option("--skill", required=True, help="Name of the skill to evolve")
@click.option("--optimizer", "optimizer", default="gepa", type=click.Choice(OPTIMIZERS),
              help="Backend: gepa or miprov2 (DSPy), or textgrad (pip install -e '.[textgrad]')")
@click.option("--iterations", default=10, help="TextGrad steps (GEPA and MIPROv2 are bounded by --max-llm-calls)")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None,
              help="Dataset directory: loaded for golden, saved to (and reused) for synthetic and sessiondb")
@click.option("--eval-size", default=None, type=int, help="Synthetic examples to generate (default 40: 20/10/10)")
@click.option("--regenerate-dataset", is_flag=True, help="Regenerate a synthetic dataset that already exists")
@click.option("--optimizer-model", default="openai/gpt-4.1", help="Model that critiques and rewrites the skill")
@click.option("--eval-model", default="openai/gpt-4.1-mini", help="Model that runs the skill as the agent")
@click.option("--judge-model", default=None, help="Model for LLM-judge scoring (default: --eval-model)")
@click.option("--max-llm-calls", default=300, type=int, help="LLM-call budget for the optimization phase")
@click.option("--batch-size", default=3, type=int, help="Training tasks per step (TextGrad) or reflection minibatch (GEPA)")
@click.option("--textgrad-mode", default="auto", type=click.Choice(["auto", "whole", "sections"]),
              help="TextGrad: rewrite the whole body, one ## section per step, or auto (sections above 8,000 chars)")
@click.option("--num-threads", default=1, type=int, help="Parallel evaluations for GEPA and MIPROv2")
@click.option("--seed", default=0, type=int, help="Seed for the dataset split and sampling")
@click.option("--output-dir", default=None, help="Where to write results (default output/<skill>/<time>_<optimizer>_s<seed>)")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
@click.option("--run-tests", is_flag=True, help="Run full pytest suite as constraint gate")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
def main(skill, optimizer, iterations, eval_source, dataset_path, eval_size, regenerate_dataset, optimizer_model,
         eval_model, judge_model, max_llm_calls, batch_size, textgrad_mode, num_threads, seed, output_dir,
         hermes_repo, run_tests, dry_run):
    """Evolve a Hermes Agent skill with GEPA, MIPROv2 or TextGrad."""
    evolve(
        skill_name=skill, iterations=iterations, eval_source=eval_source, dataset_path=dataset_path,
        optimizer_model=optimizer_model, eval_model=eval_model, hermes_repo=hermes_repo, run_tests=run_tests,
        dry_run=dry_run, optimizer=optimizer, judge_model=judge_model, max_llm_calls=max_llm_calls,
        batch_size=batch_size, seed=seed, textgrad_mode=textgrad_mode, eval_size=eval_size,
        regenerate_dataset=regenerate_dataset, num_threads=num_threads, output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
