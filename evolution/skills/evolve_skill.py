"""Evolve a Hermes Agent skill using DSPy + GEPA.

Usage:
    python -m evolution.skills.evolve_skill --skill github-code-review --iterations 10
    python -m evolution.skills.evolve_skill --skill arxiv --eval-source golden --dataset datasets/skills/arxiv/
"""

import json
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

import click
import dspy
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evolution.core.config import EvolutionConfig, resolve_hermes_agent_path
from evolution.core.dataset_builder import SyntheticDatasetBuilder, EvalDataset, GoldenDatasetLoader
from evolution.core.external_importers import build_dataset_from_external
from evolution.core.fitness import skill_fitness_metric, LLMJudge, FitnessScore
from evolution.core.constraints import ConstraintValidator
from evolution.core.judge import SkillJudge
from evolution.core.llm import LLMBudget, LLMClient
from evolution.skills.skill_module import (
    SkillModule,
    load_skill,
    find_skill,
    reassemble_skill,
)

console = Console()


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
):
    """Main evolution function — orchestrates the full optimization loop."""

    config = EvolutionConfig(
        hermes_agent_path=resolve_hermes_agent_path(hermes_repo),
        iterations=iterations,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        judge_model=eval_model,  # Use same model for dataset generation
        run_pytest=run_tests,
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
        console.print(f"\n[bold green]DRY RUN — setup validated successfully.[/bold green]")
        console.print(f"  Would generate eval dataset (source: {eval_source})")
        console.print(f"  Would run {optimizer} optimization ({iterations} iterations)")
        console.print(f"  Would validate constraints and create PR")
        return

    # ── 2. Build or load evaluation dataset ─────────────────────────────
    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")

    if eval_source == "golden" and dataset_path:
        dataset = GoldenDatasetLoader.load(Path(dataset_path), seed=seed)
        console.print(f"  Loaded golden dataset: {len(dataset.all_examples)} examples")
    elif eval_source == "sessiondb":
        save_path = Path(dataset_path) if dataset_path else Path("datasets") / "skills" / skill_name
        dataset = build_dataset_from_external(
            skill_name=skill_name,
            skill_text=skill["raw"],
            sources=["claude-code", "copilot", "hermes"],
            output_path=save_path,
            model=eval_model,
        )
        if not dataset.all_examples:
            console.print("[red]✗ No relevant examples found from session history[/red]")
            sys.exit(1)
        console.print(f"  Mined {len(dataset.all_examples)} examples from session history")
    elif eval_source == "synthetic":
        builder = SyntheticDatasetBuilder(config)
        dataset = builder.generate(
            artifact_text=skill["raw"],
            artifact_type="skill",
            seed=seed,
        )
        # Save for reuse
        save_path = Path("datasets") / "skills" / skill_name
        dataset.save(save_path)
        console.print(f"  Generated {len(dataset.all_examples)} synthetic examples")
        console.print(f"  Saved to {save_path}/")
    elif dataset_path:
        dataset = EvalDataset.load(Path(dataset_path))
        console.print(f"  Loaded dataset: {len(dataset.all_examples)} examples")
    else:
        console.print("[red]✗ Specify --dataset-path or use --eval-source synthetic[/red]")
        sys.exit(1)

    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")

    # ── 3. Validate constraints on baseline ─────────────────────────────
    console.print(f"\n[bold]Validating baseline constraints[/bold]")
    validator = ConstraintValidator(config)
    baseline_constraints = validator.validate_all(skill["raw"], "skill")
    all_pass = True
    for c in baseline_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    if not all_pass:
        console.print("[yellow]⚠ Baseline skill has constraint violations — proceeding anyway[/yellow]")

    # ── 4–5. Optimize ───────────────────────────────────────────────────
    console.print(f"\n[bold]Configuring optimizer[/bold]")
    console.print(f"  Optimizer: {optimizer} ({iterations} iterations)")
    console.print(f"  Optimizer model: {optimizer_model}")
    console.print(f"  Eval model: {eval_model}")

    start_time = time.time()
    if optimizer == "textgrad":
        evolved_body, score_holdout, run_extra = _optimize_textgrad(
            config, skill, dataset, validator,
            judge_model=judge_model or eval_model,
            max_llm_calls=max_llm_calls,
            batch_size=batch_size,
            seed=seed,
            log_dir=Path("output") / skill_name / "textgrad_logs",
        )
    else:
        evolved_body, score_holdout, run_extra = _optimize_dspy(skill, dataset, iterations, eval_model)
    elapsed = time.time() - start_time
    console.print(f"\n  Optimization completed in {elapsed:.1f}s")

    # ── 6. Reassemble evolved skill ─────────────────────────────────────
    evolved_full = reassemble_skill(skill["frontmatter"], evolved_body)

    # ── 7. Validate evolved skill (full file, so frontmatter is checked) ─
    console.print(f"\n[bold]Validating evolved skill[/bold]")
    evolved_constraints = validator.validate_all(evolved_full, "skill", baseline_text=skill["raw"])
    all_pass = True
    for c in evolved_constraints:
        icon = "✓" if c.passed else "✗"
        color = "green" if c.passed else "red"
        console.print(f"  [{color}]{icon} {c.constraint_name}[/{color}]: {c.message}")
        if not c.passed:
            all_pass = False

    if not all_pass:
        console.print("[red]✗ Evolved skill FAILED constraints — not deploying[/red]")
        # Still save for inspection
        output_path = Path("output") / skill_name / "evolved_FAILED.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(evolved_full)
        console.print(f"  Saved failed variant to {output_path}")
        return

    # ── 8. Evaluate on holdout set ──────────────────────────────────────
    console.print(f"\n[bold]Evaluating on holdout set ({len(dataset.holdout)} examples)[/bold]")
    baseline_scores, evolved_scores = score_holdout(evolved_body)

    avg_baseline = sum(baseline_scores) / max(1, len(baseline_scores))
    avg_evolved = sum(evolved_scores) / max(1, len(evolved_scores))
    improvement = avg_evolved - avg_baseline

    # ── 9. Report results ───────────────────────────────────────────────
    table = Table(title="Evolution Results")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Evolved", justify="right")
    table.add_column("Change", justify="right")

    change_color = "green" if improvement > 0 else "red"
    table.add_row(
        "Holdout Score",
        f"{avg_baseline:.3f}",
        f"{avg_evolved:.3f}",
        f"[{change_color}]{improvement:+.3f}[/{change_color}]",
    )
    table.add_row(
        "Skill Size",
        f"{len(skill['body']):,} chars",
        f"{len(evolved_body):,} chars",
        f"{len(evolved_body) - len(skill['body']):+,} chars",
    )
    table.add_row("Time", "", f"{elapsed:.1f}s", "")
    table.add_row("Iterations", "", str(iterations), "")
    if "optimization_budget" in run_extra:
        b = run_extra["optimization_budget"]
        table.add_row("LLM calls (opt)", "", f"{b['llm_calls']:,}", "")
        table.add_row("Tokens in/out (opt)", "", f"{b['prompt_tokens']:,} / {b['completion_tokens']:,}", "")

    console.print()
    console.print(table)

    # ── 10. Save output ─────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("output") / skill_name / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save evolved skill
    (output_dir / "evolved_skill.md").write_text(evolved_full)

    # Save baseline for comparison
    (output_dir / "baseline_skill.md").write_text(skill["raw"])

    # Save metrics
    metrics = {
        "skill_name": skill_name,
        "timestamp": timestamp,
        "iterations": iterations,
        "optimizer_model": optimizer_model,
        "eval_model": eval_model,
        "baseline_score": avg_baseline,
        "evolved_score": avg_evolved,
        "improvement": improvement,
        "baseline_size": len(skill["body"]),
        "evolved_size": len(evolved_body),
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        "holdout_examples": len(dataset.holdout),
        "elapsed_seconds": elapsed,
        "constraints_passed": all_pass,
        "optimizer": optimizer,
        "seed": seed,
        **run_extra,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    console.print(f"\n  Output saved to {output_dir}/")

    if improvement > 0:
        console.print(f"\n[bold green]✓ Evolution improved skill by {improvement:+.3f} ({improvement/max(0.001, avg_baseline)*100:+.1f}%)[/bold green]")
        console.print(f"  Review the diff: diff {output_dir}/baseline_skill.md {output_dir}/evolved_skill.md")
    else:
        console.print(f"\n[yellow]⚠ Evolution did not improve skill (change: {improvement:+.3f})[/yellow]")
        console.print("  Try: more iterations, better eval dataset, or different optimizer model")


def _optimize_dspy(skill: dict, dataset: EvalDataset, iterations: int, eval_model: str):
    """The existing DSPy path: GEPA, falling back to MIPROv2, scored by keyword overlap."""
    lm = dspy.LM(eval_model)
    dspy.configure(lm=lm)
    baseline_module = SkillModule(skill["body"])
    trainset = dataset.to_dspy_examples("train")
    valset = dataset.to_dspy_examples("val")

    console.print(f"\n[bold cyan]Running GEPA optimization ({iterations} iterations)...[/bold cyan]\n")
    try:
        optimizer = dspy.GEPA(
            metric=skill_fitness_metric,
            max_steps=iterations,
        )

        optimized_module = optimizer.compile(
            baseline_module,
            trainset=trainset,
            valset=valset,
        )
    except Exception as e:
        # Fall back to MIPROv2 if GEPA isn't available in this DSPy version
        console.print(f"[yellow]GEPA not available ({e}), falling back to MIPROv2[/yellow]")
        optimizer = dspy.MIPROv2(
            metric=skill_fitness_metric,
            auto="light",
        )
        optimized_module = optimizer.compile(
            baseline_module,
            trainset=trainset,
        )

    def score_holdout(evolved_body: str):
        baseline_scores, evolved_scores = [], []
        for ex in dataset.to_dspy_examples("holdout"):
            with dspy.context(lm=lm):
                baseline_scores.append(skill_fitness_metric(ex, baseline_module(task_input=ex.task_input)))
                evolved_scores.append(skill_fitness_metric(ex, optimized_module(task_input=ex.task_input)))
        return baseline_scores, evolved_scores

    return optimized_module.skill_text, score_holdout, {"holdout_metric": "keyword_overlap"}


def _optimize_textgrad(config: EvolutionConfig, skill: dict, dataset: EvalDataset,
                       validator: ConstraintValidator, judge_model: str,
                       max_llm_calls: Optional[int], batch_size: int, seed: int, log_dir: Path):
    """TextGrad over the skill body, gated on the full file and scored by the LLM judge."""
    from evolution.core.optimizers.textgrad_backend import TextGradOptimizer, TextGradSettings

    budget = LLMBudget(max_calls=max_llm_calls)
    rewrite_tokens = max(4096, int(len(skill["body"]) * (1 + config.max_prompt_growth) / 3) + 1024)

    def gate(candidate_body: str) -> list[str]:
        results = validator.validate_all(
            reassemble_skill(skill["frontmatter"], candidate_body), "skill", baseline_text=skill["raw"],
        )
        return [f"{r.constraint_name}: {r.message}" for r in results if not r.passed]

    backend = TextGradOptimizer(
        skill_name=skill["name"] or skill["path"].parent.name,
        forward=LLMClient(config.eval_model, budget, role="forward"),
        critic=LLMClient(config.optimizer_model, budget, role="critique"),
        optimizer=LLMClient(config.optimizer_model, budget, role="rewrite", max_tokens=rewrite_tokens),
        judge=SkillJudge(LLMClient(judge_model, budget, role="judge")),
        gate=gate,
        max_chars=config.max_skill_size,
        max_growth=config.max_prompt_growth,
        log_dir=log_dir,
        settings=TextGradSettings(steps=config.iterations, batch_size=batch_size, seed=seed),
    )

    console.print(f"\n[bold cyan]Running TextGrad optimization ({config.iterations} steps, "
                  f"batch {batch_size}, budget {max_llm_calls} LLM calls)...[/bold cyan]\n")
    result = backend.optimize(skill["body"], dataset.train, dataset.val)
    for h in result.history:
        mark = "[green]✓[/green]" if h.accepted else "[dim]·[/dim]"
        val = f" val={h.val_score:.3f}" if h.val_score is not None else ""
        console.print(f"  {mark} step {h.step}: {h.reason}{val}")
    console.print(f"  Val score: {result.baseline_val_score:.3f} → {result.best_val_score:.3f} "
                  f"({result.stopped_reason})")

    # Holdout scoring has its own counter so it never eats the optimization budget.
    holdout_budget = LLMBudget()
    holdout_forward = LLMClient(config.eval_model, holdout_budget, role="forward")
    holdout_judge = SkillJudge(LLMClient(judge_model, holdout_budget, role="judge"))

    def score_holdout(evolved_body: str):
        baseline_scores, evolved_scores = [], []
        for ex in dataset.holdout:
            for body, scores in ((skill["body"], baseline_scores), (evolved_body, evolved_scores)):
                output = holdout_forward.complete(ex.task_input, system_prompt=body)
                scores.append(holdout_judge.score(ex.task_input, ex.expected_behavior, output, body).composite)
        extra["holdout_budget"] = holdout_budget.summary()
        return baseline_scores, evolved_scores

    extra = {
        "holdout_metric": "llm_judge",
        "judge_model": judge_model,
        "batch_size": batch_size,
        "optimization_budget": result.budget,
        "textgrad": result.to_dict(),
    }
    return result.evolved_body, score_holdout, extra


@click.command()
@click.option("--skill", required=True, help="Name of the skill to evolve")
@click.option("--iterations", default=10, help="Number of optimizer iterations (GEPA steps or TextGrad steps)")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden", "sessiondb"]),
              help="Source for evaluation dataset")
@click.option("--dataset-path", default=None, help="Path to existing eval dataset (JSONL)")
@click.option("--optimizer-model", default="openai/gpt-4.1", help="Model for GEPA reflections")
@click.option("--eval-model", default="openai/gpt-4.1-mini", help="Model for evaluations")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
@click.option("--run-tests", is_flag=True, help="Run full pytest suite as constraint gate")
@click.option("--dry-run", is_flag=True, help="Validate setup without running optimization")
@click.option("--optimizer", "optimizer", default="gepa", type=click.Choice(["gepa", "textgrad"]),
              help="Optimizer backend (textgrad needs: pip install -e '.[textgrad]')")
@click.option("--judge-model", default=None, help="Model for LLM-judge scoring (textgrad; default: --eval-model)")
@click.option("--max-llm-calls", default=300, type=int,
              help="LLM-call budget for the optimization phase (textgrad)")
@click.option("--batch-size", default=3, type=int, help="Training tasks per TextGrad step")
@click.option("--seed", default=0, type=int, help="Seed for the dataset split and minibatch sampling")
def main(skill, iterations, eval_source, dataset_path, optimizer_model, eval_model, hermes_repo, run_tests, dry_run,
         optimizer, judge_model, max_llm_calls, batch_size, seed):
    """Evolve a Hermes Agent skill using DSPy + GEPA optimization."""
    evolve(
        skill_name=skill,
        iterations=iterations,
        eval_source=eval_source,
        dataset_path=dataset_path,
        optimizer_model=optimizer_model,
        eval_model=eval_model,
        hermes_repo=hermes_repo,
        run_tests=run_tests,
        dry_run=dry_run,
        optimizer=optimizer,
        judge_model=judge_model,
        max_llm_calls=max_llm_calls,
        batch_size=batch_size,
        seed=seed,
    )


if __name__ == "__main__":
    main()
