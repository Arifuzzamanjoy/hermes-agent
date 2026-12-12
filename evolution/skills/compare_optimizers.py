"""Compare GEPA, MIPROv2 and TextGrad on the same skills, seeds and budget.

For each skill the dataset is built (or loaded) once, so every backend and
seed trains, selects and is scored on the same examples. The baseline is
scored on the holdout split twice to measure the judge's own noise; each
evolved skill is then compared with the first baseline scoring, example by
example, with a paired bootstrap confidence interval.

Usage:
    python -m evolution.skills.compare_optimizers \\
        --skills github-code-review,arxiv,systematic-debugging \\
        --optimizers gepa,miprov2,textgrad --seeds 0,1,2 --max-llm-calls 300 \\
        --prices prices.json

``--prices`` is a JSON file mapping each model string to its price in dollars
per million tokens, e.g. ``{"openrouter/openai/gpt-4.1": {"input": 2.0, "output": 8.0}}``.
No prices are built in; without the file, cost is left out of the report.
"""

from __future__ import annotations

import difflib
import json
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Callable, Optional

import click
from rich.console import Console
from rich.markup import escape

from evolution.core.config import EvolutionConfig, resolve_hermes_agent_path
from evolution.core.constraints import ConstraintValidator
from evolution.core.stats import paired_bootstrap
from evolution.skills.evolve_skill import (
    OPTIMIZERS,
    RunSettings,
    build_dataset,
    run_optimizer,
    score_holdout,
)
from evolution.skills.skill_module import find_skill, load_skill, reassemble_skill

console = Console()


def run_cost(budget: dict, role_models: dict[str, str], prices: Optional[dict]) -> Optional[float]:
    """Dollar cost of a run's tokens, or None when a model it used has no price."""
    if prices is None:
        return None
    total = 0.0
    for role, tokens in (budget.get("tokens_by_role") or {}).items():
        model = role_models.get(role, role)
        if model not in prices:
            return None
        price = prices[model]
        total += tokens.get("prompt_tokens", 0) / 1e6 * float(price["input"])
        total += tokens.get("completion_tokens", 0) / 1e6 * float(price["output"])
    return total


def unified_diff(before: str, after: str, name: str) -> str:
    return "".join(difflib.unified_diff((before.rstrip("\n") + "\n").splitlines(keepends=True),
                                        (after.rstrip("\n") + "\n").splitlines(keepends=True),
                                        fromfile=f"{name}/baseline", tofile=f"{name}/evolved"))


def compare_skill(skill_name: str, skill: dict, config: EvolutionConfig, dataset, optimizers: list[str],
                  seeds: list[int], base: RunSettings, out_dir: Path, prices: Optional[dict],
                  run: Optional[Callable] = None, score: Optional[Callable] = None) -> dict:
    """Run every optimizer × seed on one skill and return its section of results.json."""
    run, score = run or run_optimizer, score or score_holdout
    validator = ConstraintValidator(config)
    holdout = dataset.holdout
    if not holdout:
        raise click.UsageError(f"{skill_name}: the dataset has no holdout examples")

    # The judge's own noise: the unchanged baseline, scored twice.
    first, _ = score({"baseline": skill["body"]}, holdout, base.eval_model, base.judge)
    second, _ = score({"baseline": skill["body"]}, holdout, base.eval_model, base.judge)
    baseline_scores = first["baseline"]
    noise = paired_bootstrap(baseline_scores, second["baseline"], seed=0)
    section = {
        "dataset": {"train": len(dataset.train), "val": len(dataset.val), "holdout": len(holdout)},
        "baseline_holdout": mean(baseline_scores),
        "baseline_holdout_scores": baseline_scores,
        "baseline_rescored_holdout_scores": second["baseline"],
        "noise_floor": noise.to_dict(),
        "baseline_size": len(skill["body"]),
        "runs": [],
    }
    console.print(f"  Baseline holdout {mean(baseline_scores):.3f}; rescored {mean(second['baseline']):.3f} "
                  f"(noise {noise.mean:+.3f}, CI {noise.low:+.3f}..{noise.high:+.3f})")

    for optimizer in optimizers:
        for seed in seeds:
            settings = RunSettings(**{**asdict(base), "optimizer": optimizer, "seed": seed})
            run_dir = out_dir / skill_name / f"{optimizer}_s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            console.print(f"  [bold]{optimizer}[/bold] seed {seed} …")
            record = {"optimizer": optimizer, "seed": seed}
            try:
                outcome = run(settings, config, skill, dataset, validator, run_dir / "logs")
                body = outcome.evolved_body
                failures = [r for r in validator.validate_all(reassemble_skill(skill["frontmatter"], body), "skill",
                                                              baseline_text=skill["raw"]) if not r.passed]
                if failures:  # backends gate already; this guards the report against a backend bug
                    body = skill["body"]
                unchanged = body.strip() == skill["body"].strip()
                if unchanged:
                    evolved_scores, holdout_budget = list(baseline_scores), {}
                else:
                    scored, holdout_budget = score({"evolved": body}, holdout, base.eval_model, base.judge)
                    evolved_scores = scored["evolved"]
                diff = paired_bootstrap(baseline_scores, evolved_scores, seed=seed)
                budget = outcome.result.budget
                record.update({
                    "holdout": mean(evolved_scores),
                    "holdout_scores": evolved_scores,
                    "delta": diff.to_dict(),
                    "beats_noise": diff.low > 0 and diff.mean > abs(noise.mean),
                    "changed": not unchanged,
                    "gate_passed": not failures,
                    "evolved_size": len(body),
                    "size_change": len(body) - len(skill["body"]),
                    "llm_calls": budget.get("llm_calls", 0),
                    "prompt_tokens": budget.get("prompt_tokens", 0),
                    "completion_tokens": budget.get("completion_tokens", 0),
                    "budget": budget,
                    "holdout_budget": holdout_budget,
                    "cost_usd": run_cost(budget, settings.role_models(), prices),
                    "wall_seconds": outcome.elapsed_seconds,
                    "stopped_reason": outcome.result.stopped_reason,
                    "val": {"baseline": outcome.result.baseline_val_score, "best": outcome.result.best_val_score},
                    "history": [vars(h) for h in outcome.result.history],
                })
                (run_dir / "evolved_skill.md").write_text(reassemble_skill(skill["frontmatter"], body))
                (run_dir / "skill.diff").write_text(unified_diff(skill["body"], body, f"{skill_name}/{optimizer}_s{seed}"))
                console.print(f"    holdout {record['holdout']:.3f} (Δ {diff.mean:+.3f}, CI {diff.low:+.3f}..{diff.high:+.3f}), "
                              f"{record['llm_calls']} calls, {outcome.elapsed_seconds:.0f}s")
            except Exception as e:  # one failed run must not lose the others
                record["error"] = f"{type(e).__name__}: {e}"
                (run_dir / "error.txt").write_text(traceback.format_exc())
                console.print(f"    [red]failed: {escape(record['error'])}[/red]")
            section["runs"].append(record)
            (run_dir / "run.json").write_text(json.dumps(record, indent=2))
    section["summary"] = summarise(section["runs"], optimizers)
    return section


def summarise(runs: list[dict], optimizers: list[str]) -> dict:
    summary = {}
    for optimizer in optimizers:
        done = [r for r in runs if r["optimizer"] == optimizer and "error" not in r]
        failed = sum(1 for r in runs if r["optimizer"] == optimizer and "error" in r)
        if not done:
            summary[optimizer] = {"runs": 0, "failed": failed}
            continue
        costs = [r["cost_usd"] for r in done]
        summary[optimizer] = {
            "runs": len(done),
            "failed": failed,
            "mean_delta": mean(r["delta"]["mean"] for r in done),
            "seeds_beating_noise": sum(r["beats_noise"] for r in done),
            "seeds_changed": sum(r["changed"] for r in done),
            "mean_size_change": mean(r["size_change"] for r in done),
            "mean_llm_calls": mean(r["llm_calls"] for r in done),
            "mean_tokens": mean(r["prompt_tokens"] + r["completion_tokens"] for r in done),
            "mean_cost_usd": mean(costs) if all(c is not None for c in costs) else None,
            "mean_wall_seconds": mean(r["wall_seconds"] for r in done),
        }
    return summary


def render_report(results: dict) -> str:
    meta = results["settings"]
    lines = [
        "# Optimizer comparison",
        "",
        f"Optimizer model `{meta['optimizer_model']}`, agent model `{meta['eval_model']}`, judge `{meta['judge']}`, "
        f"budget {meta['max_llm_calls']} LLM calls per run, seeds {', '.join(map(str, results['seeds']))}.",
        "",
        "A run beats the noise floor when its paired 95% bootstrap CI against the baseline is above zero "
        "and its mean gain is larger than the gap between two scorings of the unchanged baseline.",
    ]
    for skill_name, section in results["skills"].items():
        if "error" in section:
            lines += ["", f"## {skill_name}", "", f"Failed: {section['error']}"]
            continue
        noise = section["noise_floor"]
        lines += [
            "", f"## {skill_name}", "",
            f"Holdout {section['dataset']['holdout']} examples; baseline {section['baseline_holdout']:.3f}; "
            f"noise floor {noise['mean']:+.3f} (CI {noise['ci_low']:+.3f} to {noise['ci_high']:+.3f}).",
            "",
            "| Optimizer | Seed | Holdout | Δ (95% CI) | Beats noise | Size Δ | Calls | Tokens | Cost | Time |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in section["runs"]:
            if "error" in r:
                lines.append(f"| {r['optimizer']} | {r['seed']} | failed: {r['error'][:60]} | | | | | | | |")
                continue
            d = r["delta"]
            cost = f"${r['cost_usd']:.2f}" if r["cost_usd"] is not None else "n/a"
            lines.append(
                f"| {r['optimizer']} | {r['seed']} | {r['holdout']:.3f} | {d['mean']:+.3f} "
                f"({d['ci_low']:+.3f} to {d['ci_high']:+.3f}) | {'yes' if r['beats_noise'] else 'no'} | "
                f"{r['size_change']:+,} | {r['llm_calls']} | {r['prompt_tokens'] + r['completion_tokens']:,} | "
                f"{cost} | {r['wall_seconds']:.0f}s |")
        lines += ["", "| Optimizer | Mean Δ | Seeds beating noise | Mean calls | Mean cost | Mean time |",
                  "|---|---|---|---|---|---|"]
        for optimizer, s in section["summary"].items():
            if not s["runs"]:
                lines.append(f"| {optimizer} | all {s['failed']} runs failed | | | | |")
                continue
            cost = f"${s['mean_cost_usd']:.2f}" if s["mean_cost_usd"] is not None else "n/a"
            lines.append(f"| {optimizer} | {s['mean_delta']:+.3f} | {s['seeds_beating_noise']}/{s['runs']} | "
                         f"{s['mean_llm_calls']:.0f} | {cost} | {s['mean_wall_seconds']:.0f}s |")
        lines += ["", f"Diffs: `{skill_name}/<optimizer>_s<seed>/skill.diff`."]
    return "\n".join(lines) + "\n"


def compare(skills: list[str], optimizers: list[str], seeds: list[int], base: RunSettings,
            hermes_repo: Optional[str] = None, prices_path: Optional[str] = None,
            dataset_root: str = "datasets/skills", eval_source: str = "synthetic", eval_size: Optional[int] = None,
            output_dir: Optional[str] = None) -> dict:
    for optimizer in optimizers:
        if optimizer not in OPTIMIZERS:
            raise click.UsageError(f"unknown optimizer {optimizer!r} (choose from {', '.join(OPTIMIZERS)})")
    prices = json.loads(Path(prices_path).read_text()) if prices_path else None
    config = EvolutionConfig(hermes_agent_path=resolve_hermes_agent_path(hermes_repo), iterations=base.iterations,
                             optimizer_model=base.optimizer_model, eval_model=base.eval_model,
                             judge_model=base.eval_model, run_pytest=False)
    if eval_size:
        config.eval_dataset_size = eval_size
    out = Path(output_dir) if output_dir else Path("output") / "comparisons" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    results = {"settings": {**asdict(base), "judge": base.judge}, "optimizers": optimizers, "seeds": seeds,
               "prices": prices, "skills": {}}
    for skill_name in skills:
        console.print(f"\n[bold cyan]{skill_name}[/bold cyan]")
        try:
            path = find_skill(skill_name, config.hermes_agent_path)
            if not path:
                raise FileNotFoundError(f"skill '{skill_name}' not found")
            skill = load_skill(path)
            # One dataset per skill, split with the first seed, shared by every run.
            dataset = build_dataset(config, skill, skill_name, eval_source,
                                    str(Path(dataset_root) / skill_name), seeds[0])
            results["skills"][skill_name] = compare_skill(skill_name, skill, config, dataset, optimizers, seeds,
                                                          base, out, prices)
        except Exception as e:
            results["skills"][skill_name] = {"error": f"{type(e).__name__}: {e}"}
            console.print(f"  [red]failed: {escape(str(e))}[/red]")
        (out / "results.json").write_text(json.dumps(results, indent=2))
        (out / "report.md").write_text(render_report(results))
    console.print(f"\nReport: {out / 'report.md'}")
    return results


def _csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


@click.command()
@click.option("--skills", required=True, help="Comma-separated skill names")
@click.option("--optimizers", default=",".join(OPTIMIZERS), show_default=True, help="Comma-separated backends")
@click.option("--seeds", default="0,1,2", show_default=True, help="Comma-separated seeds")
@click.option("--max-llm-calls", default=300, type=int, show_default=True, help="Optimization budget per run")
@click.option("--iterations", default=10, type=int, show_default=True, help="TextGrad steps")
@click.option("--batch-size", default=3, type=int, show_default=True)
@click.option("--textgrad-mode", default="auto", type=click.Choice(["auto", "whole", "sections"]))
@click.option("--num-threads", default=1, type=int, show_default=True)
@click.option("--optimizer-model", default="openai/gpt-4.1", show_default=True)
@click.option("--eval-model", default="openai/gpt-4.1-mini", show_default=True)
@click.option("--judge-model", default=None, help="Default: --eval-model")
@click.option("--prices", "prices_path", default=None, help="JSON of model -> {input, output} dollars per 1M tokens")
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden"]))
@click.option("--eval-size", default=None, type=int, help="Synthetic examples per skill (default 40)")
@click.option("--dataset-root", default="datasets/skills", show_default=True,
              help="Datasets are read from or saved to <root>/<skill>/")
@click.option("--output-dir", default=None, help="Default output/comparisons/<time>")
@click.option("--hermes-repo", default=None, help="Path to hermes-agent repo")
def main(skills, optimizers, seeds, max_llm_calls, iterations, batch_size, textgrad_mode, num_threads,
         optimizer_model, eval_model, judge_model, prices_path, eval_source, eval_size, dataset_root,
         output_dir, hermes_repo):
    """Compare skill optimizers on the same skills, seeds and budget."""
    base = RunSettings(iterations=iterations, optimizer_model=optimizer_model, eval_model=eval_model,
                       judge_model=judge_model, max_llm_calls=max_llm_calls, batch_size=batch_size,
                       textgrad_mode=textgrad_mode, num_threads=num_threads)
    compare(_csv(skills), _csv(optimizers), [int(s) for s in _csv(seeds)], base, hermes_repo=hermes_repo,
            prices_path=prices_path, dataset_root=dataset_root, eval_source=eval_source, eval_size=eval_size,
            output_dir=output_dir)


if __name__ == "__main__":
    main()
