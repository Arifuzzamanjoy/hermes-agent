"""Evolve Hermes Agent tool descriptions with GEPA, MIPROv2 or TextGrad.

The descriptions of the chosen tools are evolved together, because the agent
picks a tool by reading all of them at once. Each candidate must keep every
tool's section and parameter line, stay within the size limit (500 chars, or
no growth for a description already over it), keep its safety rules and
referenced names, and invent no tool or parameter names. The result is then
scored on held-out requests: it is kept only if overall tool-selection
accuracy does not fall, the mean score rises, and no single tool loses
accuracy.

The output is a patch against the hermes-agent checkout; ``--apply`` writes
it into the working tree (never commits).

Usage:
    python -m evolution.tools.evolve_tool_descriptions --tools read_file,search_files,terminal \\
        --eval-source golden --dataset-path datasets/tools/selection.jsonl --optimizer gepa
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table

from evolution.core.backends import (
    OPTIMIZERS,
    RunSettings,
    build_text_optimizer,
    fresh_log_dir,
)
from evolution.core.config import EvolutionConfig, resolve_hermes_agent_path
from evolution.core.dataset_builder import EvalDataset
from evolution.core.llm import LLMBudget, LLMClient
from evolution.core.text_bundle import make_bundle_gate, parse_bundle, render_bundle
from evolution.tools import selection
from evolution.tools.tool_catalog import (
    WriteBackError,
    extract_tools,
    load_tools_json,
    rewrite_descriptions,
    unified_patch,
)

console = Console()


def load_catalog(hermes_repo: Optional[Path], tools_json: Optional[str], names: Optional[list[str]]):
    if tools_json:
        tools = load_tools_json(Path(tools_json))
        if names:
            tools = [t for t in tools if t.name in names]
        return tools, []
    return extract_tools(hermes_repo, names)


def build_dataset(tools, eval_source: str, dataset_path: Optional[str], eval_model: str, per_tool: int,
                  seed: int, regenerate: bool) -> tuple[EvalDataset, dict]:
    names = {t.name for t in tools} | {selection.NO_TOOL}
    gen_budget = LLMBudget()
    if eval_source == "golden":
        if not dataset_path:
            raise click.UsageError("--eval-source golden needs --dataset-path (a .jsonl file)")
        examples = selection.load_golden(Path(dataset_path))
    else:
        path = Path(dataset_path) if dataset_path else Path("datasets") / "tools" / "synthetic_selection.jsonl"
        if path.exists() and not regenerate:
            examples = selection.load_golden(path)
            console.print(f"  Reusing {path} ({len(examples)} requests; --regenerate-dataset to replace it)")
        else:
            client = LLMClient(eval_model, gen_budget, role="dataset", temperature=0.9)
            examples = selection.generate_examples(tools, client, per_tool=per_tool)
            selection.save_examples(examples, path)
            console.print(f"  Generated {len(examples)} requests, saved to {path}")
    skipped = [ex for ex in examples if ex.category not in names]
    if skipped:
        console.print(f"  [dim]Ignoring {len(skipped)} request(s) for tools outside this catalog[/dim]")
    examples = [ex for ex in examples if ex.category in names]
    return selection.stratified_split(examples, seed=seed), gen_budget.summary()


def evolve(
    tool_names: Optional[list[str]] = None,
    tools_json: Optional[str] = None,
    hermes_repo: Optional[str] = None,
    eval_source: str = "golden",
    dataset_path: Optional[str] = None,
    per_tool: int = 6,
    regenerate_dataset: bool = False,
    optimizer: str = "gepa",
    iterations: int = 10,
    optimizer_model: str = "openai/gpt-4.1",
    eval_model: str = "openai/gpt-4.1-mini",
    max_llm_calls: Optional[int] = 300,
    batch_size: int = 3,
    seed: int = 0,
    textgrad_mode: str = "auto",
    num_threads: int = 1,
    max_desc_chars: Optional[int] = None,
    max_growth: float = 0.2,
    length_weight: float = 0.1,
    max_tool_drop: float = 0.0,
    output_dir: Optional[str] = None,
    apply: bool = False,
    dry_run: bool = False,
) -> Optional[dict]:
    if optimizer not in OPTIMIZERS:
        raise click.UsageError(f"unknown optimizer {optimizer!r} (choose from {', '.join(OPTIMIZERS)})")
    config = EvolutionConfig(hermes_agent_path=None)
    repo = None if tools_json else resolve_hermes_agent_path(hermes_repo)
    settings = RunSettings(optimizer=optimizer, iterations=iterations, optimizer_model=optimizer_model,
                           eval_model=eval_model, judge_model=None, max_llm_calls=max_llm_calls,
                           batch_size=batch_size, seed=seed, textgrad_mode=textgrad_mode, num_threads=num_threads)

    console.print("\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving tool descriptions\n")
    tools, skipped = load_catalog(repo, tools_json, tool_names)
    for s in skipped:
        console.print(f"  [yellow]Skipped {s.name or '?'} ({s.file}): {s.reason}[/yellow]")
    if len(tools) < 2:
        console.print("[red]✗ Need at least two tools with static descriptions to evolve tool selection[/red]")
        sys.exit(1)
    console.print(f"  {len(tools)} tools: {', '.join(t.name for t in tools)}")

    slots = selection.tool_slots(tools, max_desc_chars or config.max_tool_desc_size)
    body = render_bundle(slots)
    gate = make_bundle_gate(slots, max_growth=max_growth, allowed_identifiers=selection.allowed_identifiers(tools))
    baseline_failures = gate(body)
    if baseline_failures:
        console.print("[red]✗ The baseline fails its own gate: " + "; ".join(baseline_failures) + "[/red]")
        sys.exit(1)
    if dry_run:
        console.print(f"\n[bold green]DRY RUN — {len(tools)} tools extracted, "
                      f"catalog {len(body):,} chars.[/bold green]")
        return None

    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")
    dataset, gen_budget = build_dataset(tools, eval_source, dataset_path, eval_model, per_tool, seed,
                                        regenerate_dataset)
    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")
    if not dataset.train or not dataset.val or not dataset.holdout:
        console.print("[red]✗ Need train, val and holdout requests (three or more per tool)[/red]")
        sys.exit(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_dir) if output_dir else Path("output") / "tools" / f"{timestamp}_{optimizer}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    by_name = {t.name: t for t in tools}
    judge = selection.SelectionJudge(by_name, baseline_chars=len(body), length_weight=length_weight)

    console.print(f"\n[bold cyan]Running {optimizer}[/bold cyan] (budget {max_llm_calls} LLM calls)\n")
    budget = LLMBudget(max_calls=max_llm_calls)
    backend = build_text_optimizer(settings, target_name="tool_descriptions", body=body, judge=judge, gate=gate,
                                   budget=budget, max_chars=sum(s.limit for s in slots) + 50 * len(slots),
                                   max_growth=max_growth, log_dir=fresh_log_dir(out / f"{optimizer}_logs"),
                                   role_description=selection.ROLE_DESCRIPTION,
                                   extra_constraints=selection.REWRITE_RULES)
    start = time.time()
    result = backend.optimize(body, dataset.train, dataset.val)
    elapsed = time.time() - start
    if not result.budget:
        result.budget = budget.summary()
    for h in result.history:
        console.print(f"  {'✓' if h.accepted else '·'} {h.step}: {h.reason}")

    candidate = result.evolved_body
    reasons: list[str] = []
    final_failures = gate(candidate)
    if final_failures:
        reasons.append("gate: " + "; ".join(final_failures))
    unchanged = candidate.strip() == body.strip()
    if unchanged:
        reasons.append("no candidate beat the baseline on val")

    console.print(f"\n[bold]Scoring on holdout ({len(dataset.holdout)} requests)[/bold]")
    holdout_budget = LLMBudget()
    forward = LLMClient(eval_model, holdout_budget, role="forward")
    plain = selection.SelectionJudge(by_name)
    base_report = selection.evaluate(body, dataset.holdout, forward, plain)
    evo_report = base_report if unchanged or final_failures else selection.evaluate(
        candidate, dataset.holdout, forward, plain)
    if not reasons:
        if evo_report.accuracy < base_report.accuracy:
            reasons.append(f"holdout accuracy fell {base_report.accuracy:.3f} -> {evo_report.accuracy:.3f}")
        if evo_report.mean_score <= base_report.mean_score:
            reasons.append(f"holdout score did not rise ({base_report.mean_score:.3f} -> {evo_report.mean_score:.3f})")
        regressions = selection.tool_regressions(base_report, evo_report, max_tool_drop)
        if regressions:
            reasons.append("tool(s) lost accuracy: " + "; ".join(regressions))
    accepted = not reasons

    table = Table(title="Tool selection on holdout")
    for col in ("Tool", "Baseline", "Evolved"):
        table.add_column(col)
    for name, (ok, n) in sorted(base_report.per_tool.items()):
        e_ok, _ = evo_report.per_tool.get(name, (ok, n))
        table.add_row(name, f"{ok}/{n}", f"{e_ok}/{n}")
    table.add_row("accuracy", f"{base_report.accuracy:.3f}", f"{evo_report.accuracy:.3f}")
    table.add_row("mean score", f"{base_report.mean_score:.3f}", f"{evo_report.mean_score:.3f}")
    console.print(table)

    (out / "baseline_catalog.md").write_text(body)
    new_texts: dict[str, str] = {}
    patch = ""
    if accepted:
        new_texts = {k: v for k, v in parse_bundle(candidate, slots).texts.items() if v != by_name[k].description}
        (out / "evolved_catalog.md").write_text(candidate)
        (out / "evolved_descriptions.json").write_text(json.dumps(new_texts, indent=2))
        if repo is not None:
            try:
                files = rewrite_descriptions(repo, tools, new_texts)
            except WriteBackError as e:
                accepted, reasons = False, [f"write-back: {e}"]
                files = {}
            patch = unified_patch(repo, files) if files else ""
            if patch:
                (out / "tool_descriptions.patch").write_text(patch)
            if accepted and apply:
                for rel, text in files.items():
                    (repo / rel).write_text(text, encoding="utf-8")
                console.print(f"  [green]Applied to {len(files)} file(s) in {repo} (not committed)[/green]")
    if not accepted:
        if not unchanged:
            (out / "evolved_REJECTED.md").write_text(candidate)
        console.print("[yellow]⚠ Kept the baseline: " + " | ".join(reasons) + "[/yellow]")
    else:
        console.print(f"[bold green]✓ {len(new_texts)} description(s) improved.[/bold green] "
                      + (f"Patch: {out}/tool_descriptions.patch" if patch else f"See {out}/evolved_descriptions.json"))

    metrics = {
        "target": "tool_descriptions",
        "timestamp": timestamp,
        "tools": [t.to_dict() for t in tools],
        "skipped_tools": [vars(s) for s in skipped],
        **asdict(settings),
        "accepted": accepted,
        "rejection_reasons": reasons,
        "changed_tools": sorted(new_texts),
        "holdout_baseline": base_report.to_dict(),
        "holdout_evolved": evo_report.to_dict(),
        "holdout_scores": {"baseline": base_report.scores, "evolved": evo_report.scores},
        "holdout_budget": holdout_budget.summary(),
        "dataset_budget": gen_budget,
        "train_examples": len(dataset.train),
        "val_examples": len(dataset.val),
        "holdout_examples": len(dataset.holdout),
        "elapsed_seconds": elapsed,
        "optimization": result.to_dict(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    console.print(f"\n  Output saved to {out}/")
    return metrics


@click.command()
@click.option("--tools", "tool_names", default=None, help="Comma-separated tool names (default: every static tool)")
@click.option("--tools-json", default=None, help="Evolve tools from a JSON list of schemas instead of a checkout")
@click.option("--hermes-repo", default=None, help="Path to the hermes-agent checkout")
@click.option("--eval-source", default="golden", type=click.Choice(["golden", "synthetic"]))
@click.option("--dataset-path", default=None,
              help="JSONL of {request, tool, arguments}; for synthetic, where to save it")
@click.option("--per-tool", default=6, type=int, help="Synthetic requests per tool")
@click.option("--regenerate-dataset", is_flag=True)
@click.option("--optimizer", default="gepa", type=click.Choice(OPTIMIZERS))
@click.option("--iterations", default=10, type=int, help="TextGrad steps")
@click.option("--optimizer-model", default="openai/gpt-4.1")
@click.option("--eval-model", default="openai/gpt-4.1-mini", help="Model that picks the tool")
@click.option("--max-llm-calls", default=300, type=int)
@click.option("--batch-size", default=3, type=int)
@click.option("--textgrad-mode", default="auto", type=click.Choice(["auto", "whole", "sections"]))
@click.option("--num-threads", default=1, type=int)
@click.option("--seed", default=0, type=int)
@click.option("--max-desc-chars", default=None, type=int, help="Per-description limit (default 500)")
@click.option("--max-growth", default=0.2, type=float, help="Max growth of one description")
@click.option("--length-weight", default=0.1, type=float, help="Score lost per 100%% growth of the catalog")
@click.option("--max-tool-drop", default=0.0, type=float, help="Allowed holdout accuracy drop for any one tool")
@click.option("--output-dir", default=None)
@click.option("--apply", is_flag=True, help="Write an accepted result into the checkout's working tree")
@click.option("--dry-run", is_flag=True)
def main(tool_names, **kwargs):
    """Evolve Hermes Agent tool descriptions."""
    evolve(tool_names=[n.strip() for n in tool_names.split(",")] if tool_names else None, **kwargs)


if __name__ == "__main__":
    main()
