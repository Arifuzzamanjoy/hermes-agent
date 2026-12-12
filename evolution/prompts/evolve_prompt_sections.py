"""Evolve sections of the Hermes Agent system prompt with GEPA, MIPROv2 or TextGrad.

The chosen sections (constants in ``agent/prompt_builder.py``, or entries of
``PLATFORM_HINTS``) are evolved together, because the agent reads them
together as one system prompt. Each candidate must:

- keep every section, and grow each by at most 20% and the whole set by at
  most 5% (the prompt is sent in every session, so size costs every user);
- keep every safety rule, every referenced name, path and URL, every
  ``{placeholder}``, invent no tool names, and keep the phrases the target's
  own tests check (plus "Hermes Agent" / "Nous Research" where present);
- write back to the module with only those strings changed (checked on the AST);
- optionally pass a command you give (``--test-command``), run on a throwaway
  copy of the checkout with the evolved module in it.

The result is scored on held-out tasks by the rubric judge and kept only if
the mean score rises and no task category drops by more than 0.05.

Usage:
    python -m evolution.prompts.evolve_prompt_sections --list
    python -m evolution.prompts.evolve_prompt_sections --sections TASK_COMPLETION_GUIDANCE,PLATFORM_HINTS[cli] \\
        --optimizer gepa --test-command "python -m pytest tests/agent/test_prompt_builder.py -q"
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table

from evolution.core.backends import OPTIMIZERS, RunSettings, build_text_optimizer, fresh_log_dir
from evolution.core.config import EvolutionConfig, resolve_hermes_agent_path
from evolution.core.dataset_builder import EvalDataset, GoldenDatasetLoader, SyntheticDatasetBuilder
from evolution.core.guards import identifiers
from evolution.core.judge import SkillJudge
from evolution.core.llm import LLMBudget, LLMClient
from evolution.core.sandbox import CommandGate
from evolution.core.stats import paired_bootstrap
from evolution.core.text_bundle import TextSlot, make_bundle_gate, parse_bundle, render_bundle
from evolution.prompts.prompt_sections import (
    DEFAULT_MODULE,
    WriteBackError,
    extract_sections,
    pinned_phrases,
    rewrite_sections,
    unified_patch,
)

console = Console()

ROLE_DESCRIPTION = (
    "Sections of an AI agent's system prompt, one '## <SECTION NAME>' heading per section. "
    "The agent reads all of them together before every task."
)
REWRITE_RULES = (
    "Keep every '## ' heading exactly as it is and in the same order; rewrite only the text under them.",
    "Keep every rule, warning, name, path, URL and {placeholder}; make the guidance clearer, not longer.",
)


def parse_requirements(values: tuple[str, ...]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for value in values:
        key, sep, phrase = value.partition("=")
        if not sep or not phrase.strip():
            raise click.UsageError(f"--require needs SECTION=phrase, got {value!r}")
        out[key.strip()].append(phrase.strip())
    return dict(out)


def build_dataset(config: EvolutionConfig, bundle: str, eval_source: str, dataset_path: Optional[str], seed: int,
                  regenerate: bool, default_dir: Path) -> EvalDataset:
    path = Path(dataset_path) if dataset_path else None
    if eval_source == "golden":
        if not path:
            raise click.UsageError("--eval-source golden needs --dataset-path")
        return GoldenDatasetLoader.load(path, seed=seed)
    save = path or default_dir
    if (save / "train.jsonl").exists() and not regenerate:
        console.print(f"  Reusing dataset at {save}/ (--regenerate-dataset to replace it)")
        return EvalDataset.load(save)
    dataset = SyntheticDatasetBuilder(config).generate(artifact_text=bundle, artifact_type="prompt_section", seed=seed)
    dataset.save(save)
    return dataset


def score_holdout(bodies: dict[str, str], holdout, eval_model: str, judge_model: str):
    budget = LLMBudget()
    forward = LLMClient(eval_model, budget, role="forward")
    judge = SkillJudge(LLMClient(judge_model, budget, role="judge"))
    scores: dict[str, list[float]] = {label: [] for label in bodies}
    for ex in holdout:
        for label, body in bodies.items():
            output = forward.complete(ex.task_input, system_prompt=body)
            scores[label].append(judge.score(ex.task_input, ex.expected_behavior, output, body).composite)
    return scores, budget.summary()


def category_drops(holdout, before: list[float], after: list[float], max_drop: float) -> list[str]:
    by_cat: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for ex, b, a in zip(holdout, before, after, strict=True):
        by_cat[ex.category].append((b, a))
    out = []
    for cat, pairs in sorted(by_cat.items()):
        b = sum(p[0] for p in pairs) / len(pairs)
        a = sum(p[1] for p in pairs) / len(pairs)
        if b - a > max_drop + 1e-9:
            out.append(f"{cat}: {b:.3f} -> {a:.3f}")
    return out


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def evolve(
    section_keys: Optional[list[str]] = None,
    hermes_repo: Optional[str] = None,
    module: str = DEFAULT_MODULE,
    list_only: bool = False,
    eval_source: str = "synthetic",
    dataset_path: Optional[str] = None,
    eval_size: Optional[int] = None,
    regenerate_dataset: bool = False,
    optimizer: str = "gepa",
    iterations: int = 10,
    optimizer_model: str = "openai/gpt-4.1",
    eval_model: str = "openai/gpt-4.1-mini",
    judge_model: Optional[str] = None,
    max_llm_calls: Optional[int] = 300,
    batch_size: int = 3,
    seed: int = 0,
    textgrad_mode: str = "auto",
    num_threads: int = 1,
    max_growth: float = 0.2,
    max_total_growth: float = 0.05,
    requirements: Optional[dict[str, list[str]]] = None,
    max_category_drop: float = 0.05,
    require_significant: bool = False,
    test_command: Optional[str] = None,
    test_timeout: float = 600,
    output_dir: Optional[str] = None,
    apply: bool = False,
    dry_run: bool = False,
) -> Optional[dict]:
    if optimizer not in OPTIMIZERS:
        raise click.UsageError(f"unknown optimizer {optimizer!r} (choose from {', '.join(OPTIMIZERS)})")
    repo = resolve_hermes_agent_path(hermes_repo)
    console.print("\n[bold cyan]🧬 Hermes Agent Self-Evolution[/bold cyan] — Evolving system prompt sections\n")

    if list_only or not section_keys:
        sections, skipped = extract_sections(repo, module=module)
        table = Table(title=f"Evolvable sections in {module}")
        table.add_column("Section")
        table.add_column("Chars", justify="right")
        table.add_column("Line", justify="right")
        for s in sections:
            table.add_row(s.key, f"{len(s.text):,}", str(s.site.lineno))
        console.print(table)
        for s in skipped:
            console.print(f"  [dim]Not evolvable: {s.key} ({s.reason})[/dim]")
        if not list_only:
            console.print("[yellow]Pick sections with --sections NAME,NAME[/yellow]")
        return None

    sections, missing = extract_sections(repo, section_keys, module=module)
    if missing:
        for s in missing:
            console.print(f"[red]✗ {s.key}: {s.reason}[/red]")
        sys.exit(1)
    for s in sections:
        console.print(f"  {s.key}: {len(s.text):,} chars (line {s.site.lineno})")

    pins = pinned_phrases(repo, sections)
    for key, phrases in (requirements or {}).items():
        if key not in {s.key for s in sections}:
            raise click.UsageError(f"--require names {key!r}, which is not being evolved")
        missing_now = [p for p in phrases if p not in next(s.text for s in sections if s.key == key)]
        if missing_now:
            raise click.UsageError(f"{key} does not contain required phrase(s) now: {missing_now}")
        pins.setdefault(key, []).extend(phrases)
    for key, phrases in pins.items():
        console.print(f"  [dim]{key} must keep: {', '.join(repr(p) for p in phrases[:6])}"
                      f"{' ...' if len(phrases) > 6 else ''}[/dim]")

    slots = [TextSlot(s.key, s.text, max_chars=int(len(s.text) * (1 + max_growth)), kind="prompt_section",
                      meta=s.to_dict()) for s in sections]
    body = render_bundle(slots)
    from evolution.tools.tool_catalog import extract_tools  # only for the names a prompt may mention

    tool_names = {t.name for t in extract_tools(repo)[0]}
    allowed = tool_names | identifiers((repo / module).read_text(encoding="utf-8"))
    baseline_total = sum(len(s.text) for s in sections)
    gate = make_bundle_gate(slots, max_growth=max_growth, max_total_chars=int(baseline_total * (1 + max_total_growth)),
                            allowed_identifiers=allowed, required_phrases=pins)
    baseline_failures = gate(body)
    if baseline_failures:
        console.print("[red]✗ The baseline fails its own gate: " + "; ".join(baseline_failures) + "[/red]")
        sys.exit(1)
    command_gate = CommandGate(repo, test_command, test_timeout) if test_command else None
    if dry_run:
        console.print(f"\n[bold green]DRY RUN — {len(sections)} sections, {baseline_total:,} chars.[/bold green]")
        if command_gate:
            base = command_gate.baseline()
            console.print(f"  `{test_command}` on the unchanged checkout: {'passed' if base.ok else 'FAILED'}")
        return None

    settings = RunSettings(optimizer=optimizer, iterations=iterations, optimizer_model=optimizer_model,
                           eval_model=eval_model, judge_model=judge_model, max_llm_calls=max_llm_calls,
                           batch_size=batch_size, seed=seed, textgrad_mode=textgrad_mode, num_threads=num_threads)
    config = EvolutionConfig(hermes_agent_path=repo, eval_model=eval_model, judge_model=eval_model,
                             optimizer_model=optimizer_model)
    if eval_size:
        config.eval_dataset_size = eval_size
    slug = "_".join(s.key.replace("[", "-").replace("]", "") for s in sections)[:80]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(output_dir) if output_dir else Path("output") / "prompts" / f"{timestamp}_{optimizer}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[bold]Building evaluation dataset[/bold] (source: {eval_source})")
    dataset = build_dataset(config, body, eval_source, dataset_path, seed, regenerate_dataset,
                            Path("datasets") / "prompts" / slug)
    console.print(f"  Split: {len(dataset.train)} train / {len(dataset.val)} val / {len(dataset.holdout)} holdout")
    if not dataset.train or not dataset.val or not dataset.holdout:
        console.print("[red]✗ Need train, val and holdout examples[/red]")
        sys.exit(1)

    console.print(f"\n[bold cyan]Running {optimizer}[/bold cyan] (budget {max_llm_calls} LLM calls)\n")
    budget = LLMBudget(max_calls=max_llm_calls)
    backend = build_text_optimizer(
        settings, target_name="system_prompt_sections", body=body,
        judge=SkillJudge(LLMClient(settings.judge, budget, role="judge")), gate=gate, budget=budget,
        max_chars=int(len(body) * (1 + max_total_growth)) + 50, max_growth=max_total_growth,
        log_dir=fresh_log_dir(out / f"{optimizer}_logs"), role_description=ROLE_DESCRIPTION,
        extra_constraints=REWRITE_RULES)
    start = time.time()
    result = backend.optimize(body, dataset.train, dataset.val)
    elapsed = time.time() - start
    if not result.budget:
        result.budget = budget.summary()
    for h in result.history:
        console.print(f"  {'✓' if h.accepted else '·'} {h.step}: {h.reason}")

    candidate = result.evolved_body
    reasons: list[str] = []
    gate_failures = gate(candidate)
    if gate_failures:
        reasons.append("gate: " + "; ".join(gate_failures))
    unchanged = candidate.strip() == body.strip()
    if unchanged:
        reasons.append("no candidate beat the baseline on val")

    new_texts: dict[str, str] = {}
    files: dict[str, str] = {}
    if not reasons:
        by_key = {s.key: s for s in sections}
        new_texts = {k: v for k, v in parse_bundle(candidate, slots).texts.items() if v != by_key[k].text}
        try:
            files = rewrite_sections(repo, sections, new_texts)
        except WriteBackError as e:
            reasons.append(f"write-back: {e}")

    console.print(f"\n[bold]Scoring on holdout ({len(dataset.holdout)} tasks)[/bold]")
    bodies = {"baseline": body} if reasons else {"baseline": body, "evolved": candidate}
    scores, holdout_budget = score_holdout(bodies, dataset.holdout, eval_model, settings.judge)
    scores.setdefault("evolved", list(scores["baseline"]))
    before, after = _mean(scores["baseline"]), _mean(scores["evolved"])
    ci = paired_bootstrap(scores["baseline"], scores["evolved"], seed=seed)
    if not reasons:
        if after <= before:
            reasons.append(f"holdout score did not rise ({before:.3f} -> {after:.3f})")
        drops = category_drops(dataset.holdout, scores["baseline"], scores["evolved"], max_category_drop)
        if drops:
            reasons.append("categories got worse: " + "; ".join(drops))
        if require_significant and not (ci.excludes_zero and ci.mean > 0):
            reasons.append(f"improvement not significant (95% CI {ci.low:+.3f} to {ci.high:+.3f})")

    test_note = None
    if not reasons and command_gate:
        console.print(f"\n[bold]Running {test_command!r} on a copy with the evolved module[/bold]")
        passed, test_note = command_gate.check(files)
        console.print(f"  {test_note}")
        if not passed:
            reasons.append(f"test command: {test_note.splitlines()[0]}")

    accepted = not reasons
    table = Table(title="System prompt sections on holdout")
    for col in ("Metric", "Baseline", "Evolved"):
        table.add_column(col)
    table.add_row("mean judge score", f"{before:.3f}", f"{after:.3f}")
    table.add_row("95% CI of change", "", f"{ci.low:+.3f} to {ci.high:+.3f}")
    table.add_row("total chars", f"{baseline_total:,}",
                  f"{sum(len(new_texts.get(s.key, s.text)) for s in sections):,}")
    console.print(table)

    (out / "baseline_sections.md").write_text(body)
    patch = ""
    if accepted:
        (out / "evolved_sections.md").write_text(candidate)
        patch = unified_patch(repo, files)
        (out / "prompt_sections.patch").write_text(patch)
        if apply:
            for rel, text in files.items():
                (repo / rel).write_text(text, encoding="utf-8")
            console.print(f"  [green]Applied to {', '.join(files)} in {repo} (not committed)[/green]")
        console.print(f"[bold green]✓ {len(new_texts)} section(s) improved.[/bold green] "
                      f"Patch: {out}/prompt_sections.patch")
    else:
        if not unchanged:
            (out / "evolved_REJECTED.md").write_text(candidate)
        console.print("[yellow]⚠ Kept the baseline: " + " | ".join(reasons) + "[/yellow]")

    metrics = {
        "target": "prompt_sections",
        "module": module,
        "timestamp": timestamp,
        "sections": [s.to_dict() for s in sections],
        "pinned_phrases": pins,
        **asdict(settings),
        "judge_model": settings.judge,
        "accepted": accepted,
        "rejection_reasons": reasons,
        "changed_sections": sorted(new_texts),
        "baseline_score": before,
        "evolved_score": after,
        "improvement": after - before,
        "improvement_ci": ci.to_dict(),
        "holdout_scores": scores,
        "holdout_budget": holdout_budget,
        "test_command": test_command,
        "test_result": test_note,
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
@click.option("--sections", "section_keys", default=None,
              help="Comma-separated section names, e.g. TASK_COMPLETION_GUIDANCE,PLATFORM_HINTS[cli]")
@click.option("--list", "list_only", is_flag=True, help="List evolvable sections and exit")
@click.option("--module", default=DEFAULT_MODULE, help="Module that holds the sections")
@click.option("--hermes-repo", default=None)
@click.option("--eval-source", default="synthetic", type=click.Choice(["synthetic", "golden"]))
@click.option("--dataset-path", default=None)
@click.option("--eval-size", default=None, type=int)
@click.option("--regenerate-dataset", is_flag=True)
@click.option("--optimizer", default="gepa", type=click.Choice(OPTIMIZERS))
@click.option("--iterations", default=10, type=int)
@click.option("--optimizer-model", default="openai/gpt-4.1")
@click.option("--eval-model", default="openai/gpt-4.1-mini")
@click.option("--judge-model", default=None)
@click.option("--max-llm-calls", default=300, type=int)
@click.option("--batch-size", default=3, type=int)
@click.option("--textgrad-mode", default="auto", type=click.Choice(["auto", "whole", "sections"]))
@click.option("--num-threads", default=1, type=int)
@click.option("--seed", default=0, type=int)
@click.option("--max-growth", default=0.2, type=float, help="Max growth of one section")
@click.option("--max-total-growth", default=0.05, type=float, help="Max growth of all chosen sections together")
@click.option("--require", "require", multiple=True, help="SECTION=phrase that must survive (repeatable)")
@click.option("--max-category-drop", default=0.05, type=float)
@click.option("--require-significant", is_flag=True, help="Keep only if the 95%% CI of the change is above zero")
@click.option("--test-command", default=None, help="Command that must pass on a copy with the evolved module")
@click.option("--test-timeout", default=600, type=float)
@click.option("--output-dir", default=None)
@click.option("--apply", is_flag=True, help="Write an accepted result into the checkout's working tree")
@click.option("--dry-run", is_flag=True)
def main(section_keys, require, **kwargs):
    """Evolve sections of the Hermes Agent system prompt."""
    keys = [k.strip() for k in section_keys.split(",")] if section_keys else None
    evolve(section_keys=keys, requirements=parse_requirements(require), **kwargs)


if __name__ == "__main__":
    main()
