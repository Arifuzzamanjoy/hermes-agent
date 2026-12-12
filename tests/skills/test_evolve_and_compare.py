"""CLI dataset handling and the comparison harness, with stubbed runs (no network)."""

import json
from pathlib import Path

import click
import pytest

from evolution.core.config import EvolutionConfig
from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.optimizers.base import OptimizeResult
from evolution.skills import compare_optimizers, evolve_skill
from evolution.skills.compare_optimizers import compare_skill, render_report, run_cost
from evolution.skills.evolve_skill import RunOutcome, RunSettings, build_dataset
from evolution.skills.skill_module import load_skill

SKILL_MD = "---\nname: demo\ndescription: Demo skill\n---\n\n# Demo\n\n## Steps\n1. Do the thing.\n2. Report back.\n"


def _skill(tmp_path) -> dict:
    path = tmp_path / "repo" / "skills" / "demo" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(SKILL_MD)
    return load_skill(path)


def _dataset(n_holdout=4) -> EvalDataset:
    ex = lambda i: EvalExample(task_input=f"task {i}", expected_behavior="reports back")  # noqa: E731
    return EvalDataset(train=[ex(i) for i in range(4)], val=[ex(10)], holdout=[ex(20 + i) for i in range(n_holdout)])


# ── dataset handling ───────────────────────────────────────────────────────

class _FakeBuilder:
    calls = 0

    def __init__(self, config):
        pass

    def generate(self, artifact_text, artifact_type="skill", seed=None):
        _FakeBuilder.calls += 1
        return _dataset()


def test_synthetic_dataset_is_saved_to_dataset_path_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(evolve_skill, "SyntheticDatasetBuilder", _FakeBuilder)
    _FakeBuilder.calls = 0
    skill, target = _skill(tmp_path), tmp_path / "my-dataset"
    config = EvolutionConfig(hermes_agent_path=tmp_path / "repo")

    first = build_dataset(config, skill, "demo", "synthetic", str(target), seed=0)
    assert (target / "train.jsonl").exists() and _FakeBuilder.calls == 1
    second = build_dataset(config, skill, "demo", "synthetic", str(target), seed=0)
    assert _FakeBuilder.calls == 1 and len(second.all_examples) == len(first.all_examples)
    build_dataset(config, skill, "demo", "synthetic", str(target), seed=0, regenerate=True)
    assert _FakeBuilder.calls == 2


def test_golden_source_needs_a_path(tmp_path):
    with pytest.raises(click.UsageError):
        build_dataset(EvolutionConfig(hermes_agent_path=tmp_path), _skill(tmp_path), "demo", "golden", None, 0)


def test_default_eval_size_gives_a_20_10_10_split():
    config = EvolutionConfig(hermes_agent_path=None)
    assert config.eval_dataset_size == 40
    assert int(40 * config.train_ratio) == 20 and int(40 * config.val_ratio) == 10


# ── cost ───────────────────────────────────────────────────────────────────

def test_cost_uses_each_roles_model_and_needs_every_price():
    budget = {"tokens_by_role": {"forward": {"prompt_tokens": 1_000_000, "completion_tokens": 0},
                                 "rewrite": {"prompt_tokens": 0, "completion_tokens": 500_000}}}
    roles = RunSettings(optimizer_model="big", eval_model="small").role_models()
    prices = {"small": {"input": 0.4, "output": 1.6}, "big": {"input": 2.0, "output": 8.0}}
    assert run_cost(budget, roles, prices) == pytest.approx(0.4 + 4.0)
    assert run_cost(budget, roles, {"small": prices["small"]}) is None
    assert run_cost(budget, roles, None) is None


# ── comparison harness ─────────────────────────────────────────────────────

IMPROVED_BODY = "# Demo\n\n## Steps\n1. Do the thing.\n2. Report back, citing the file."


def _stub_run(fail_for=()):
    def run(settings, config, skill, dataset, validator, log_dir):
        if settings.optimizer in fail_for:
            raise RuntimeError("provider error")
        body = IMPROVED_BODY if settings.optimizer == "textgrad" else skill["body"]
        budget = {"llm_calls": 50 + settings.seed, "prompt_tokens": 1000, "completion_tokens": 200,
                  "tokens_by_role": {"forward": {"prompt_tokens": 1000, "completion_tokens": 200}}}
        result = OptimizeResult(evolved_body=body, baseline_val_score=0.5, best_val_score=0.6, budget=budget)
        return RunOutcome(settings, result, body, 1.5)
    return run


def _stub_score(bodies, holdout, eval_model, judge_model):
    return {label: [0.9 if "citing" in body else 0.5 for _ in holdout] for label, body in bodies.items()}, {}


def test_compare_skill_reports_gains_against_the_noise_floor(tmp_path):
    skill = _skill(tmp_path)
    config = EvolutionConfig(hermes_agent_path=tmp_path / "repo")
    section = compare_skill("demo", skill, config, _dataset(), ["gepa", "textgrad"], [0, 1], RunSettings(),
                            tmp_path / "out", {"openai/gpt-4.1-mini": {"input": 1.0, "output": 1.0}},
                            run=_stub_run(), score=_stub_score)

    assert section["noise_floor"]["mean"] == 0.0
    tg = [r for r in section["runs"] if r["optimizer"] == "textgrad"]
    gepa = [r for r in section["runs"] if r["optimizer"] == "gepa"]
    assert all(r["beats_noise"] and r["changed"] and r["delta"]["mean"] == pytest.approx(0.4) for r in tg)
    assert all(not r["beats_noise"] and not r["changed"] for r in gepa)
    assert section["summary"]["textgrad"]["seeds_beating_noise"] == 2
    assert tg[0]["cost_usd"] == pytest.approx(0.0012)
    assert "citing the file" in (tmp_path / "out" / "demo" / "textgrad_s0" / "skill.diff").read_text()


def test_a_failed_run_is_recorded_and_the_rest_still_run(tmp_path):
    skill = _skill(tmp_path)
    config = EvolutionConfig(hermes_agent_path=tmp_path / "repo")
    section = compare_skill("demo", skill, config, _dataset(), ["miprov2", "textgrad"], [0], RunSettings(),
                            tmp_path / "out", None, run=_stub_run(fail_for={"miprov2"}), score=_stub_score)

    assert "provider error" in section["runs"][0]["error"]
    assert section["runs"][1]["holdout"] == pytest.approx(0.9)
    report = render_report({"settings": {"optimizer_model": "a", "eval_model": "b", "judge": "b",
                                         "max_llm_calls": 300}, "seeds": [0], "skills": {"demo": section}})
    assert "failed: RuntimeError: provider error" in report
    assert "| textgrad | 0 | 0.900 |" in report and "n/a" in report


def test_compare_writes_results_and_report(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _skill(tmp_path)
    ds_root = tmp_path / "datasets"
    _dataset().save(ds_root / "demo")
    monkeypatch.setattr(compare_optimizers, "run_optimizer", _stub_run())
    monkeypatch.setattr(compare_optimizers, "score_holdout", _stub_score)

    results = compare_optimizers.compare(["demo", "missing"], ["textgrad"], [0], RunSettings(),
                                         hermes_repo=str(repo), dataset_root=str(ds_root),
                                         output_dir=str(tmp_path / "cmp"))

    assert "error" in results["skills"]["missing"]
    saved = json.loads((tmp_path / "cmp" / "results.json").read_text())
    assert saved["skills"]["demo"]["runs"][0]["holdout"] == pytest.approx(0.9)
    assert "## demo" in Path(tmp_path / "cmp" / "report.md").read_text()
