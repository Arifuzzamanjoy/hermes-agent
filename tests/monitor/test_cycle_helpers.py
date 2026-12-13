import json
import os
import time

import click
import pytest

from evolution.monitor.cycle import CycleLock, MonitorConfig, job_calls, job_scores, load_state, pr_body, save_state
from evolution.monitor.triage import Job


def test_config_paths_are_relative_to_the_config_file(tmp_path):
    (tmp_path / "conf").mkdir()
    path = tmp_path / "conf" / "c.json"
    path.write_text(json.dumps({"hermes_repo": "../repo", "events": ["ev.jsonl"], "output_dir": "out",
                                "thresholds": {"min_calls": 5},
                                "tool_code": {"x": {"objective_tests": ["t/test_x.py"]}},
                                "tool_descriptions": {"eval_source": "golden", "dataset_path": "d.jsonl"}}))
    cfg = MonitorConfig.load(path)
    assert cfg.hermes_repo == str((tmp_path / "repo").resolve())
    assert cfg.events == [str((tmp_path / "conf" / "ev.jsonl").resolve())]
    assert cfg.output_dir == str(tmp_path / "conf" / "out")
    assert cfg.thresholds.min_calls == 5 and cfg.thresholds.min_confusions == 3
    assert cfg.tool_code["x"]["objective_tests"] == [str((tmp_path / "conf" / "t" / "test_x.py").resolve())]
    assert cfg.tool_descriptions["dataset_path"] == str((tmp_path / "conf" / "d.jsonl").resolve())


def test_objective_tests_fall_back_to_the_hermes_repo(tmp_path):
    (tmp_path / "conf").mkdir()
    (tmp_path / "repo" / "repro").mkdir(parents=True)
    (tmp_path / "repo" / "repro" / "test_edge.py").write_text("def test_x(): pass\n")
    (tmp_path / "conf" / "local").mkdir()
    (tmp_path / "conf" / "local" / "test_here.py").write_text("def test_y(): pass\n")
    path = tmp_path / "conf" / "c.json"
    path.write_text(json.dumps({"hermes_repo": "../repo", "tool_code": {"x": {"objective_tests": [
        "repro/test_edge.py", "local/test_here.py"]}}}))
    cfg = MonitorConfig.load(path)
    assert cfg.tool_code["x"]["objective_tests"] == [
        str((tmp_path / "repo" / "repro" / "test_edge.py").resolve()),
        str((tmp_path / "conf" / "local" / "test_here.py").resolve())]


def test_state_round_trip(tmp_path):
    path = tmp_path / "s" / "state.json"
    assert load_state(path) == {"last_cycle": None, "history": {}}
    save_state(path, {"last_cycle": "x", "history": {"a": {"status": "accepted"}}})
    assert load_state(path)["history"]["a"]["status"] == "accepted"


def test_lock_blocks_a_second_cycle_and_clears_when_stale(tmp_path):
    lock = tmp_path / ".lock"
    with CycleLock(lock):
        with pytest.raises(click.ClickException):
            with CycleLock(lock):
                pass
    assert not lock.exists()
    lock.write_text("123")
    old = time.time() - 7 * 3600
    os.utime(lock, (old, old))
    with CycleLock(lock):
        assert lock.read_text() == str(os.getpid())


def test_calls_scores_and_pr_body():
    phase4 = {"budget": {"llm_calls": 3}, "baseline_score": 0.25, "evolved_score": 1.0, "file": "tools/t.py",
              "max_llm_calls": 40}
    phase2 = {"optimization": {"budget": {"llm_calls": 30}}, "holdout_budget": {"llm_calls": 6},
              "dataset_budget": {"llm_calls": 4}, "holdout_baseline": {"mean_score": 0.5},
              "holdout_evolved": {"mean_score": 0.75}, "changed_tools": ["search_files"]}
    assert job_calls(phase4) == 3 and job_calls(phase2) == 40 and job_calls({}) == 0
    assert job_scores(phase4) == (0.25, 1.0) and job_scores(phase2) == (0.5, 0.75)
    body = pr_body(Job("tool_code", "count", 1, "6 of 30 calls failed (20%)"), phase4, "pytest -q")
    assert body.startswith("Before: 6 of 30 calls failed (20%)")
    assert "\n\nAfter: " in body and "0.250 -> 1.000" in body and "Verified with `pytest -q`" in body
    assert "`tools/t.py`" in body
    body = pr_body(Job("tool_description", "search_files", 1, "look-alike"), phase2, None)
    assert "No extra verification" in body and "`search_files`" in body
