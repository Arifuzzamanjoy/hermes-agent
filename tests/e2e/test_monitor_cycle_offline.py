"""Phase 5 end to end, offline: session logs from a toy hermes-agent, a cycle
that triages them into a Phase 2 and a Phase 4 job, runs both against a
scripted model, and leaves reviewable branches in private clones."""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from evolution.monitor.cycle import MonitorConfig, run_cycle
from tests.e2e.scripted import ScriptedWorld
from tests.e2e.test_tool_code_offline import FIX, GUARD, OBJECTIVE, REGISTRY, TOOL
from tests.e2e.test_tool_descriptions_offline import FILES_TOOL, ROWS, TERMINAL_TOOL, agent, improve
from tests.fake_llm_server import fake_llm_server, system_of

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


class Model:
    """Code edits for Phase 4, the scripted DSPy world for Phase 2."""

    def __init__(self):
        self.world = ScriptedWorld(agent=agent, improve=improve)
        self.calls = 0

    def __call__(self, messages, model):
        self.calls += 1
        if system_of(messages).startswith("You improve the code of one Python file"):
            return FIX
        return self.world(messages, model)


def call(cid, name, args="{}"):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                                                                 "function": {"name": name, "arguments": args}}]}


def tool(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def write_sessions(folder, n=10):
    """count_words fails 40% of the time; the agent keeps calling a look-alike of search_files."""
    folder.mkdir(parents=True, exist_ok=True)
    for s in range(n):
        msgs = [{"role": "user", "content": "count the words in my draft"}]
        for i in range(3):
            cid = f"{s}-{i}"
            msgs += [call(cid, "count_words"), tool(cid, "Error: wrong count" if i == 0 and s % 5 < 3 else "12")]
        msgs += [call(f"{s}-x", "search_file_contents"), tool(f"{s}-x", "Error: unknown tool"),
                 {"role": "assistant", "content": "Done."}, {"role": "user", "content": "thanks"}]
        (folder / f"session_{s}.json").write_text(json.dumps({"session_id": str(s), "messages": msgs}))


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "hermes-agent"
    for rel, text in {"tools/__init__.py": "", "tools/registry.py": REGISTRY, "tools/text_tools.py": TOOL,
                      "tools/file_tools.py": FILES_TOOL, "tools/terminal_tool.py": TERMINAL_TOOL,
                      "tests/tools/test_text_tools.py": GUARD}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(GIT + ["add", "."], cwd=repo, check=True)
    subprocess.run(GIT + ["commit", "-qm", "init"], cwd=repo, check=True)

    conf = tmp_path / "loop"
    (conf / "repro").mkdir(parents=True)
    (conf / "repro" / "test_whitespace.py").write_text(OBJECTIVE)
    (conf / "selection.jsonl").write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    write_sessions(tmp_path / "sessions")
    config = {
        "hermes_repo": "../hermes-agent",
        "sessions_dir": str(tmp_path / "sessions"),
        "output_dir": "out",
        "max_jobs": 2, "max_llm_calls": 700, "iterations": 2,
        "optimizer": "gepa", "optimizer_model": "openai/fake-optimizer", "eval_model": "openai/fake-agent",
        "tool_descriptions": {"eval_source": "golden", "dataset_path": "selection.jsonl",
                              "tools": ["read_file", "search_files", "terminal"]},
        "tool_code": {"count_words": {"objective_tests": ["repro/test_whitespace.py"], "iterations": 2}},
        "verify_command": f"{sys.executable} -m pytest -q -p no:cacheprovider tests",
        "git_author": {"name": "Loop Tester", "email": "loop@example.com"},
    }
    path = conf / "config.json"
    path.write_text(json.dumps(config))
    return repo, path, tmp_path


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def test_a_cycle_turns_usage_signals_into_reviewable_branches(setup, monkeypatch):
    repo, config_path, tmp = setup
    cfg = MonitorConfig.load(config_path)
    before = git(repo, "rev-parse", "HEAD"), git(repo, "branch", "--list"), git(repo, "status", "--porcelain")
    model = Model()
    now = datetime.now(timezone.utc) + timedelta(minutes=1)
    with fake_llm_server(model, monkeypatch):
        summary = run_cycle(cfg, now=now)

    assert summary["signals"]["tool_errors"]["count_words"] == 6
    assert summary["signals"]["confusions"] == {"search_files": 10}
    results = {r["job"]["kind"] + ":" + r["job"]["name"]: r for r in summary["results"]}
    assert set(results) == {"tool_code:count_words", "tool_description:search_files"}, summary["notes"]
    for key, res in results.items():
        assert res["status"] == "accepted", (key, res["reason"])
        work = res["workdir"]
        log = git(work, "log", "--format=%an <%ae>%n%B", "-1", res["branch"])
        assert log.startswith("Loop Tester <loop@example.com>")
        assert "Before:" in log and "After:" in log
        assert git(work, "rev-parse", "--abbrev-ref", "HEAD").strip() == res["branch"]
    code = results["tool_code:count_words"]
    assert "text.split()" in git(code["workdir"], "show", code["branch"] + ":tools/text_tools.py")
    desc = results["tool_description:search_files"]
    assert "Also finds matching" in git(desc["workdir"], "show", desc["branch"] + ":tools/file_tools.py")

    # the user's checkout: same commit, no new branches, no edits, nothing pushed anywhere
    after = git(repo, "rev-parse", "HEAD"), git(repo, "branch", "--list"), git(repo, "status", "--porcelain")
    assert after == before
    assert not git(repo, "remote").strip()

    cycle_dir = config_path.parent / "out" / "cycles" / summary["cycle"]
    report = (cycle_dir / "report.md").read_text()
    assert "## Ready for review" in report and "Nothing was pushed" in report
    assert f"push -u origin {code['branch']}" in report and "gh pr create" in report
    assert summary["llm_calls_charged"] <= cfg.max_llm_calls
    assert model.calls == sum(r["llm_calls"] for r in summary["results"])
    state = json.loads((config_path.parent / "out" / "state.json").read_text())
    assert set(state["history"]) == set(results)

    # new activity a day later: both targets still look bad, but they are in their cooldown
    later = now + timedelta(hours=12)
    for f in (tmp / "sessions").glob("*.json"):
        os.utime(f, (later.timestamp(), later.timestamp()))
    calls = model.calls
    with fake_llm_server(model, monkeypatch):
        second = run_cycle(cfg, now=now + timedelta(days=1))
    assert second["jobs"] == [] and model.calls == calls
    assert sum("cooldown" in n for n in second["notes"]) == 2


def test_a_dry_run_plans_without_calls_clones_or_state(setup, monkeypatch):
    repo, config_path, _ = setup
    cfg = MonitorConfig.load(config_path)
    model = Model()
    with fake_llm_server(model, monkeypatch):
        summary = run_cycle(cfg, dry_run=True, now=datetime.now(timezone.utc) + timedelta(minutes=1))
    assert len(summary["jobs"]) == 2 and summary["results"] == [] and model.calls == 0
    out = config_path.parent / "out"
    assert not (out / "state.json").exists()
    assert not (out / "cycles" / summary["cycle"] / "work").exists()
    assert "(planned)" in (out / "cycles" / summary["cycle"] / "report.md").read_text()


def test_a_failing_verify_command_keeps_the_branch_out_of_review(setup, monkeypatch):
    repo, config_path, _ = setup
    data = json.loads(config_path.read_text())
    data["verify_command"] = f'{sys.executable} -c "raise SystemExit(3)"'
    data["max_jobs"] = 1
    data["tool_descriptions"]["tools"] = None
    config_path.write_text(json.dumps(data))
    cfg = MonitorConfig.load(config_path)
    cfg.max_jobs = 1
    with fake_llm_server(Model(), monkeypatch):
        summary = run_cycle(cfg, now=datetime.now(timezone.utc) + timedelta(minutes=1))
    (res,) = summary["results"]
    assert res["status"] == "rejected" and "verify command failed (exit 3)" in res["reason"]
    report = (config_path.parent / "out" / "cycles" / summary["cycle"] / "report.md").read_text()
    assert "Ready for review" not in report


def test_a_small_budget_skips_jobs_instead_of_overspending(setup, monkeypatch):
    _, config_path, _ = setup
    cfg = MonitorConfig.load(config_path)
    cfg.max_llm_calls = 15
    model = Model()
    with fake_llm_server(model, monkeypatch):
        summary = run_cycle(cfg, now=datetime.now(timezone.utc) + timedelta(minutes=1))
    assert model.calls <= 15
    assert any("budget is spent" in n for n in summary["notes"]) or len(summary["results"]) == 2
