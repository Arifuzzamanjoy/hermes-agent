from collections import Counter
from datetime import datetime, timedelta, timezone

from evolution.monitor.signals import Event, Signals
from evolution.monitor.triage import Thresholds, triage

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def run(signals, **kw):
    args = dict(thresholds=Thresholds(), tool_code={}, prompt_sections=[], description_tools=None, history={},
                now=NOW, cooldown_days=7, max_jobs=5)
    args.update(kw)
    return triage(signals, **args)


def test_tool_errors_need_an_objective_to_become_a_job():
    s = Signals(tool_calls=Counter(read_file=40, terminal=40), tool_errors=Counter(read_file=12, terminal=1))
    jobs, notes = run(s)
    assert jobs == [] and any("read_file" in n and "no objective" in n for n in notes)
    jobs, _ = run(s, tool_code={"read_file": {"objective_tests": ["t.py"]}})
    assert [j.key for j in jobs] == ["tool_code:read_file"]
    assert jobs[0].options == {"objective_tests": ["t.py"]}


def test_quiet_tools_and_low_error_rates_are_ignored():
    s = Signals(tool_calls=Counter(read_file=5), tool_errors=Counter(read_file=5))
    assert run(s, tool_code={"read_file": {}})[0] == []


def test_confusions_corrections_and_events():
    s = Signals(confusions=Counter(search_files=4), user_turns=40, corrections=12,
                events=[Event("skill", "github-pr", "failure")] * 3 + [Event("skill", "other", "success")] * 5)
    jobs, notes = run(s, prompt_sections=["TASK_COMPLETION_GUIDANCE"], description_tools=["read_file"])
    keys = {j.key: j for j in jobs}
    assert keys["tool_description:search_files"].options["tools"] == ["read_file", "search_files"]
    assert keys["prompt_section:TASK_COMPLETION_GUIDANCE"].options["sections"] == ["TASK_COMPLETION_GUIDANCE"]
    assert "skill:github-pr" in keys and "skill:other" not in keys


def test_cooldown_and_job_cap():
    s = Signals(confusions=Counter(a_tool=9, b_tool=5, c_tool=4))
    history = {"tool_description:a_tool": {"time": (NOW - timedelta(days=2)).isoformat(), "status": "rejected"}}
    jobs, notes = run(s, history=history, max_jobs=1)
    assert [j.key for j in jobs] == ["tool_description:b_tool"]
    assert any("a_tool" in n and "cooldown" in n for n in notes)
    assert any("c_tool" in n and "later cycle" in n for n in notes)
    old = {"tool_description:a_tool": {"time": (NOW - timedelta(days=9)).isoformat(), "status": "accepted"}}
    assert run(s, history=old, max_jobs=1)[0][0].key == "tool_description:a_tool"
