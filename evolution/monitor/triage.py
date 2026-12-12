"""Turn signals into a short, ranked list of evolution jobs.

A target becomes a job only when its signal clears a threshold, it has what
its phase needs to judge a change (Phase 4 needs objective tests or a score
command for that tool; Phase 3 needs sections to evolve), and it is not in
its cooldown after a recent run. Everything else lands in the report as a
note, so nothing is dropped silently.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from evolution.monitor.signals import Signals


@dataclass
class Thresholds:
    min_calls: int = 20
    tool_error_rate: float = 0.15
    min_confusions: int = 3
    min_user_turns: int = 30
    correction_rate: float = 0.2
    min_events: int = 3


@dataclass
class Job:
    kind: str
    name: str
    priority: float
    reason: str
    options: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.name}"


def _events(signals: Signals) -> Counter:
    return Counter((e.target, e.name) for e in signals.events if e.kind in ("failure", "complaint"))


def in_cooldown(history: dict, key: str, now: datetime, days: float) -> Optional[str]:
    last = history.get(key)
    if not last:
        return None
    when = datetime.fromisoformat(last["time"])
    if now - when < timedelta(days=days):
        return f"ran {when:%Y-%m-%d} ({last['status']}); cooldown {days:g} days"
    return None


def triage(signals: Signals, *, thresholds: Thresholds, tool_code: dict, prompt_sections: list[str],
           description_tools: Optional[list[str]], history: dict, now: datetime, cooldown_days: float,
           max_jobs: int) -> tuple[list[Job], list[str]]:
    t = thresholds
    jobs: list[Job] = []
    notes: list[str] = []
    events = _events(signals)

    for tool, calls in sorted(signals.tool_calls.items()):
        rate = signals.error_rate(tool)
        extra = events[("tool_code", tool)]
        if (calls >= t.min_calls and rate >= t.tool_error_rate) or extra >= t.min_events:
            reason = f"{signals.tool_errors[tool]} of {calls} calls failed ({rate:.0%})" + (
                f", {extra} reported failures" if extra else "")
            if tool not in tool_code:
                notes.append(f"tool_code:{tool}: {reason}, but no objective tests or score command are configured "
                             "for it, so a change could not be judged")
                continue
            jobs.append(Job("tool_code", tool, rate * math.log1p(calls) + 0.1 * extra, reason, dict(tool_code[tool])))
    for (target, name), count in sorted(events.items()):
        if target == "tool_code" and name not in signals.tool_calls and count >= t.min_events:
            if name in tool_code:
                jobs.append(Job("tool_code", name, 0.1 * count, f"{count} reported failures", dict(tool_code[name])))
            else:
                notes.append(f"tool_code:{name}: {count} reported failures, but no objective is configured")

    for tool, count in sorted(signals.confusions.items()):
        extra = events[("tool_description", tool)]
        if count + extra >= t.min_confusions:
            tools = sorted(set(description_tools or []) | {tool}) if description_tools else None
            jobs.append(Job("tool_description", tool, 0.2 * (count + extra),
                            f"{count} calls used a look-alike name" + (f", {extra} reports" if extra else ""),
                            {"tools": tools}))
    for (target, name), count in sorted(events.items()):
        if target == "tool_description" and name not in signals.confusions and count >= t.min_events:
            tools = sorted(set(description_tools or []) | {name}) if description_tools else None
            jobs.append(Job("tool_description", name, 0.2 * count, f"{count} reports", {"tools": tools}))

    rate = signals.corrections / signals.user_turns if signals.user_turns else 0.0
    prompt_events = sum(c for (target, _), c in events.items() if target == "prompt_section")
    if (signals.user_turns >= t.min_user_turns and rate >= t.correction_rate) or prompt_events >= t.min_events:
        reason = f"{signals.corrections} of {signals.user_turns} user turns corrected the agent ({rate:.0%})"
        if prompt_sections:
            jobs.append(Job("prompt_section", ",".join(prompt_sections), rate + 0.05 * prompt_events, reason,
                            {"sections": list(prompt_sections)}))
        else:
            notes.append(f"prompt_section: {reason}, but no sections are configured to evolve")

    for (target, name), count in sorted(events.items()):
        if target == "skill" and count >= t.min_events:
            jobs.append(Job("skill", name, 0.15 * count, f"{count} reported failures"))

    ready = []
    seen = set()
    for job in sorted(jobs, key=lambda j: -j.priority):
        if job.key in seen:
            continue
        seen.add(job.key)
        why = in_cooldown(history, job.key, now, cooldown_days)
        if why:
            notes.append(f"{job.key}: {job.reason}; skipped, {why}")
            continue
        ready.append(job)
    for job in ready[max_jobs:]:
        notes.append(f"{job.key}: {job.reason}; left for a later cycle (max {max_jobs} jobs per cycle)")
    return ready[:max_jobs], notes
