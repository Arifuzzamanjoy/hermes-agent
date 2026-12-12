"""Usage signals for the improvement loop.

Two sources, both read-only:

- Hermes Agent session transcripts (``~/.hermes/sessions/*.json``, an
  OpenAI-style message list): per tool, how often it was called and how often
  its result was an error; calls to tool names that do not exist (a sign that
  descriptions mislead the model, attributed to the closest real tool); and
  user turns that correct the agent ("no, ...", "that's wrong", ...).
- Event files (JSON lines) for anything else worth acting on, from CI, a
  feedback form or by hand: ``{"target": "tool_code" | "tool_description" |
  "prompt_section" | "skill", "name": "...", "kind": "failure" | "complaint" |
  "success", "note": "...", "time": "2026-12-01T10:00:00Z"}``.

Only counts and short notes leave this module; message contents are not kept.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

TARGET_KINDS = ("tool_code", "tool_description", "prompt_section", "skill")
_CORRECTION = re.compile(
    r"^\s*(no\b[,.! ]|nope\b|that'?s (not|wrong|incorrect)|wrong\b|incorrect\b|you (didn'?t|forgot|missed|broke)|"
    r"not what i (asked|wanted|meant)|this is (wrong|not)|why did you|undo\b|stop\b)", re.IGNORECASE)


def is_tool_error(content) -> bool:
    if isinstance(content, list):
        content = " ".join(str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)
    if not isinstance(content, str):
        return False
    text = content.strip()
    low = text[:400].lower()
    if low.startswith(("error", "exception", "failed", "fatal")) or "traceback (most recent call last)" in low:
        return True
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            return False
        if isinstance(data, dict):
            return bool(data.get("error")) or data.get("success") is False or data.get("ok") is False
    return False


def is_correction(text) -> bool:
    return isinstance(text, str) and bool(_CORRECTION.match(text))


@dataclass
class Event:
    target: str
    name: str
    kind: str
    note: str = ""
    time: Optional[str] = None


@dataclass
class Signals:
    since: Optional[str] = None
    sessions: int = 0
    user_turns: int = 0
    corrections: int = 0
    tool_calls: Counter = field(default_factory=Counter)
    tool_errors: Counter = field(default_factory=Counter)
    confusions: Counter = field(default_factory=Counter)  # real tool -> calls to a look-alike name
    unknown_tools: Counter = field(default_factory=Counter)  # bad names with no close real tool
    events: list[Event] = field(default_factory=list)
    error_samples: dict = field(default_factory=lambda: defaultdict(list))

    def error_rate(self, tool: str) -> float:
        return self.tool_errors[tool] / self.tool_calls[tool] if self.tool_calls[tool] else 0.0

    def to_dict(self) -> dict:
        return {
            "since": self.since, "sessions": self.sessions, "user_turns": self.user_turns,
            "corrections": self.corrections, "tool_calls": dict(self.tool_calls),
            "tool_errors": dict(self.tool_errors), "confusions": dict(self.confusions),
            "unknown_tools": dict(self.unknown_tools),
            "events": [e.__dict__ for e in self.events],
        }


def _parse_time(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def read_sessions(sessions_dir: Path, known_tools: Iterable[str], since: Optional[datetime] = None,
                  signals: Optional[Signals] = None) -> Signals:
    signals = signals or Signals()
    known = set(known_tools)
    folder = Path(sessions_dir).expanduser()
    if not folder.is_dir():
        return signals
    for path in sorted(folder.glob("*.json")):
        try:
            if since and datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) < since:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        messages = data.get("messages") if isinstance(data, dict) else data
        if not isinstance(messages, list):
            continue
        signals.sessions += 1
        call_names: dict[str, str] = {}
        after_assistant = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "user":
                signals.user_turns += 1
                if after_assistant and is_correction(msg.get("content")):
                    signals.corrections += 1
                after_assistant = False
            elif role == "assistant":
                after_assistant = True
                for call in msg.get("tool_calls") or []:
                    name = ((call or {}).get("function") or {}).get("name") or (call or {}).get("name")
                    if not name:
                        continue
                    call_names[call.get("id", "")] = name
                    if known and name not in known:
                        close = difflib.get_close_matches(name, sorted(known), n=1, cutoff=0.6)
                        if close:
                            signals.confusions[close[0]] += 1
                        else:
                            signals.unknown_tools[name] += 1
                    else:
                        signals.tool_calls[name] += 1
            elif role == "tool":
                name = msg.get("name") or call_names.get(msg.get("tool_call_id", ""))
                if name and (not known or name in known) and is_tool_error(msg.get("content")):
                    signals.tool_errors[name] += 1
                    if len(signals.error_samples[name]) < 3:
                        signals.error_samples[name].append(str(msg.get("content"))[:200])
    return signals


def read_events(paths: Iterable[Path], since: Optional[datetime] = None,
                signals: Optional[Signals] = None) -> Signals:
    signals = signals or Signals()
    for path in paths:
        path = Path(path).expanduser()
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("target") not in TARGET_KINDS or not row.get("name"):
                continue
            when = _parse_time(row.get("time"))
            if since and when and when < since:
                continue
            signals.events.append(Event(row["target"], str(row["name"]), str(row.get("kind", "failure")),
                                        str(row.get("note", ""))[:300], row.get("time")))
    return signals
