import json
import os
import time
from datetime import datetime, timedelta, timezone

from evolution.monitor.signals import is_correction, is_tool_error, read_events, read_sessions


def session(*turns):
    return {"session_id": "s", "messages": list(turns)}


def call(cid, name):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "function": {"name": name,
                                                                                         "arguments": "{}"}}]}


def result(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def test_error_and_correction_detection():
    assert is_tool_error("Error: file not found")
    assert is_tool_error('{"success": false, "message": "x"}')
    assert is_tool_error('{"error": "permission denied"}')
    assert is_tool_error("Traceback (most recent call last):\n  File ...")
    assert not is_tool_error('{"success": true, "content": "error handling is fine"}')
    assert not is_tool_error("All 3 tests passed")
    assert is_correction("No, I meant the other file")
    assert is_correction("that's wrong")
    assert not is_correction("Nothing else, thanks")
    assert not is_correction("Now run the tests")


def test_sessions_give_counts_per_tool(tmp_path):
    data = session(
        {"role": "user", "content": "read the config please"},
        call("1", "read_file"), result("1", "Error: no such file"),
        call("2", "read_file"), result("2", "contents"),
        call("3", "search_file_contents"), result("3", "Error: unknown tool"),
        call("4", "fly_to_moon"),
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "No, that is the wrong file"},
    )
    (tmp_path / "a.json").write_text(json.dumps(data))
    (tmp_path / "broken.json").write_text("{not json")
    s = read_sessions(tmp_path, ["read_file", "search_files", "terminal"])
    assert s.sessions == 1 and s.user_turns == 2 and s.corrections == 1
    assert s.tool_calls["read_file"] == 2 and s.tool_errors["read_file"] == 1
    assert s.confusions["search_files"] == 1 and s.unknown_tools["fly_to_moon"] == 1
    assert s.error_rate("read_file") == 0.5


def test_old_sessions_and_events_are_left_out(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps(session(call("1", "read_file"))))
    old = time.time() - 30 * 86400
    os.utime(path, (old, old))
    since = datetime.now(timezone.utc) - timedelta(days=7)
    assert read_sessions(tmp_path, ["read_file"], since).sessions == 0
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join([
        json.dumps({"target": "skill", "name": "github-pr", "kind": "failure", "time": "2020-01-01T00:00:00Z"}),
        json.dumps({"target": "skill", "name": "github-pr", "kind": "failure"}),
        json.dumps({"target": "nonsense", "name": "x"}),
        "garbage",
    ]))
    s = read_events([events], since)
    assert [(e.target, e.name) for e in s.events] == [("skill", "github-pr")]
