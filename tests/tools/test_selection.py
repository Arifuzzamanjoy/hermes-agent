import json

from evolution.core.llm import LLMBudget, LLMClient
from evolution.tools import selection
from evolution.tools.tool_catalog import ToolParam, ToolSpec

TOOLS = {
    "read_file": ToolSpec("read_file", "Read a file.", [ToolParam("path", "string", True)]),
    "terminal": ToolSpec("terminal", "Run a command.", [ToolParam("command", "string", True)]),
}
RUBRIC = selection.rubric("read_file", ["path"])


def test_frame_and_rubric_round_trip():
    task = selection.frame("Show me notes.txt")
    assert selection.unframe(task) == "Show me notes.txt"
    assert selection.parse_rubric(RUBRIC) == ("read_file", ["path"])
    assert selection.parse_rubric(selection.rubric("none", [])) == ("none", [])


def test_judge_scores_exactly():
    judge = selection.SelectionJudge(TOOLS)
    right = judge.score("", RUBRIC, '{"tool": "read_file", "arguments": {"path": "a"}}', "")
    assert right.composite == 1.0
    partial = judge.score("", RUBRIC, '```json\n{"tool": "read_file", "arguments": {}}\n```', "")
    assert abs(partial.composite - 0.7) < 1e-9 and "Missing argument" in partial.feedback
    invented = judge.score("", RUBRIC, '{"tool": "read_file", "arguments": {"path": 1, "mode": "r"}}', "")
    assert abs(invented.composite - 0.9) < 1e-9 and "mode" in invented.feedback
    wrong = judge.score("", RUBRIC, '{"tool": "terminal", "arguments": {"command": "cat a"}}', "")
    assert wrong.composite == 0.0 and "terminal" in wrong.feedback and "read_file" in wrong.feedback
    assert judge.score("", RUBRIC, "I would read it", "").composite == 0.0
    assert "not a tool" in judge.score("", RUBRIC, '{"tool": "cat"}', "").feedback


def test_length_penalty_only_for_growth():
    judge = selection.SelectionJudge(TOOLS, baseline_chars=100, length_weight=0.1)
    reply = '{"tool": "read_file", "arguments": {"path": "a"}}'
    assert judge.score("", RUBRIC, reply, "x" * 90).composite == 1.0
    assert abs(judge.score("", RUBRIC, reply, "x" * 200).composite - 0.9) < 1e-9


def test_stratified_split_puts_every_tool_in_every_split():
    examples = [selection.example(f"r{i}", tool, []) for tool in ("a", "b", "c") for i in range(4)]
    examples.append(selection.example("lonely", "d", []))
    data = selection.stratified_split(examples, seed=1)
    for split in (data.train, data.val, data.holdout):
        assert {"a", "b", "c"} <= {ex.category for ex in split}
    assert [ex.category for ex in data.train].count("d") == 1
    assert len(data.all_examples) == 13
    assert selection.stratified_split(examples, seed=1).train == data.train


def test_golden_load_and_save(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps({"request": "cat a", "tool": "read_file", "arguments": ["path"]}) + "\n")
    examples = selection.load_golden(path)
    out = tmp_path / "out" / "g.jsonl"
    selection.save_examples(examples, out)
    assert json.loads(out.read_text())["request"] == "cat a"


def _client(replies):
    replies = list(replies)

    def transport(**kwargs):
        return {"choices": [{"message": {"content": replies.pop(0)}}], "usage": {}}

    return LLMClient("scripted", LLMBudget(), role="x", transport=transport)


def test_generate_examples_keeps_only_known_arguments():
    tools = list(TOOLS.values())
    client = _client([
        json.dumps([{"request": "open notes", "arguments": ["path", "bogus"]}, {"request": ""}]),
        "not json",
    ])
    examples = selection.generate_examples(tools, client, per_tool=2)
    assert len(examples) == 1
    assert selection.parse_rubric(examples[0].expected_behavior) == ("read_file", ["path"])


def test_evaluate_and_per_tool_regressions():
    examples = [selection.example("a", "read_file", ["path"]), selection.example("b", "terminal", ["command"])]
    judge = selection.SelectionJudge(TOOLS)
    base = selection.evaluate("body", examples, _client(['{"tool": "read_file", "arguments": {"path": 1}}',
                                                        '{"tool": "terminal", "arguments": {"command": 1}}']),
                              judge)
    evo = selection.evaluate("body", examples, _client(['{"tool": "read_file", "arguments": {"path": 1}}',
                                                       '{"tool": "read_file", "arguments": {}}']), judge)
    assert base.accuracy == 1.0 and evo.accuracy == 0.5
    assert selection.tool_regressions(base, evo) == ["terminal: 1/1 -> 0/1"]
    assert selection.tool_regressions(base, evo, max_drop=1.0) == []
    assert selection.tool_regressions(evo, base) == []
