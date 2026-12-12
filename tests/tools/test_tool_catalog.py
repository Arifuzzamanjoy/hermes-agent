import json

import pytest

from evolution.tools.tool_catalog import (
    WriteBackError,
    extract_tools,
    load_tools_json,
    rewrite_descriptions,
    tools_in_source,
    unified_patch,
)

SOURCE = '''from tools.registry import registry

SHARED = "Shared description used twice."
NAME = "named_tool"

A = {"name": "alpha", "description": "Alpha does a.", "parameters": {"type": "object",
     "properties": {"x": {"type": "integer", "description": "the x"}}, "required": ["x"]}}
B = {"name": "beta", "description": SHARED, "parameters": {"type": "object", "properties": {}}}
C = {"name": "gamma", "description": SHARED, "parameters": {}}
D = {"name": "delta", "description": f"Built {NAME}", "parameters": {}}
E = {"name": NAME, "description": "Named " "tool.", "parameters": {}}
'''


def test_static_descriptions_are_found_and_dynamic_ones_skipped():
    found, skipped = tools_in_source(SOURCE, "tools/demo.py")
    by_name = {t.name: t for t in found}
    assert set(by_name) == {"alpha", "beta", "gamma", "named_tool"}
    assert by_name["alpha"].params[0].name == "x" and by_name["alpha"].params[0].required
    assert by_name["alpha"].params_line() == "x (integer, required)"
    assert by_name["beta"].site.via_name == "SHARED"
    assert by_name["named_tool"].description == "Named tool."
    assert [(s.name, "runtime" in s.reason) for s in skipped] == [("delta", True)]


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "demo.py").write_text(SOURCE)
    (tmp_path / "tools" / "broken.py").write_text("def (:\n")
    return tmp_path


def test_extract_filters_and_reports_missing(repo):
    tools, skipped = extract_tools(repo, ["alpha", "nope"])
    assert [t.name for t in tools] == ["alpha"]
    assert ("nope", "not found") in [(s.name, s.reason) for s in skipped]
    _, all_skipped = extract_tools(repo)
    assert any("could not parse" in s.reason for s in all_skipped)


def test_rewrite_changes_only_descriptions_and_verifies(repo):
    tools, _ = extract_tools(repo)
    files = rewrite_descriptions(repo, tools, {"alpha": "Alpha does a, better.", "named_tool": "Renamed text."})
    new = files["tools/demo.py"]
    found, _ = tools_in_source(new, "tools/demo.py")
    by_name = {t.name: t.description for t in found}
    assert by_name["alpha"] == "Alpha does a, better."
    assert by_name["named_tool"] == "Renamed text."
    assert by_name["beta"] == by_name["gamma"] == "Shared description used twice."
    assert (repo / "tools" / "demo.py").read_text() == SOURCE  # nothing written
    patch = unified_patch(repo, files)
    assert patch.startswith("--- a/tools/demo.py") and "+++ b/tools/demo.py" in patch


def test_shared_constant_must_get_one_text(repo):
    tools, _ = extract_tools(repo)
    with pytest.raises(WriteBackError, match="shares its description constant"):
        rewrite_descriptions(repo, tools, {"beta": "One.", "gamma": "Two."})
    files = rewrite_descriptions(repo, tools, {"beta": "Same.", "gamma": "Same."})
    assert 'SHARED = "Same."' in files["tools/demo.py"]


def test_unchanged_texts_write_nothing(repo):
    tools, _ = extract_tools(repo)
    assert rewrite_descriptions(repo, tools, {t.name: t.description for t in tools}) == {}


def test_json_catalog_cannot_be_written_back(tmp_path):
    path = tmp_path / "tools.json"
    path.write_text(json.dumps([
        {"type": "function", "function": {"name": "a", "description": "A.",
                                          "parameters": {"properties": {"p": {"type": "string"}},
                                                         "required": ["p"]}}},
        {"name": "b", "description": "B."},
    ]))
    tools = load_tools_json(path)
    assert [t.name for t in tools] == ["a", "b"] and tools[0].params_line() == "p (string, required)"
    with pytest.raises(WriteBackError):
        rewrite_descriptions(tmp_path, tools, {"a": "Changed."})
