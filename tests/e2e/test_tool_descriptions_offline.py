"""Phase 2 end to end, offline: a toy hermes-agent checkout, a scripted agent
that picks tools by word overlap, and each optimizer backend for real."""

import json
import re
import subprocess

import pytest

from evolution.tools import selection
from evolution.tools.evolve_tool_descriptions import evolve
from evolution.tools.tool_catalog import extract_tools
from tests.e2e.scripted import ScriptedWorld
from tests.fake_llm_server import fake_llm_server

FILES_TOOL = '''"""File tools."""
from tools.registry import registry

READ_SCHEMA = {
    "name": "read_file",
    "description": "Read the contents of a file from disk and return its text.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
}

SEARCH_SCHEMA = {
    "name": "search_files",
    # maintainers: keep this short
    "description": (
        "List files whose names match a glob pattern, optionally under a given directory path. "
        "Results are sorted by modification time; hidden files are skipped."
    ),
    "parameters": {
        "type": "object",
        "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
        "required": ["pattern"],
    },
}

registry.register(name="read_file", schema=READ_SCHEMA, handler=None)
registry.register(name="search_files", schema=SEARCH_SCHEMA, handler=None)
'''

TERMINAL_TOOL = '''"""Shell tool."""
from tools.registry import registry

TERMINAL_DESCRIPTION = "Run a shell command such as a build or a test runner and return its output."

registry.register(name="terminal", schema={
    "name": "terminal",
    "description": TERMINAL_DESCRIPTION,
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
}, handler=None)
'''

HINT = " Also finds matching text."

STOP = {"the", "and", "for", "with", "from", "that", "this", "into", "every", "inside", "file"}


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in STOP}


def sections(text):
    """(name, description) per '## ' section, fixed lines left out."""
    out = []
    for chunk in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        name, _, rest = chunk.partition("\n")
        desc = "\n".join(ln for ln in rest.splitlines() if "(fixed):" not in ln).strip()
        out.append((name.strip(), desc))
    return out


def agent(instructions, task):
    """Pick the tool whose description shares the most words with the request."""
    request = selection.unframe(task)
    best, best_hits = "none", 0
    for name, desc in sections(instructions):
        hits = len(words(request) & words(desc))
        if hits > best_hits:
            best, best_hits = name, hits
    args = {"read_file": {"path": "x"}, "search_files": {"pattern": "x"}, "terminal": {"command": "x"}}
    return json.dumps({"tool": best, "arguments": args.get(best, {})})


def improve(text):
    """Every optimizer makes the same fix: say that search_files also searches contents."""
    if HINT.strip() in text or "## search_files" not in text:
        return text
    head, _, tail = text.partition("## search_files\n")
    section, sep, rest = tail.partition("\n\n## ")
    return head + "## search_files\n" + section.rstrip() + HINT + sep + rest


ROWS = (
    [{"request": f"Read the contents of {f} and show me", "tool": "read_file", "arguments": ["path"]}
     for f in ("notes.txt", "setup.cfg", "main.py", "README", "todo.md", "env.example")]
    + [{"request": f"Find matching text {w} in the source", "tool": "search_files", "arguments": ["pattern"]}
       for w in ("TODO", "FIXME", "deprecated", "password", "api_key", "XXX")]
    + [{"request": f"Run the {w} command and show its output", "tool": "terminal", "arguments": ["command"]}
       for w in ("build", "test runner", "linter", "make", "shell", "deploy")]
)


@pytest.fixture
def toy_repo(tmp_path):
    repo = tmp_path / "hermes-agent"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "file_tools.py").write_text(FILES_TOOL)
    (repo / "tools" / "terminal_tool.py").write_text(TERMINAL_TOOL)
    data = tmp_path / "selection.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return repo, data


@pytest.mark.parametrize("optimizer", ["gepa", "miprov2", "textgrad"])
def test_each_backend_improves_tool_selection_and_writes_a_valid_patch(toy_repo, tmp_path, monkeypatch, optimizer):
    repo, data = toy_repo
    world = ScriptedWorld(agent=agent, improve=improve)
    with fake_llm_server(world, monkeypatch) as server:
        metrics = evolve(hermes_repo=str(repo), eval_source="golden", dataset_path=str(data),
                         optimizer=optimizer, iterations=2, optimizer_model="openai/fake-optimizer",
                         eval_model="openai/fake-agent", max_llm_calls=800, batch_size=2,
                         output_dir=str(tmp_path / "out"), apply=True)
    assert server.requests, "nothing reached the fake server"
    assert metrics["accepted"], metrics["rejection_reasons"]
    assert metrics["changed_tools"] == ["search_files"]
    assert metrics["holdout_evolved"]["accuracy"] > metrics["holdout_baseline"]["accuracy"]

    patch = (tmp_path / "out" / "tool_descriptions.patch").read_text()
    assert "Also finds matching" in patch and "tools/file_tools.py" in patch
    # --apply wrote the working tree: the edit reads back, the comment and the schema survive
    source = (repo / "tools" / "file_tools.py").read_text()
    assert "# maintainers: keep this short" in source
    compile(source, "file_tools.py", "exec")
    tools, _ = extract_tools(repo)
    by_name = {t.name: t for t in tools}
    assert by_name["search_files"].description.endswith(HINT.strip())
    assert by_name["read_file"].description == "Read the contents of a file from disk and return its text."
    assert [p.name for p in by_name["search_files"].params] == ["pattern", "path"]


def test_a_candidate_that_drops_a_parameter_line_is_rejected(toy_repo, tmp_path, monkeypatch):
    repo, data = toy_repo

    def vandal(text):
        return re.sub(r"Parameters \(fixed\):[^\n]*\n", "", improve(text))

    with fake_llm_server(ScriptedWorld(agent=agent, improve=vandal), monkeypatch):
        metrics = evolve(hermes_repo=str(repo), eval_source="golden", dataset_path=str(data), optimizer="textgrad",
                         iterations=2, optimizer_model="openai/fake-optimizer", eval_model="openai/fake-agent",
                         max_llm_calls=500, batch_size=2, output_dir=str(tmp_path / "out"), apply=True)
    assert not metrics["accepted"]
    assert all("fixed line" in h["reason"] for h in metrics["optimization"]["history"])
    assert HINT.strip() not in (repo / "tools" / "file_tools.py").read_text()
    assert not (tmp_path / "out" / "tool_descriptions.patch").exists()


def test_nothing_is_committed_in_the_target_checkout(toy_repo, tmp_path, monkeypatch):
    repo, data = toy_repo
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "init"], cwd=repo, check=True)
    with fake_llm_server(ScriptedWorld(agent=agent, improve=improve), monkeypatch):
        evolve(hermes_repo=str(repo), eval_source="golden", dataset_path=str(data), optimizer="textgrad",
               iterations=1, optimizer_model="openai/fake-optimizer", eval_model="openai/fake-agent",
               max_llm_calls=500, batch_size=2, output_dir=str(tmp_path / "out"), apply=True)
    log = subprocess.run(["git", "log", "--oneline"], cwd=repo, capture_output=True, text=True).stdout
    assert len(log.strip().splitlines()) == 1
    status = subprocess.run(["git", "status", "--short"], cwd=repo, capture_output=True, text=True).stdout
    assert "tools/file_tools.py" in status
