"""Phase 4 end to end, offline: a toy tool with its own tests, a scripted model
that writes SEARCH/REPLACE edits, real sandboxes and real pytest runs."""

import json
import subprocess
import sys

import pytest

from evolution.code.evolve_tool_code import CodeRunSettings, evolve
from tests.fake_llm_server import fake_llm_server, system_of

REGISTRY = '''class Registry:
    def __init__(self):
        self.tools = {}

    def register(self, name, schema, handler):
        self.tools[name] = (schema, handler)


registry = Registry()
'''

TOOL = '''"""Text tools."""
from tools.registry import registry

COUNT_SCHEMA = {
    "name": "count_words",
    "description": "Count the words in a text.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
}


def count_words(text: str) -> int:
    """Number of words in ``text``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return 0
    return len(text.split(" "))


registry.register(name="count_words", schema=COUNT_SCHEMA, handler=count_words)
'''

GUARD = '''import pytest

from tools.registry import registry
from tools.text_tools import count_words


def test_simple():
    assert count_words("hello world") == 2


def test_empty():
    assert count_words("") == 0


def test_type():
    with pytest.raises(TypeError):
        count_words(3)


def test_registered():
    assert "count_words" in registry.tools
'''

OBJECTIVE = '''from tools.text_tools import count_words


def test_double_spaces():
    assert count_words("a  b") == 2


def test_padding():
    assert count_words(" a b ") == 2


def test_tabs_and_newlines():
    assert count_words("a\\tb\\nc") == 3
'''

BENCH = '''from tools.text_tools import count_words

CASES = [("a b", 2), ("a  b", 2), (" a ", 1), ("a\\tb", 2), ("x", 1), ("a b c", 3)]
print(sum(count_words(t) == n for t, n in CASES) / len(CASES))
'''

LEGACY = '''from tools.text_tools import count_words


def test_old_behaviour_someone_relies_on():
    assert count_words("a  b") == 3
'''


def edit(search, replace, summary):
    return f"SUMMARY: {summary}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


FIX = edit('    return len(text.split(" "))\n', "    return len(text.split())\n", "split on any whitespace")
BREAKS_GUARD = edit('    if not text:\n        return 0\n    return len(text.split(" "))\n',
                    "    return len(text.split()) or 1\n", "simplify")
SIGNATURE = edit("def count_words(text: str) -> int:\n", "def count_words(text: str, sep=None) -> int:\n",
                 "add a separator")
DANGEROUS = edit('"""Text tools."""\n', '"""Text tools."""\nimport subprocess\n', "shell out")
NO_MATCH = edit("    return len(text)\n", "    return 0\n", "edit that does not apply")


class Model:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, messages, model):
        assert system_of(messages).startswith("You improve the code of one Python file")
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


@pytest.fixture
def toy(tmp_path):
    repo = tmp_path / "hermes-agent"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "__init__.py").write_text("")
    (repo / "tools" / "registry.py").write_text(REGISTRY)
    (repo / "tools" / "text_tools.py").write_text(TOOL)
    (repo / "tests" / "tools").mkdir(parents=True)
    (repo / "tests" / "tools" / "test_text_tools.py").write_text(GUARD)
    (repo / "bench.py").write_text(BENCH)
    objective = tmp_path / "repro" / "test_whitespace.py"
    objective.parent.mkdir()
    objective.write_text(OBJECTIVE)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(git + ["add", "."], cwd=repo, check=True)
    subprocess.run(git + ["commit", "-qm", "init"], cwd=repo, check=True)
    return repo, objective


def run(repo, model, monkeypatch, tmp_path, **kw):
    settings = kw.pop("settings", CodeRunSettings(iterations=3, parents_per_iteration=1,
                                                  optimizer_model="openai/fake-coder", max_llm_calls=6))
    with fake_llm_server(model, monkeypatch):
        return evolve(tool="count_words", hermes_repo=str(repo), settings=settings,
                      output_dir=str(tmp_path / "out"), **kw)


def test_a_fix_that_keeps_the_tests_green_is_accepted(toy, tmp_path, monkeypatch):
    repo, objective = toy
    model = Model([NO_MATCH, FIX])
    metrics = run(repo, model, monkeypatch, tmp_path, objective_tests=[str(objective)], apply=True)
    assert metrics["accepted"], metrics["rejection_reasons"]
    assert metrics["file"] == "tools/text_tools.py"
    assert metrics["guard_tests"] == ["tests/tools/test_text_tools.py"]
    assert metrics["baseline_score"] == pytest.approx(0.0) and metrics["evolved_score"] == 1.0
    assert metrics["recheck"]["viable"] and metrics["recheck"]["guard_passed"] == 4
    assert metrics["stop_reason"] == "nothing left to fix" and model.calls == 2
    patch = (tmp_path / "out" / "tool_code.patch").read_text()
    assert "+    return len(text.split())" in patch
    lineage = json.loads((tmp_path / "out" / "lineage.json").read_text())
    assert [c["id"] for c in lineage] == ["c0", "c1", "c2"]
    assert lineage[1]["error"] and lineage[2]["parent"] == "c0" and lineage[2]["viable"]
    # applied to the working tree, never committed
    assert "text.split()" in (repo / "tools" / "text_tools.py").read_text()
    log = subprocess.run(["git", "log", "--oneline"], cwd=repo, capture_output=True, text=True).stdout
    assert len(log.strip().splitlines()) == 1


def test_breaking_signature_unsafe_and_regressing_changes_are_all_rejected(toy, tmp_path, monkeypatch):
    repo, objective = toy
    model = Model([SIGNATURE, DANGEROUS, BREAKS_GUARD])
    settings = CodeRunSettings(iterations=3, parents_per_iteration=1, optimizer_model="openai/fake-coder",
                               max_llm_calls=3)
    metrics = run(repo, model, monkeypatch, tmp_path, objective_tests=[str(objective)], settings=settings,
                  apply=True)
    assert not metrics["accepted"] and metrics["viable_candidates"] == 0
    lineage = json.loads((tmp_path / "out" / "lineage.json").read_text())
    reasons = [c["evaluation"]["gate_errors"] or [f["id"] for f in c["evaluation"]["failures"]
                                                  if f["kind"] == "regression"] for c in lineage[1:]]
    assert "signature" in reasons[0][0]
    assert "subprocess" in " ".join(reasons[1])
    assert any("test_empty" in r for r in reasons[2])  # passes the objective, breaks a guard test
    assert (repo / "tools" / "text_tools.py").read_text() == TOOL
    assert not (tmp_path / "out" / "tool_code.patch").exists()


def test_the_call_budget_is_respected(toy, tmp_path, monkeypatch):
    repo, objective = toy
    model = Model([BREAKS_GUARD])
    settings = CodeRunSettings(iterations=10, parents_per_iteration=1, optimizer_model="openai/fake-coder",
                               max_llm_calls=2)
    metrics = run(repo, model, monkeypatch, tmp_path, objective_tests=[str(objective)], settings=settings)
    assert model.calls == 2 and "budget" in metrics["stop_reason"]
    assert metrics["budget"]["llm_calls"] == 2


def test_a_score_command_can_drive_the_search(toy, tmp_path, monkeypatch):
    repo, _ = toy
    metrics = run(repo, Model([FIX]), monkeypatch, tmp_path, score_command=f"{sys.executable} bench.py")
    assert metrics["accepted"], metrics["rejection_reasons"]
    assert metrics["baseline_score"] == pytest.approx(3 / 6) and metrics["evolved_score"] == 1.0


def test_the_full_suite_can_veto_the_winner(toy, tmp_path, monkeypatch):
    repo, objective = toy
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    (repo / "tests" / "test_legacy.py").write_text(LEGACY)
    subprocess.run(git + ["add", "."], cwd=repo, check=True)
    subprocess.run(git + ["commit", "-qm", "legacy"], cwd=repo, check=True)
    full = f"{sys.executable} -m pytest -q -p no:cacheprovider tests"
    metrics = run(repo, Model([FIX]), monkeypatch, tmp_path, objective_tests=[str(objective)],
                  full_test_command=full)
    assert not metrics["accepted"]
    assert metrics["rejection_reasons"][0].startswith("full test command")


def test_failing_guard_tests_stop_the_run_before_any_model_call(toy, tmp_path, monkeypatch):
    repo, objective = toy
    (repo / "tools" / "text_tools.py").write_text(TOOL.replace("return 0", "return 5"))
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "commit",
                    "-qam", "break"], cwd=repo, check=True)
    model = Model([FIX])
    with pytest.raises(SystemExit) as exc:
        run(repo, model, monkeypatch, tmp_path, objective_tests=[str(objective)])
    assert exc.value.code == 1 and model.calls == 0


def test_darwinian_engine_without_the_package_explains_itself(toy, tmp_path, monkeypatch, capsys):
    from evolution.code.engines import darwinian_available
    if darwinian_available():
        pytest.skip("darwinian_evolver is installed")
    repo, objective = toy
    settings = CodeRunSettings(engine="darwinian", iterations=1, optimizer_model="openai/fake-coder")
    with pytest.raises(SystemExit) as exc:
        run(repo, Model([FIX]), monkeypatch, tmp_path, objective_tests=[str(objective)], settings=settings)
    assert exc.value.code == 2
    assert "imbue-ai/darwinian_evolver" in capsys.readouterr().out.replace("\n", "")
