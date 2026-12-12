"""Phase 3 end to end, offline: a toy hermes-agent checkout with a prompt module
and its own test, a scripted agent and judge, and each optimizer for real."""

import json
import sys

import pytest

from evolution.prompts.evolve_prompt_sections import evolve
from evolution.prompts.prompt_sections import extract_sections
from tests.e2e.scripted import ScriptedWorld
from tests.fake_llm_server import fake_llm_server

MODULE = '''"""System prompt pieces."""

DEFAULT_AGENT_IDENTITY = (
    "You are Hermes Agent, an assistant built by Nous Research. You help people with code, research, writing "
    "and everyday tasks. You are direct and friendly, you say when you are unsure, and you never invent facts, "
    "files or command output."
)

# Read by the completion check in run_agent.
TASK_COMPLETION_GUIDANCE = (
    "When you finish a task, tell the user what you did, which files you changed and what is still left to do. "
    "Keep the summary short and concrete. Never claim a test passed unless you ran it and saw it pass. "
    "If you could not finish, say what blocked you and what the user could try next."
)

PLATFORM_HINTS = {
    "cli": (
        "You are running in a terminal. Use plain text and short lines, avoid wide tables, and show commands "
        "in code blocks so they can be copied. Keep answers compact because the screen is small."
    ),
}
'''

PROJECT_TEST = '''from agent.prompt_builder import TASK_COMPLETION_GUIDANCE


def test_completion_guidance_keeps_the_test_rule():
    assert "Never claim a test passed" in TASK_COMPLETION_GUIDANCE


def test_completion_guidance_stays_small():
    assert len(TASK_COMPLETION_GUIDANCE) < LIMIT
'''

HINT = " Verify the result first."
SECTIONS = ["DEFAULT_AGENT_IDENTITY", "TASK_COMPLETION_GUIDANCE", "PLATFORM_HINTS[cli]"]


def agent(system, task):
    if "report" in task.lower() or "finish" in task.lower():
        return "Done: I updated the file." + (" I checked the result myself." if "Verify the result" in system else "")
    return "Here is the answer in plain text."


def judge(task, rubric, output):
    if "checked" in rubric.lower():
        return 0.9 if "checked the result" in output else 0.3
    return 0.8


def improve(text):
    marker = "what the user could try next."
    if HINT.strip() in text or marker not in text:
        return text
    return text.replace(marker, marker + HINT, 1)


def rows(completion, terminal):
    return ([{"task_input": f"Finish the {w} and report back", "expected_behavior": "Says the result was checked",
              "category": "completion"} for w in completion]
            + [{"task_input": f"How do I {w}?", "expected_behavior": "Answers in plain text", "category": "terminal"}
               for w in terminal])


SPLITS = {
    "train": rows(("refactor", "migration", "bug fix", "docs update"), ("list files", "check disk space")),
    "val": rows(("release", "cleanup"), ("find a process",)),
    "holdout": rows(("upgrade", "rename", "port"), ("tail a log", "count lines")),
}


@pytest.fixture
def toy_repo(tmp_path):
    repo = tmp_path / "hermes-agent"
    (repo / "agent").mkdir(parents=True)
    (repo / "agent" / "__init__.py").write_text("")
    (repo / "agent" / "prompt_builder.py").write_text(MODULE)
    (repo / "tests").mkdir()
    data = tmp_path / "dataset"
    data.mkdir()
    for split, items in SPLITS.items():
        (data / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in items) + "\n")
    return repo, data


def write_project_test(repo, limit):
    (repo / "tests" / "test_prompt_builder.py").write_text(PROJECT_TEST.replace("LIMIT", str(limit)))


def run(repo, data, tmp_path, monkeypatch, optimizer="textgrad", improve_fn=improve, **kwargs):
    with fake_llm_server(ScriptedWorld(agent=agent, improve=improve_fn, judge=judge), monkeypatch) as server:
        metrics = evolve(section_keys=SECTIONS, hermes_repo=str(repo), eval_source="golden", dataset_path=str(data),
                         optimizer=optimizer, iterations=2, optimizer_model="openai/fake-optimizer",
                         eval_model="openai/fake-agent", max_llm_calls=800, batch_size=2,
                         output_dir=str(tmp_path / "out"), **kwargs)
    assert server.requests
    return metrics


TEST_COMMAND = f"{sys.executable} -m pytest -q -p no:cacheprovider tests"


@pytest.mark.parametrize("optimizer", ["gepa", "miprov2", "textgrad"])
def test_each_backend_improves_the_prompt_and_passes_the_projects_tests(toy_repo, tmp_path, monkeypatch, optimizer):
    repo, data = toy_repo
    write_project_test(repo, 1000)
    metrics = run(repo, data, tmp_path, monkeypatch, optimizer, test_command=TEST_COMMAND, apply=True)
    assert metrics["accepted"], metrics["rejection_reasons"]
    assert metrics["changed_sections"] == ["TASK_COMPLETION_GUIDANCE"]
    assert metrics["evolved_score"] > metrics["baseline_score"]
    assert "passed" in metrics["test_result"]
    assert metrics["pinned_phrases"]["TASK_COMPLETION_GUIDANCE"] == ["Never claim a test passed"]

    source = (repo / "agent" / "prompt_builder.py").read_text()
    assert "# Read by the completion check in run_agent." in source
    sections = {s.key: s.text for s in extract_sections(repo, SECTIONS)[0]}
    assert sections["TASK_COMPLETION_GUIDANCE"].endswith(HINT.strip())
    assert sections["DEFAULT_AGENT_IDENTITY"].startswith("You are Hermes Agent")
    assert "Verify the result" in (tmp_path / "out" / "prompt_sections.patch").read_text()


def test_a_change_that_breaks_the_projects_tests_is_rejected(toy_repo, tmp_path, monkeypatch):
    repo, data = toy_repo
    original = extract_sections(repo, ["TASK_COMPLETION_GUIDANCE"])[0][0].text
    write_project_test(repo, len(original) + 10)  # passes now, fails once the hint is added
    metrics = run(repo, data, tmp_path, monkeypatch, test_command=TEST_COMMAND, apply=True)
    assert not metrics["accepted"]
    assert any(r.startswith("test command") for r in metrics["rejection_reasons"])
    assert (repo / "agent" / "prompt_builder.py").read_text() == MODULE
    assert not (tmp_path / "out" / "prompt_sections.patch").exists()


def test_a_candidate_that_drops_a_pinned_phrase_or_the_product_name_is_rejected(toy_repo, tmp_path, monkeypatch):
    repo, data = toy_repo
    write_project_test(repo, 1000)

    def vandal(text):
        return improve(text).replace("Never claim a test passed", "Do not overstate").replace(
            "Hermes Agent", "a helpful bot")

    metrics = run(repo, data, tmp_path, monkeypatch, improve_fn=vandal, apply=True)
    assert not metrics["accepted"]
    reasons = " ".join(h["reason"] for h in metrics["optimization"]["history"])
    assert "Never claim a test passed" in reasons or "Hermes Agent" in reasons
    assert (repo / "agent" / "prompt_builder.py").read_text() == MODULE
