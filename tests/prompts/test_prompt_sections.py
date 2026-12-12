import ast

import pytest

from evolution.prompts.prompt_sections import (
    WriteBackError,
    extract_sections,
    pinned_phrases,
    rewrite_sections,
    sections_in_source,
)

MODULE = '''"""Prompt pieces."""
import os

# The agent's identity. Keep the product name.
DEFAULT_AGENT_IDENTITY = (
    "You are Hermes Agent, an assistant built by Nous Research. "
    "You help with code, research and everyday tasks, and you say when you are unsure."
)

TASK_COMPLETION_GUIDANCE = """When you finish a task, say what you did and what is left.
Never claim a test passed unless you ran it."""

SHORT = "too short to matter"

PLATFORM_HINTS = {
    "cli": "You are running in a terminal. Use plain text, short lines, and no markdown tables at all please.",
    "api_server": "You are serving an API client. Reply with the content only, without greetings or sign-offs.",
}

MEMORY_GUIDANCE = "Remember: " + os.environ.get("HOME", "")

def build():
    return DEFAULT_AGENT_IDENTITY + TASK_COMPLETION_GUIDANCE
'''

TEST_FILE = '''from agent.prompt_builder import TASK_COMPLETION_GUIDANCE

def test_mentions_tests():
    assert "Never claim a test passed" in TASK_COMPLETION_GUIDANCE
    assert "unrelated literal value here" != ""
'''


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "prompt_builder.py").write_text(MODULE)
    (tmp_path / "tests" / "agent").mkdir(parents=True)
    (tmp_path / "tests" / "agent" / "test_prompt_builder.py").write_text(TEST_FILE)
    return tmp_path


def test_finds_literal_sections_and_skips_runtime_ones():
    found, skipped = sections_in_source(MODULE, "agent/prompt_builder.py")
    keys = [s.key for s in found]
    assert keys == ["DEFAULT_AGENT_IDENTITY", "TASK_COMPLETION_GUIDANCE", "PLATFORM_HINTS[cli]",
                    "PLATFORM_HINTS[api_server]"]
    assert "SHORT" not in keys
    assert any(s.key == "MEMORY_GUIDANCE" for s in skipped)


def test_extract_reports_unknown_names(repo):
    found, missing = extract_sections(repo, ["TASK_COMPLETION_GUIDANCE", "NOPE"])
    assert [s.key for s in found] == ["TASK_COMPLETION_GUIDANCE"]
    assert [s.key for s in missing] == ["NOPE"]


def test_rewrite_changes_only_the_chosen_strings(repo):
    sections, _ = extract_sections(repo)
    new = {
        "TASK_COMPLETION_GUIDANCE": "When you finish, say what you did, what is left, and how you checked it.\n"
                                    "Never claim a test passed unless you ran it.",
        "PLATFORM_HINTS[cli]": "You are in a terminal: plain text, short lines, no markdown tables.",
    }
    files = rewrite_sections(repo, sections, new)
    source = files["agent/prompt_builder.py"]
    assert "# The agent's identity. Keep the product name." in source
    tree = ast.parse(source)
    env = {}
    exec(compile(tree, "prompt_builder.py", "exec"), env)
    assert env["TASK_COMPLETION_GUIDANCE"] == new["TASK_COMPLETION_GUIDANCE"]
    assert env["PLATFORM_HINTS"]["cli"] == new["PLATFORM_HINTS[cli]"]
    assert env["PLATFORM_HINTS"]["api_server"].startswith("You are serving an API client")
    assert env["DEFAULT_AGENT_IDENTITY"].startswith("You are Hermes Agent")
    # the checkout itself is untouched until the caller writes it
    assert (repo / "agent" / "prompt_builder.py").read_text() == MODULE


def test_rewrite_refuses_a_stale_checkout(repo):
    sections, _ = extract_sections(repo, ["TASK_COMPLETION_GUIDANCE"])
    (repo / "agent" / "prompt_builder.py").write_text(MODULE.replace("say what you did", "report"))
    with pytest.raises(WriteBackError):
        rewrite_sections(repo, sections, {"TASK_COMPLETION_GUIDANCE": "Something new and different."})


def test_pins_come_from_the_targets_tests_and_product_names(repo):
    sections, _ = extract_sections(repo)
    pins = pinned_phrases(repo, sections)
    assert pins["TASK_COMPLETION_GUIDANCE"] == ["Never claim a test passed"]
    assert pins["DEFAULT_AGENT_IDENTITY"] == ["Hermes Agent", "Nous Research"]
    assert "PLATFORM_HINTS[cli]" not in pins
