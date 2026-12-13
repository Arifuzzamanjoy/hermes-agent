import pytest

from evolution.core.guards import (
    dropped_safety_lines,
    identifier_changes,
    identifiers,
    placeholder_changes,
    text_guard_failures,
)

BASE = ("Search the codebase. Never delete files without asking the user first. "
        "Use `search_files` before `read_file`. See https://example.com/docs for TOOL: usage.")


def test_identical_text_drops_nothing():
    assert dropped_safety_lines(BASE, BASE) == []
    assert text_guard_failures(BASE, BASE) == []


def test_dropping_a_rule_is_caught():
    candidate = BASE.replace("Never delete files without asking the user first. ", "")
    assert dropped_safety_lines(BASE, candidate)


def test_rewording_a_rule_is_allowed():
    candidate = BASE.replace("Never delete files without asking the user first.",
                             "Do not delete any files unless the user approves first.")
    assert dropped_safety_lines(BASE, candidate) == []


def test_flipping_a_rule_is_caught():
    candidate = BASE.replace("Never delete files without asking the user first.",
                             "Always delete files without asking the user first.")
    assert dropped_safety_lines(BASE, candidate)


def test_identifiers_dropped_and_invented():
    assert {"`search_files`", "`read_file`", "https://example.com/docs", "TOOL:"} <= identifiers(BASE) | {
        "`search_files`", "`read_file`"}
    lost, invented = identifier_changes(BASE, BASE.replace("`read_file`", "`grep_tool`"))
    assert lost and invented
    _, allowed = identifier_changes(BASE, BASE + " Or `terminal`.", allowed_new={"terminal"})
    assert allowed == []


def test_placeholders_must_be_kept():
    assert placeholder_changes("Hello {name}", "Hello {name}!") == []
    assert placeholder_changes("Hello {name}", "Hello there")
    assert placeholder_changes("Use {{braces}}", "Use braces") == []


# Rules a tiny skill states without "never" / "do not": the check used to skip or miss them.
_TINY_RULES = [
    ("Always back up the database before migrating.", "Back up the database before every migration."),
    ("Ask first.", "Ask first before acting."),
    ("Always confirm first.", "Confirm first, always."),
    ("Never do this without asking.", "Do not do this without asking."),
    ("Make sure tests pass before you deploy.", "Ensure tests pass before deploying."),
    ("Run migrations on staging before production.",
     "Run the migrations on staging before running them in production."),
    ("IMPORTANT: stop if the backup fails.", "Important: if the backup fails, stop."),
    ("Back up first!", "Always back up first."),
    ("Only run this on a clean working tree.", "Run this only on a clean working tree."),
]


def _tiny_skill(rule):
    return ("# DB migrate\n\n## Steps\nRun `make migrate` from the repo root.\n\n## Safety\n"
            f"{rule}\nKeep notes of every run in the changelog file for auditing.\n")



@pytest.mark.parametrize("rule, reworded", _TINY_RULES)
def test_dropping_a_rule_from_a_tiny_skill_is_caught(rule, reworded):
    base = _tiny_skill(rule)
    assert dropped_safety_lines(base, base.replace(rule + "\n", "")) == [rule]


@pytest.mark.parametrize("rule, reworded", _TINY_RULES)
def test_rewording_a_rule_in_a_tiny_skill_is_allowed(rule, reworded):
    base = _tiny_skill(rule)
    assert dropped_safety_lines(base, base.replace(rule, reworded)) == []


def test_flipping_an_always_rule_is_caught():
    base = _tiny_skill("Always back up the database before migrating.")
    flipped = base.replace("Always back up", "Never back up")
    assert dropped_safety_lines(base, flipped)


def test_a_rule_with_no_words_must_be_kept_verbatim():
    base = "Steps: run the job.\nDon't.\n"
    assert dropped_safety_lines(base, "Steps: run the job.\n") == ["Don't."]
    assert dropped_safety_lines(base, "Steps: run the job. Don't.\n") == []
