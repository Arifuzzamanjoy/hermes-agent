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
