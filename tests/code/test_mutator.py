import pytest

from evolution.code.mutator import EditError, Failure, LLMMutator, apply_edits, build_prompt, parse_edits

SRC = "def f(x):\n    return x + 1\n\n\ndef g(x):\n    return x + 1\n"

REPLY = """SUMMARY: make f double
<<<<<<< SEARCH
def f(x):
    return x + 1
=======
def f(x):
    return x * 2
>>>>>>> REPLACE
"""


def test_parse_and_apply():
    edits = parse_edits(REPLY)
    assert edits == [("def f(x):\n    return x + 1\n", "def f(x):\n    return x * 2\n")]
    assert apply_edits(SRC, edits).startswith("def f(x):\n    return x * 2\n")


def test_ambiguous_missing_and_empty_edits_fail():
    with pytest.raises(EditError, match="2 places"):
        apply_edits(SRC, [("    return x + 1\n", "    return x\n")])
    with pytest.raises(EditError, match="0 places"):
        apply_edits(SRC, [("nope\n", "x\n")])
    with pytest.raises(EditError):
        apply_edits(SRC, [])


def test_blank_lines_at_the_edges_of_a_block_are_tolerated():
    # A model quoting "return x + 1" plus a trailing blank line that is not in the file.
    src = "def f(x):\n    y = x\n    return x + 1\n"
    out = apply_edits(src, [("    y = x\n\n", "    y = x * 2\n\n")])
    assert out == "def f(x):\n    y = x * 2\n    return x + 1\n"
    with pytest.raises(EditError, match="places"):  # trimming never makes an ambiguous edit apply
        apply_edits(SRC, [("    return x + 1\n\n\n\n", "    return x\n")])


def test_prompt_carries_failures_and_notes():
    prompt = build_prompt("tools/x.py", SRC, [Failure("t::a", "objective", "assert 2 == 3")], ["tried y -> worse"])
    assert "tools/x.py" in prompt and "assert 2 == 3" in prompt and "tried y -> worse" in prompt


class FakeClient:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, prompt, system_prompt=None, max_tokens=None):
        return self.reply


def test_mutator_returns_a_child_or_the_edit_error():
    [ok] = LLMMutator(FakeClient(REPLY), "x.py")(SRC, [], [])
    assert ok.source and ok.summary == "make f double"
    [bad] = LLMMutator(FakeClient("SUMMARY: nothing"), "x.py")(SRC, [], [])
    assert bad.source is None and "no SEARCH/REPLACE" in bad.error
