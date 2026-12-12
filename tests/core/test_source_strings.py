import ast

import pytest

from evolution.core.source_strings import (
    comments_in_span,
    literal_value,
    module_string_constants,
    quote,
    replace_site,
    resolve_site,
    verify_rewrite,
)

SOURCE = '''X = 1
GUIDE = (
    "First part. "  # why this part exists
    # another note
    "Second part."
)
SCHEMA = {"name": "demo", "description": "Short one.", "items": [GUIDE]}
JOINED = "a" + "b"
CALL = dict(text="Inside a call.")
'''


def _site(source, name):
    tree = ast.parse(source)
    consts = module_string_constants(tree)
    return resolve_site(consts[name], consts)


def _value_of(source, name):
    tree = ast.parse(source)
    consts = module_string_constants(tree)
    return literal_value(consts[name])


@pytest.mark.parametrize("text", ["plain", "it's", 'say "hi"', "both ' and \"", "tab\tnewline\n", "ünïcödé ✓"])
def test_quote_round_trips(text):
    assert eval(quote(text)) == text


def test_constants_and_concatenations_are_found():
    tree = ast.parse(SOURCE)
    consts = module_string_constants(tree)
    assert set(consts) == {"GUIDE", "JOINED"}
    assert literal_value(consts["GUIDE"]) == "First part. Second part."
    assert literal_value(consts["JOINED"]) == "ab"


def test_comments_inside_the_expression_are_listed():
    assert comments_in_span(SOURCE, _site(SOURCE, "GUIDE")) == ["# why this part exists", "# another note"]


def test_rewrite_keeps_parentheses_comments_and_other_code():
    new = replace_site(SOURCE, _site(SOURCE, "GUIDE"), "Brand new guidance, with 'quotes'.")
    assert _value_of(new, "GUIDE") == "Brand new guidance, with 'quotes'."
    assert "# why this part exists" in new and "# another note" in new
    assert new.startswith("X = 1\nGUIDE = (\n")
    assert new.endswith(SOURCE[SOURCE.index("SCHEMA"):])
    compile(new, "x.py", "exec")


def test_rewrite_of_an_inline_literal_in_a_dict():
    tree = ast.parse(SOURCE)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "Short one.")
    site = resolve_site(node, {})
    new = replace_site(SOURCE, site, "A longer description. " * 8)
    tree2 = ast.parse(new)
    schema = next(n for n in ast.walk(tree2) if isinstance(n, ast.Dict) and len(n.keys) == 3)
    assert literal_value(schema.values[1]) == "A longer description. " * 8
    assert all(len(line) <= 100 for line in new.splitlines())


def test_rewrite_of_a_plus_expression_wraps_in_parentheses_only_when_needed():
    site = _site(SOURCE, "JOINED")
    short = replace_site(SOURCE, site, "cd")
    assert 'JOINED = "cd"' in short
    long_text = "word " * 60
    wrapped = replace_site(SOURCE, site, long_text)
    assert "JOINED = (\n" in wrapped and _value_of(wrapped, "JOINED") == long_text


def test_verify_rewrite_reports_parse_errors_and_mismatches():
    def lookup(tree):
        return _site(ast.unparse(tree), "GUIDE")

    good = replace_site(SOURCE, _site(SOURCE, "GUIDE"), "ok")
    assert verify_rewrite(good, lookup, "ok") is None
    assert "different text" in verify_rewrite(good, lookup, "other")
    assert "does not parse" in verify_rewrite("GUIDE = (", lookup, "ok")


def test_multibyte_text_before_the_site_does_not_shift_the_span():
    source = 'NOTE = "héllo ✓"\nGUIDE = "old"\n'
    new = replace_site(source, _site(source, "GUIDE"), "new")
    assert new == 'NOTE = "héllo ✓"\nGUIDE = "new"\n'
