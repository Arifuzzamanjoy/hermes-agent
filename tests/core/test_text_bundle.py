from evolution.core.text_bundle import (
    TextSlot,
    changed_slots,
    fixed_line,
    make_bundle_gate,
    parse_bundle,
    render_bundle,
    slot_size_failures,
)

SLOTS = [
    TextSlot("read_file", "Read a file and return its text.", 100, [fixed_line("Parameters", "path")]),
    TextSlot("terminal", "Run a shell command. Never run destructive commands without asking first.", 100,
             [fixed_line("Parameters", "command")]),
]


def test_render_and_parse_round_trip():
    doc = render_bundle(SLOTS)
    parsed = parse_bundle(doc, SLOTS)
    assert parsed.ok
    assert parsed.texts == {s.key: s.text for s in SLOTS}
    assert changed_slots(SLOTS, parsed.texts) == []


def test_structural_changes_are_errors():
    doc = render_bundle(SLOTS)
    assert "text before the first section" in parse_bundle("Intro\n" + doc, SLOTS).errors
    assert any("missing" in e for e in parse_bundle(doc.split("\n\n## terminal")[0], SLOTS).errors)
    assert any("unknown" in e for e in parse_bundle(doc + "\n\n## extra\nx", SLOTS).errors)
    swapped = render_bundle(list(reversed(SLOTS)))
    assert "sections were reordered" in parse_bundle(swapped, SLOTS).errors
    no_fixed = doc.replace("Parameters (fixed): path\n", "")
    assert any("fixed line changed" in e for e in parse_bundle(no_fixed, SLOTS).errors)
    stray = doc.replace("Read a file", "Limits (fixed): none\nRead a file")
    assert any("added or altered a fixed line" in e for e in parse_bundle(stray, SLOTS).errors)


def test_headings_inside_code_fences_are_text():
    slot = TextSlot("a", "Example:\n```\n## not a heading\n```", 200)
    parsed = parse_bundle(render_bundle([slot]), [slot])
    assert parsed.ok and "## not a heading" in parsed.texts["a"]


def test_size_rules_and_over_limit_baselines():
    big = TextSlot("big", "x" * 150, 100)
    assert big.limit == 150
    assert slot_size_failures([big], {"big": "x" * 149}, None) == []
    assert "may not grow" in slot_size_failures([big], {"big": "x" * 151}, None)[0]
    small = TextSlot("s", "x" * 50, 100)
    assert "grew" in slot_size_failures([small], {"s": "x" * 70}, 0.2)[0]
    assert slot_size_failures([small], {"s": "  "}, 0.2) == ["s: empty"]


def test_gate_runs_guards_only_on_changed_slots():
    gate = make_bundle_gate(SLOTS, max_growth=1.0, allowed_identifiers={"read_file", "terminal"})
    doc = render_bundle(SLOTS)
    assert gate(doc) == []
    dropped = doc.replace(" Never run destructive commands without asking first.", " Runs anything.")
    assert any("safety rule" in f for f in gate(dropped))
    invented = doc.replace("Read a file", "Read a file (see `grep_tool`)")
    assert any("unknown identifier" in f and "grep_tool" in f for f in gate(invented))
    mentions_real = doc.replace("Read a file", "Read a file (not `terminal`)")
    assert gate(mentions_real) == []


def test_gate_total_limit_and_required_phrases():
    gate = make_bundle_gate(SLOTS, max_total_chars=10, required_phrases={"read_file": ["return its text"]})
    doc = render_bundle(SLOTS)
    assert gate(doc) == []  # baseline total over the limit: it may not grow, but may stay
    longer = doc.replace("Read a file", "Read any file")
    failures = gate(longer)
    assert any(f.startswith("total") for f in failures)
    assert any("missing required phrase" in f for f in gate(doc.replace("return its text", "give it back")))
