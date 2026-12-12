import sys

import pytest

from evolution.code.evaluate import CodeEvaluator, find_tests, module_name, parse_junit
from evolution.code.gates import StaticGate

JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">
<testcase classname="tests.tools.test_x" name="test_ok" time="0.1"/>
<testcase classname="tests.tools.test_x" name="test_bad" time="0.1">
<failure message="assert 1 == 2">trace</failure></testcase>
<testcase classname="evolution_objective.test_objective_0_repro" name="test_skip"><skipped/></testcase>
<testcase classname="evolution_objective.test_objective_0_repro" name="test_err"><error message="boom"/></testcase>
</testsuite></testsuites>"""


def test_parse_junit():
    out = parse_junit(JUNIT)
    assert [(o.id, o.passed) for o in out] == [("tests.tools.test_x::test_ok", True),
                                               ("tests.tools.test_x::test_bad", False),
                                               ("evolution_objective.test_objective_0_repro::test_err", False)]
    assert out[1].detail.startswith("assert 1 == 2") and out[2].path.startswith("evolution_objective")


def test_find_tests_prefers_the_modules_own_tests(tmp_path):
    (tmp_path / "tests" / "tools").mkdir(parents=True)
    (tmp_path / "tests" / "tools" / "test_text_tools.py").write_text("from tools.text_tools import count_words\n")
    (tmp_path / "tests" / "test_other.py").write_text("from tools import text_tools\n")
    (tmp_path / "tests" / "test_unrelated.py").write_text("import tools.text_tools_extra\n")
    assert module_name("tools/text_tools.py") == "tools.text_tools"
    assert find_tests(tmp_path, "tools/text_tools.py") == ["tests/tools/test_text_tools.py"]
    assert find_tests(tmp_path, "tools/text_tools.py", every_importer=True) == [
        "tests/test_other.py", "tests/tools/test_text_tools.py"]


def test_evaluator_needs_guard_tests_and_one_objective(tmp_path):
    gate = StaticGate("x = 1\n")
    with pytest.raises(ValueError, match="tests"):
        CodeEvaluator(tmp_path, "m.py", [], gate, score_command="echo 1")
    with pytest.raises(ValueError, match="exactly one"):
        CodeEvaluator(tmp_path, "m.py", ["tests"], gate)
    with pytest.raises(ValueError, match="exactly one"):
        CodeEvaluator(tmp_path, "m.py", ["tests"], gate, objective_tests=[tmp_path / "t.py"], score_command="x")


def test_gate_failures_skip_the_test_run(tmp_path):
    ev = CodeEvaluator(tmp_path, "m.py", ["tests"], StaticGate("def f(x):\n    return x\n"),
                       score_command=f"{sys.executable} -c 'print(1)'")
    result = ev.evaluate("def f(x, y):\n    return x\n")
    assert not result.viable and result.gate_errors and result.note == "rejected before running"
