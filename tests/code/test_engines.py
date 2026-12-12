import pytest

from evolution.code.engines import BuiltinEngine, CodeProblem, DarwinianEngine, EngineUnavailable, darwinian_available
from evolution.code.evaluate import CodeEvaluation
from evolution.code.mutator import Failure, Mutation
from evolution.core.llm import BudgetExhausted

TARGET = "abcd"


def evaluate(source):
    """Score = letters in place; a candidate with 'X' breaks the guard tests."""
    if "X" in source:
        return CodeEvaluation(0.0, False, [Failure("guard", "regression", "broke")])
    hits = sum(a == b for a, b in zip(source, TARGET))
    fails = [Failure(f"pos{i}", "objective", f"want {TARGET[i]}") for i in range(4)
             if i >= len(source) or source[i] != TARGET[i]]
    return CodeEvaluation(hits / 4, True, fails)


def make_mutate(calls, limit=None, break_first=False):
    def mutate(source, failures, notes):
        calls.append(notes)
        if limit is not None and len(calls) > limit:
            raise BudgetExhausted("spent")
        if break_first and len(calls) == 1:
            return [Mutation(source[:-1] + "X", "break it")]
        i = int(failures[0].id[3:])
        return [Mutation(source[:i] + TARGET[i] + source[i + 1:], f"fix {i}")]
    return mutate


def test_builtin_engine_climbs_and_keeps_a_lineage():
    calls = []
    problem = CodeProblem("zzzz", evaluate, make_mutate(calls, break_first=True), failures_per_mutation=1)
    result = BuiltinEngine().run(problem, iterations=10, parents_per_iteration=1, seed=1)
    best = result.best()
    assert best.source == TARGET and best.score == 1.0
    assert result.stop_reason == "nothing left to fix"
    assert not result.candidates[1].viable  # the broken child stays in the lineage, never becomes a parent
    assert all(c.parent_id != "c1" for c in result.candidates)
    ids = {c.id: c for c in result.candidates}
    depth, node = 0, best
    while node.parent_id:
        depth += 1
        node = ids[node.parent_id]
    assert node.id == "c0" and depth == 4
    assert any("fix" in n for notes in calls for n in notes)  # later calls see what the lineage tried


def test_builtin_engine_stops_at_the_budget():
    calls = []
    problem = CodeProblem("zzzz", evaluate, make_mutate(calls, limit=2), failures_per_mutation=1)
    result = BuiltinEngine().run(problem, iterations=10, parents_per_iteration=1)
    assert "budget" in result.stop_reason
    assert len(result.candidates) == 3  # baseline + 2 children


def test_failed_edits_are_recorded_without_evaluation():
    problem = CodeProblem("zzzz", evaluate, lambda s, f, n: [Mutation(None, "bad", "edit 1 matches 0 places")])
    result = BuiltinEngine().run(problem, iterations=1, parents_per_iteration=1)
    assert result.candidates[1].error and result.candidates[1].evaluation is None
    assert result.best().id == "c0"


@pytest.mark.skipif(darwinian_available(), reason="darwinian_evolver is installed")
def test_darwinian_engine_explains_how_to_install():
    problem = CodeProblem("zzzz", evaluate, make_mutate([]))
    with pytest.raises(EngineUnavailable, match="imbue-ai/darwinian_evolver"):
        DarwinianEngine().run(problem, iterations=1, parents_per_iteration=1, seed=0)


@pytest.mark.skipif(not darwinian_available(), reason="darwinian_evolver is not installed")
def test_darwinian_engine_runs_the_same_problem():
    problem = CodeProblem("zzzz", evaluate, make_mutate([]), failures_per_mutation=1)
    result = DarwinianEngine().run(problem, iterations=12, parents_per_iteration=1, seed=0)
    assert result.root.id == "c0" and result.root.parent_id is None
    assert result.best().score > result.root.score
    assert all(c.parent_id in {x.id for x in result.candidates} for c in result.candidates[1:])
