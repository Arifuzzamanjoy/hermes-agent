"""Evolution engines for tool code: a built-in one and imbue's Darwinian Evolver.

Both search the same problem: an initial source, a way to score a source
(``CodeEvaluator.evaluate``) and a way to mutate one (``LLMMutator``). They
keep an archive of every candidate with its parent, so the run leaves a
lineage, and both stop when the LLM-call budget is spent.

``builtin``: the Darwin Gödel Machine style loop that the Darwinian Evolver
also implements. Each iteration samples parents among viable candidates that
still fail something, weighted by a sigmoid of their score around the 75th
percentile and by a novelty bonus 1 / (1 + children), and asks the mutator
for children that fix a few of the parent's failures, with notes on what the
parent's ancestors tried.

``darwinian``: runs ``darwinian_evolver.EvolveProblemLoop`` on the same
problem. It is an optional, separately installed package (AGPL-3.0,
Python 3.11+):

    pip install "git+https://github.com/imbue-ai/darwinian_evolver"
"""

from __future__ import annotations

import importlib.util
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from evolution.code.evaluate import CodeEvaluation
from evolution.code.mutator import Failure, Mutation
from evolution.core.llm import BudgetExhausted

DARWINIAN_INSTALL = (
    'pip install "git+https://github.com/imbue-ai/darwinian_evolver"  '
    "(Python 3.11+, AGPL-3.0, brings its own model SDKs and numpy)"
)


class EngineUnavailable(RuntimeError):
    pass


@dataclass
class CodeProblem:
    initial: str
    evaluate: Callable[[str], CodeEvaluation]
    mutate: Callable[[str, list[Failure], list[str]], list[Mutation]]
    initial_evaluation: Optional[CodeEvaluation] = None
    failures_per_mutation: int = 3


@dataclass
class Candidate:
    id: str
    source: Optional[str]
    parent_id: Optional[str]
    iteration: int
    summary: str
    evaluation: Optional[CodeEvaluation]
    error: Optional[str] = None

    @property
    def viable(self) -> bool:
        return bool(self.evaluation and self.evaluation.viable)

    @property
    def score(self) -> float:
        return self.evaluation.score if self.evaluation else 0.0

    def to_dict(self) -> dict:
        return {"id": self.id, "parent": self.parent_id, "iteration": self.iteration, "summary": self.summary,
                "viable": self.viable, "score": self.score, "error": self.error,
                "evaluation": self.evaluation.to_dict() if self.evaluation else None}


@dataclass
class EngineResult:
    candidates: list[Candidate]
    stop_reason: str
    stats: dict = field(default_factory=dict)

    @property
    def root(self) -> Candidate:
        return self.candidates[0]

    def best(self) -> Candidate:
        """Highest-scoring viable candidate; ties go to the smallest change, then the earliest."""
        root = self.root
        viable = [c for c in self.candidates if c.viable]
        if not viable:
            return root

        def size(c: Candidate) -> int:
            import difflib
            return sum(1 for ln in difflib.ndiff(root.source.splitlines(), c.source.splitlines())
                       if ln[:1] in "+-")

        return max(viable, key=lambda c: (round(c.score, 9), -size(c), -c.iteration))


class Engine(Protocol):
    name: str

    def run(self, problem: CodeProblem, iterations: int, parents_per_iteration: int, seed: int) -> EngineResult:
        ...


def _note(child: Candidate, parent: Optional[Candidate]) -> str:
    if child.error:
        outcome = f"the edit did not apply ({child.error})"
    elif not child.viable:
        why = (child.evaluation.gate_errors or [f.id for f in child.evaluation.failures if f.kind != "objective"])
        outcome = "rejected: " + "; ".join(why[:3])
    else:
        outcome = f"score {child.score:.3f}" + (f" (parent {parent.score:.3f})" if parent else "")
    return f"{child.summary} -> {outcome}"


@dataclass
class BuiltinEngine:
    sharpness: float = 10.0
    midpoint_percentile: float = 75.0
    novelty_weight: float = 1.0
    name: str = "builtin"

    def _weights(self, pool: list[Candidate], children: dict[str, int], scores: list[float]) -> list[float]:
        ordered = sorted(scores)
        k = (len(ordered) - 1) * self.midpoint_percentile / 100
        lo, hi = math.floor(k), math.ceil(k)
        midpoint = ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)
        out = []
        for c in pool:
            perf = 1 / (1 + math.exp(-self.sharpness * (c.score - midpoint)))
            out.append(perf / (1 + self.novelty_weight * children.get(c.id, 0)))
        return out

    def run(self, problem: CodeProblem, iterations: int, parents_per_iteration: int = 2, seed: int = 0) -> EngineResult:
        rng = random.Random(seed)
        root_eval = problem.initial_evaluation or problem.evaluate(problem.initial)
        archive = [Candidate("c0", problem.initial, None, 0, "baseline", root_eval)]
        by_id = {"c0": archive[0]}
        children: dict[str, int] = {}
        stop = f"ran {iterations} iterations"
        for it in range(1, iterations + 1):
            if any(c.viable and not c.evaluation.trainable for c in archive):
                stop = "nothing left to fix"
                break
            pool = [c for c in archive if c.viable and c.evaluation.trainable]
            if not pool:
                stop = "nothing left to fix" if any(c.viable for c in archive) else "no viable candidate"
                break
            weights = self._weights(pool, children, [c.score for c in archive if c.viable])
            parents = []
            for _ in range(min(parents_per_iteration, len(pool))):
                pick = rng.choices(range(len(pool)), weights=weights)[0]
                parents.append(pool.pop(pick))
                weights.pop(pick)
            try:
                for parent in parents:
                    trainable = parent.evaluation.trainable
                    failures = rng.sample(trainable, min(problem.failures_per_mutation, len(trainable)))
                    notes, node = [], parent
                    while node and node.parent_id:  # what this lineage tried, oldest first
                        notes.insert(0, _note(node, by_id.get(node.parent_id)))
                        node = by_id.get(node.parent_id)
                    for m in problem.mutate(parent.source, failures, notes):
                        cid = f"c{len(archive)}"
                        evaluation = problem.evaluate(m.source) if m.source is not None else None
                        child = Candidate(cid, m.source, parent.id, it, m.summary, evaluation, m.error)
                        archive.append(child)
                        by_id[cid] = child
                        children[parent.id] = children.get(parent.id, 0) + 1
            except BudgetExhausted:
                stop = f"LLM-call budget spent in iteration {it}"
                break
        return EngineResult(archive, stop)


def darwinian_available() -> bool:
    return importlib.util.find_spec("darwinian_evolver") is not None


@dataclass
class DarwinianEngine:
    """Adapter over imbue's darwinian_evolver (imported only when this engine runs)."""

    sharpness: float = 10.0
    midpoint_percentile: float = 75.0
    novelty_weight: float = 1.0
    name: str = "darwinian"

    def run(self, problem: CodeProblem, iterations: int, parents_per_iteration: int = 2, seed: int = 0) -> EngineResult:
        if not darwinian_available():
            raise EngineUnavailable("the darwinian engine needs the darwinian_evolver package, which is not "
                                    f"installed. Install it with: {DARWINIAN_INSTALL}. Or use --engine builtin.")
        import numpy as np
        from darwinian_evolver.evolve_problem_loop import EvolveProblemLoop
        from darwinian_evolver.learning_log_view import AncestorLearningLogView
        from darwinian_evolver.problem import EvaluationFailureCase, EvaluationResult, Evaluator, Mutator, Organism
        from darwinian_evolver.problem import Problem as DEProblem

        random.seed(seed)
        np.random.seed(seed)
        archive: list[Candidate] = []
        ids: dict[str, str] = {}  # organism uuid -> candidate id
        state = {"stop": None, "iteration": 0}

        class SourceOrganism(Organism):
            source: str

        class Case(EvaluationFailureCase):
            detail: str = ""

        def to_result(ev: CodeEvaluation) -> EvaluationResult:
            cases = [Case(data_point_id=f.id, failure_type=f.kind, detail=f.detail) for f in ev.trainable]
            return EvaluationResult(score=ev.score, trainable_failure_cases=cases, is_viable=ev.viable)

        class Eval(Evaluator):
            def evaluate(self, organism):
                if organism.parent is None and problem.initial_evaluation is not None:
                    ev = problem.initial_evaluation
                else:
                    ev = problem.evaluate(organism.source)
                cid = f"c{len(archive)}"
                ids[str(organism.id)] = cid
                parent = ids.get(str(organism.parent.id)) if organism.parent else None
                archive.append(Candidate(cid, organism.source, parent, state["iteration"] if parent else 0,
                                         organism.from_change_summary or ("baseline" if parent is None else ""), ev))
                return to_result(ev)

        class Mut(Mutator):
            @property
            def supports_batch_mutation(self) -> bool:
                return True

            def mutate(self, organism, failure_cases, learning_log_entries):
                if state["stop"]:
                    return []
                failures = [Failure(c.data_point_id, c.failure_type, getattr(c, "detail", "")) for c in failure_cases]
                notes = [f"{e.attempted_change} -> {e.observed_outcome}" for e in learning_log_entries]
                try:
                    mutations = problem.mutate(organism.source, failures, notes)
                except BudgetExhausted:
                    state["stop"] = f"LLM-call budget spent in iteration {state['iteration']}"
                    return []
                out = []
                for m in mutations:
                    if m.source is None:  # keep failed edits in the lineage, outside the population
                        archive.append(Candidate(f"c{len(archive)}", None, ids.get(str(organism.id)),
                                                 state["iteration"], m.summary, None, m.error))
                        continue
                    out.append(SourceOrganism(source=m.source, parent=organism, from_failure_cases=failure_cases,
                                              from_change_summary=m.summary))
                return out

        de_problem = DEProblem(initial_organism=SourceOrganism(source=problem.initial), evaluator=Eval(),
                               mutators=[Mut()])
        loop = EvolveProblemLoop(de_problem, learning_log_view_type=(AncestorLearningLogView, {}),
                                 mutator_concurrency=1, evaluator_concurrency=1,
                                 num_parents_per_iteration=parents_per_iteration,
                                 midpoint_score_percentile=self.midpoint_percentile, sharpness=self.sharpness,
                                 novelty_weight=self.novelty_weight, batch_size=problem.failures_per_mutation)
        stop = f"ran {iterations} iterations"
        for it in range(1, iterations + 1):
            state["iteration"] = it
            if archive and any(c.viable and not c.evaluation.trainable for c in archive):
                stop = "nothing left to fix"
                break
            if archive and not any(c.viable and c.evaluation.trainable for c in archive):
                stop = "no viable candidate"
                break
            for _ in loop.run(1):
                pass
            if state["stop"]:
                stop = state["stop"]
                break
        if not archive:  # the loop evaluates the root on its first run
            raise RuntimeError("darwinian_evolver evaluated nothing")
        archive.sort(key=lambda c: int(c.id[1:]))
        return EngineResult(archive, stop)


ENGINES: dict[str, Callable[[], Engine]] = {"builtin": BuiltinEngine, "darwinian": DarwinianEngine}
