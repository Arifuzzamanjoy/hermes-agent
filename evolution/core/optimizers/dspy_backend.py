"""DSPy backends (GEPA and MIPROv2) that actually rewrite the skill.

The original DSPy path passed the skill as an *input field* of
``SkillModule``. DSPy optimizers only rewrite predictor instructions and
demos, so the skill text came back unchanged, and ``dspy.GEPA(max_steps=...)``
raised ``TypeError`` on DSPy 3.x, so every run silently fell back to MIPROv2.

Here the skill body *is* the predictor's instructions (``SkillAgent``), the
metric is the shared rubric judge with five arguments and textual feedback
(what GEPA reflects on), GEPA gets a ``reflection_lm``, and every LLM call,
including the reflection model's, draws from the same ``LLMBudget`` the
TextGrad backend uses. GEPA stops when the budget left would not cover
another iteration; a hard cap stops anything that slips past.

GEPA does not know the size and retention gates, so the result is the best
*gate-passing* candidate by val score, and only if it beats the baseline.
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional

import dspy

from evolution.core.dataset_builder import EvalExample
from evolution.core.judge import SkillJudge
from evolution.core.llm import BudgetExhausted, LLMBudget, budgeted_dspy_lm, record_dspy_usage
from evolution.core.optimizers.base import OptimizeResult, StepRecord

PREDICTOR_NAME = "agent"


class SkillAgent(dspy.Module):
    """An agent whose instructions are the skill body.

    The body is the optimizable parameter: GEPA and MIPROv2 rewrite
    ``self.agent.signature.instructions``. The task is the only input.
    """

    def __init__(self, body: str):
        super().__init__()
        signature = dspy.Signature(
            {
                "task_input": (str, dspy.InputField(desc="The task the user gives you")),
                "response": (str, dspy.OutputField(desc="Your response to the task")),
            },
            body,
        )
        self.agent = dspy.Predict(signature)

    @property
    def body(self) -> str:
        return self.agent.signature.instructions

    def forward(self, task_input: str) -> dspy.Prediction:
        result = self.agent(task_input=task_input)
        # Carry the instructions so the judge sees the candidate that produced the response.
        return dspy.Prediction(response=result.response, skill=self.body)


def to_dspy_examples(examples: list[EvalExample]) -> list[dspy.Example]:
    return [
        dspy.Example(task_input=ex.task_input, expected_behavior=ex.expected_behavior).with_inputs("task_input")
        for ex in examples
    ]


def make_judge_metric(judge: SkillJudge):
    """GEPA's five-argument feedback metric, backed by the shared rubric judge.

    GEPA scores a minibatch once to evaluate it and again to collect feedback
    for reflection, on the same outputs. Verdicts are memoised per
    (task, rubric, response, skill) so the judge is paid once per response.
    """
    verdicts = {}

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        output = getattr(pred, "response", "") or ""
        skill = getattr(pred, "skill", "") or ""
        key = (gold.task_input, gold.expected_behavior, output, skill)
        if key not in verdicts:
            verdicts[key] = judge.score(*key)
        score = verdicts[key]
        return dspy.Prediction(score=score.composite, feedback=score.feedback or None)

    return metric


def make_float_metric(judge: SkillJudge):
    """MIPROv2's ``(example, prediction, trace)`` metric returning a float."""
    feedback_metric = make_judge_metric(judge)

    def metric(gold, pred, trace=None):
        return feedback_metric(gold, pred, trace).score

    return metric


class BudgetStopper:
    """GEPA stop condition: stop when the budget left can't cover another iteration.

    It also remembers the latest candidates and their val scores, so a run that
    hits the hard cap mid-iteration still returns its best candidate so far.
    """

    def __init__(self, budget: LLMBudget, reserve: int):
        self.budget = budget
        self.reserve = reserve
        self.triggered = False
        self.candidates: list[str] = []
        self.val_scores: list[float] = []

    def __call__(self, gepa_state) -> bool:
        try:
            self.candidates = [c.get(PREDICTOR_NAME, "") for c in gepa_state.program_candidates]
            self.val_scores = list(gepa_state.program_full_scores_val_set)
        except AttributeError:
            pass
        remaining = self.budget.remaining
        if remaining is not None and remaining < self.reserve:
            self.triggered = True
        return self.triggered


def iteration_reserve(minibatch_size: int, val_size: int) -> int:
    """LLM calls one GEPA iteration can spend: two minibatch evals, a reflection, a full val eval.

    Each metric call is two LLM calls (the agent and the judge).
    """
    return 2 * (2 * minibatch_size) + 1 + 2 * val_size


@dataclass
class DSPyOptimizer:
    """GEPA or MIPROv2 over the skill body, on the shared judge and budget.

    ``forward_lm`` and ``reflection_lm`` are DSPy LMs (build real ones with
    ``cache=False``); they are wrapped to draw from ``budget``.
    ``gate`` takes a candidate body and returns the hard constraints it fails.
    """

    name: str  # "gepa" or "miprov2"
    forward_lm: object
    reflection_lm: object
    judge: SkillJudge
    budget: LLMBudget
    gate: Callable[[str], list[str]]
    iterations: int = 10
    seed: int = 0
    minibatch_size: int = 3
    num_threads: Optional[int] = 1
    log_dir: Optional[str] = None

    def __post_init__(self):
        if self.name not in ("gepa", "miprov2"):
            raise ValueError(f"unknown DSPy optimizer {self.name!r}")
        self._role_by_model = {}
        forward_model = getattr(self.forward_lm, "model", "forward")
        reflection_model = getattr(self.reflection_lm, "model", "reflection")
        reflection_role = "forward+reflection" if reflection_model == forward_model else "reflection"
        self._role_by_model[forward_model] = "forward" if reflection_role == "reflection" else reflection_role
        self._role_by_model[reflection_model] = reflection_role
        budgeted_dspy_lm(self.forward_lm, self.budget, "forward")
        budgeted_dspy_lm(self.reflection_lm, self.budget, "reflection")

    def optimize(self, body: str, trainset: list[EvalExample],
                 valset: list[EvalExample]) -> OptimizeResult:
        if not trainset or not valset:
            raise ValueError(f"{self.name} needs at least one train and one val example")
        train, val = to_dspy_examples(trainset), to_dspy_examples(valset)
        student = SkillAgent(body)

        with dspy.context(lm=self.forward_lm), dspy.track_usage() as usage:
            if self.name == "gepa":
                result = self._gepa(student, body, train, val)
            else:
                result = self._miprov2(student, body, train, val)
        record_dspy_usage(usage.get_total_tokens(), self.budget, self._role_by_model)
        result.budget = self.budget.summary()
        return result

    # ── GEPA ────────────────────────────────────────────────────────────
    def _gepa(self, student: SkillAgent, body: str, train, val) -> OptimizeResult:
        reserve = iteration_reserve(self.minibatch_size, len(val))
        stopper = BudgetStopper(self.budget, reserve)
        if self.budget.max_calls is not None:
            # Upper bound only (each metric call costs at least one agent call);
            # the stopper ends the run first.
            max_metric_calls = max(len(val) + 1, self.budget.max_calls)
        else:
            max_metric_calls = self.iterations * (len(train) + len(val))

        optimizer = dspy.GEPA(
            metric=make_judge_metric(self.judge),
            max_metric_calls=max_metric_calls,
            reflection_lm=self.reflection_lm,
            reflection_minibatch_size=self.minibatch_size,
            num_threads=self.num_threads,
            track_stats=True,
            log_dir=self.log_dir,
            seed=self.seed,
            gepa_kwargs={"stop_callbacks": [stopper]},
        )
        stopped = "max_metric_calls"
        try:
            program = optimizer.compile(student, trainset=train, valset=val)
            details = program.detailed_results
            candidates = [c.agent.signature.instructions for c in details.candidates]
            scores = list(details.val_aggregate_scores)
            if stopper.triggered:
                stopped = "budget_reserve_reached"
        except BudgetExhausted:
            candidates, scores = stopper.candidates, stopper.val_scores
            stopped = "budget_exhausted"
        if not candidates:
            return OptimizeResult(evolved_body=body, baseline_val_score=0.0, best_val_score=0.0,
                                  stopped_reason="budget_exhausted_before_first_step")
        return self._select(body, candidates, scores, stopped)

    def _select(self, body: str, candidates: list[str], scores: list[float], stopped: str) -> OptimizeResult:
        """Pick the best gate-passing candidate that beats the baseline (candidate 0)."""
        baseline_score = scores[0] if scores else 0.0
        history, passing = [], []
        for idx in range(1, len(candidates)):
            text, score = candidates[idx], scores[idx] if idx < len(scores) else None
            if score is None or not math.isfinite(score):
                history.append(StepRecord(idx, False, "not scored on the full val set", None, len(text)))
                continue
            if text.strip() == body.strip():
                history.append(StepRecord(idx, False, "no change", score, len(text)))
                continue
            failures = self.gate(text)
            if failures:
                history.append(StepRecord(idx, False, "gate failed: " + "; ".join(failures), score, len(text)))
                continue
            history.append(StepRecord(idx, False, "val score did not beat the chosen candidate", score, len(text)))
            passing.append((score, idx))

        best_body, best_score = body, baseline_score
        if passing:
            score, idx = max(passing)
            if score > baseline_score:
                best_body, best_score = candidates[idx], score
                for record in history:
                    if record.step == idx:
                        record.accepted, record.reason = True, "best val score among gate-passing candidates"
            else:
                for record in history:
                    if record.reason.startswith("val score"):
                        record.reason = "val score did not beat the baseline"
        return OptimizeResult(evolved_body=best_body, baseline_val_score=baseline_score,
                              best_val_score=best_score, history=history, stopped_reason=stopped)

    # ── MIPROv2 ─────────────────────────────────────────────────────────
    def _miprov2(self, student: SkillAgent, body: str, train, val) -> OptimizeResult:
        """Instruction-only MIPROv2 (no few-shot demos, which a SKILL.md can't hold)."""
        metric = make_float_metric(self.judge)
        stopped = "trials_completed"
        try:
            baseline_score = self._val_score(student, val, metric)
        except BudgetExhausted:
            return OptimizeResult(evolved_body=body, baseline_val_score=0.0, best_val_score=0.0,
                                  stopped_reason="budget_exhausted_before_first_step")
        optimizer = dspy.MIPROv2(
            metric=metric,
            prompt_model=self.reflection_lm,
            task_model=self.forward_lm,
            max_bootstrapped_demos=0,
            max_labeled_demos=0,
            auto="light",
            num_threads=self.num_threads,
            seed=self.seed,
            verbose=False,
        )
        try:
            program = optimizer.compile(student, trainset=train, valset=val)
            candidate = program.agent.signature.instructions
            score = self._val_score(program, val, metric)
        except BudgetExhausted:
            return OptimizeResult(evolved_body=body, baseline_val_score=baseline_score,
                                  best_val_score=baseline_score, stopped_reason="budget_exhausted")
        return self._select(body, [body, candidate], [baseline_score, score], stopped)

    @staticmethod
    def _val_score(program, val, metric) -> float:
        scores = [metric(ex, program(task_input=ex.task_input)) for ex in val]
        return sum(scores) / max(1, len(scores))
