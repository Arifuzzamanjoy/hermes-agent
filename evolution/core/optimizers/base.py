"""The interface every optimizer backend implements, and the result it returns."""

from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from evolution.core.dataset_builder import EvalExample


@dataclass
class StepRecord:
    """One optimization step or candidate: what was proposed and what happened to it."""

    step: int
    accepted: bool
    reason: str
    val_score: Optional[float] = None
    candidate_chars: Optional[int] = None


@dataclass
class OptimizeResult:
    evolved_body: str
    baseline_val_score: float
    best_val_score: float
    history: list[StepRecord] = field(default_factory=list)
    budget: dict = field(default_factory=dict)
    stopped_reason: str = "steps_completed"
    mode: Optional[str] = None  # backend-specific variant, e.g. TextGrad "whole" or "sections"

    def to_dict(self) -> dict:
        return {
            "baseline_val_score": self.baseline_val_score,
            "best_val_score": self.best_val_score,
            "stopped_reason": self.stopped_reason,
            "mode": self.mode,
            "budget": self.budget,
            "history": [vars(h) for h in self.history],
        }


@runtime_checkable
class SkillOptimizer(Protocol):
    """Evolves a SKILL.md body.

    A backend reads and writes the markdown body (no frontmatter). It is
    built with its models, judge, budget and hard gate already wired in, so
    the CLI and the comparison harness treat every backend the same way:
    ``optimize`` returns the best body found within the budget, which may be
    the baseline itself when nothing beat it.
    """

    name: str

    def optimize(self, body: str, trainset: list[EvalExample],
                 valset: list[EvalExample]) -> OptimizeResult:
        ...
