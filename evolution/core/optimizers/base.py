"""Result shapes shared by optimizer backends."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class StepRecord:
    """One optimization step: what was proposed and what happened to it."""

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

    def to_dict(self) -> dict:
        return {
            "baseline_val_score": self.baseline_val_score,
            "best_val_score": self.best_val_score,
            "stopped_reason": self.stopped_reason,
            "budget": self.budget,
            "history": [vars(h) for h in self.history],
        }
