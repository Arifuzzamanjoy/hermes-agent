"""Small statistics helpers for comparing optimizers on the same holdout set."""

from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class PairedDiff:
    """Mean of ``after - before`` over paired examples, with a bootstrap CI."""

    mean: float
    low: float
    high: float
    n: int

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def to_dict(self) -> dict:
        return {"mean": self.mean, "ci_low": self.low, "ci_high": self.high, "n": self.n,
                "excludes_zero": self.excludes_zero}


def paired_bootstrap(before: list[float], after: list[float], *, resamples: int = 10_000,
                     confidence: float = 0.95, seed: int = 0) -> PairedDiff:
    """Percentile bootstrap CI for the mean paired difference ``after - before``.

    Examples are resampled with replacement as pairs, so per-example difficulty
    cancels out. Seeded, so a report can be regenerated exactly.
    """
    if len(before) != len(after):
        raise ValueError(f"paired scores differ in length: {len(before)} vs {len(after)}")
    if not before:
        raise ValueError("need at least one paired score")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    diffs = [b - a for a, b in zip(before, after, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    low = means[int(tail * (resamples - 1))]
    high = means[int((1 - tail) * (resamples - 1))]
    return PairedDiff(mean=mean(diffs), low=low, high=high, n=n)
