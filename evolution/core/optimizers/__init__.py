"""Optimizer backends for skill evolution.

- ``base``: ``OptimizeResult`` / ``StepRecord``, the shape every backend returns.
- ``textgrad_backend``: TextGrad (textual gradient descent) over the skill body.
  Imported lazily by the CLI because ``textgrad`` is an optional extra.
"""

from evolution.core.optimizers.base import OptimizeResult, StepRecord

__all__ = ["OptimizeResult", "StepRecord"]
