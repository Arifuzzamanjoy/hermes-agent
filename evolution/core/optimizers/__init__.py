"""Optimizer backends for skill evolution.

- ``base``: the ``SkillOptimizer`` interface and the ``OptimizeResult`` /
  ``StepRecord`` shapes every backend returns.
- ``dspy_backend``: DSPy GEPA (and MIPROv2), with the skill body as the
  predictor's instructions so the optimizer actually rewrites it.
- ``textgrad_backend``: TextGrad (textual gradient descent) over the skill body.

The backends are imported lazily by the CLI: ``textgrad`` is an optional extra.
"""

from evolution.core.optimizers.base import OptimizeResult, SkillOptimizer, StepRecord

__all__ = ["OptimizeResult", "SkillOptimizer", "StepRecord"]
