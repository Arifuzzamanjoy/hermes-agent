"""Build any optimizer backend for any text target.

Skills, tool descriptions and system prompt sections are all evolved as one
text body with a judge, a hard gate and an LLM-call budget, so the three
backends (GEPA, MIPROv2, TextGrad) are built here once and every phase calls
``build_text_optimizer`` with its own body, judge and gate.

A judge is anything with ``score(task, rubric, output, instructions)``
returning an object with ``composite`` (0..1) and ``feedback`` (text): the
LLM rubric judge for skills and prompts, the exact-match tool-selection
judge for tool descriptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from evolution.core.llm import LLMBudget, LLMClient, cap_output_tokens
from evolution.core.optimizers.base import SkillOptimizer

OPTIMIZERS = ("gepa", "miprov2", "textgrad")


@dataclass(frozen=True)
class RunSettings:
    """Everything that decides how one optimization run behaves."""

    optimizer: str = "gepa"
    iterations: int = 10
    optimizer_model: str = "openai/gpt-4.1"
    eval_model: str = "openai/gpt-4.1-mini"
    judge_model: Optional[str] = None  # default: eval_model
    max_llm_calls: Optional[int] = 300
    batch_size: int = 3
    seed: int = 0
    textgrad_mode: str = "auto"
    num_threads: int = 1

    @property
    def judge(self) -> str:
        return self.judge_model or self.eval_model

    def role_models(self) -> dict[str, str]:
        """Which model each budget role ran on, for pricing token counts."""
        return {
            "forward": self.eval_model,
            "forward+reflection": self.eval_model,
            "reflection": self.optimizer_model,
            "critique": self.optimizer_model,
            "rewrite": self.optimizer_model,
            "judge": self.judge,
        }


def rewrite_token_limit(body: str, max_growth: float) -> int:
    """Room for the rewriter to return the whole (possibly grown) body."""
    return max(4096, int(len(body) * (1 + max_growth) / 3) + 1024)


def build_text_optimizer(settings: RunSettings, *, target_name: str, body: str, judge,
                         gate: Callable[[str], list[str]], budget: LLMBudget, max_chars: int,
                         max_growth: float, log_dir: Path, role_description: Optional[str] = None,
                         extra_constraints: tuple[str, ...] = ()) -> SkillOptimizer:
    """One backend over ``body``, drawing every call from ``budget``.

    ``role_description`` and ``extra_constraints`` tell TextGrad's critic and
    rewriter what the text is and what must not change; GEPA and MIPROv2 see
    only the text and the judge's feedback, so for them the gate is what holds.
    """
    if settings.optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {settings.optimizer!r} (choose from {', '.join(OPTIMIZERS)})")
    rewrite_tokens = rewrite_token_limit(body, max_growth)

    if settings.optimizer == "textgrad":
        from evolution.core.optimizers.textgrad_backend import (
            TextGradOptimizer,
            TextGradSettings,
        )

        return TextGradOptimizer(
            skill_name=target_name,
            forward=LLMClient(settings.eval_model, budget, role="forward"),
            critic=LLMClient(settings.optimizer_model, budget, role="critique"),
            optimizer=LLMClient(settings.optimizer_model, budget, role="rewrite", max_tokens=rewrite_tokens),
            judge=judge,
            gate=gate,
            max_chars=max_chars,
            max_growth=max_growth,
            log_dir=log_dir,
            settings=TextGradSettings(steps=settings.iterations, batch_size=settings.batch_size,
                                      seed=settings.seed, mode=settings.textgrad_mode),
            role_description=role_description,
            extra_constraints=tuple(extra_constraints),
        )

    import dspy

    from evolution.core.optimizers.dspy_backend import DSPyOptimizer

    # cache=False: a cached reply would cost nothing but still count against the budget,
    # and would make seeds look less different than they are.
    forward_lm = dspy.LM(settings.eval_model, cache=False, temperature=0.0,
                         max_tokens=cap_output_tokens(settings.eval_model, 4096))
    reflection_lm = dspy.LM(settings.optimizer_model, cache=False, temperature=1.0,
                            max_tokens=cap_output_tokens(settings.optimizer_model, rewrite_tokens))
    return DSPyOptimizer(
        name=settings.optimizer,
        forward_lm=forward_lm,
        reflection_lm=reflection_lm,
        judge=judge,
        budget=budget,
        gate=gate,
        iterations=settings.iterations,
        seed=settings.seed,
        minibatch_size=settings.batch_size,
        num_threads=settings.num_threads,
        log_dir=str(log_dir),
    )


def fresh_log_dir(log_dir: Path) -> Path:
    """GEPA resumes from a state file it finds in its log dir; a rerun must start fresh."""
    if log_dir.exists() and any(log_dir.iterdir()):
        from datetime import datetime

        return log_dir.with_name(f"{log_dir.name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    return log_dir
