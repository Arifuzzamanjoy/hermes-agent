"""TextGrad backend: textual gradient descent over a SKILL.md body.

The skill body is one trainable ``tg.Variable`` used as the system prompt of
a ``tg.BlackboxLLM`` agent. For each training task the agent's response is
critiqued against that task's rubric (``tg.TextLoss``), the critiques are
backpropagated to the skill, and ``tg.TGD`` rewrites it.

TGD's natural-language constraints are only requests, so every candidate also
has to pass the hard gate (the real ``ConstraintValidator`` on the full file)
and beat the best validation score so far; otherwise the skill reverts to the
best value. That is the validation-revert loop from TextGrad's prompt
optimization recipe, and it is what stops monolithic rewrites from shrinking
the skill while the score drifts up (context collapse, ACE, arXiv 2510.04618).

``textgrad`` writes a JSONL log of every prompt to ``$TEXTGRAD_LOG_DIR``
(default ``./logs/``) the moment it is imported, so it is imported only inside
``TextGradOptimizer.optimize``, after the log directory has been pointed into
the run's output folder.
"""

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from evolution.core.dataset_builder import EvalExample
from evolution.core.judge import SkillJudge
from evolution.core.llm import BudgetExhausted, LLMClient
from evolution.core.optimizers.base import OptimizeResult, StepRecord

ROLE_DESCRIPTION = (
    "SKILL.md body: the procedure an AI agent follows for the '{name}' skill. "
    "It is the agent's system prompt."
)

CONSTRAINTS = [
    "Keep the result under {max_chars} characters and at most {growth:.0%} longer than the original.",
    "Keep the skill's purpose, every markdown heading, and every safety warning, pitfall or incident lesson.",
    "Change what the feedback shows is missing or wrong; do not drop or summarise content the feedback does not mention.",
    "Return only the markdown body: no YAML frontmatter and no '---' fences.",
]

LOSS_INSTRUCTION = """You evaluate an AI agent's response to a task against this rubric:

<RUBRIC>
{rubric}
</RUBRIC>

List concisely what is missing or wrong in the response compared with the rubric,
and which part of the agent's instructions most likely caused it. If the response
fully meets the rubric, say so. Do not rewrite the response."""


@dataclass(frozen=True)
class TextGradSettings:
    steps: int = 5
    batch_size: int = 3
    seed: int = 0
    gradient_memory: int = 0  # TGD's past-feedback window; 0 disables it


def _load_textgrad(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TEXTGRAD_LOG_DIR", str(log_dir))
    import textgrad

    return textgrad


def _make_engine(tg, client: LLMClient):
    """Adapt an ``LLMClient`` to TextGrad's engine interface.

    TextGrad's own OpenAI engines cache replies on disk and default to 2,000
    output tokens; its LiteLLM engine drops ``temperature`` and ``max_tokens``.
    Going through ``LLMClient`` keeps every call uncached, counted and sized.
    """

    class _ClientEngine(tg.EngineLM):
        model_string = client.model

        def generate(self, content, system_prompt=None, **kwargs):
            return client.complete(content, system_prompt=system_prompt)

        def __call__(self, content, system_prompt=None, **kwargs):
            return self.generate(content, system_prompt=system_prompt)

    return _ClientEngine()


def _make_full_text_tgd(tg):
    """TGD that shows the rewriter the whole skill.

    Stock TGD puts only the first and last 10 words of the variable in its
    update prompt (``get_short_value``), with "(...)" in between; the full
    text appears only inside each critique's conversation context. For a
    multi-kilobyte SKILL.md that invites truncated or "(...)"-laden rewrites.
    """
    from textgrad.optimizer.optimizer import construct_tgd_prompt, get_gradient_and_context_text

    class _FullTextTGD(tg.TGD):
        def _update_prompt(self, variable):
            grad_memory = self.get_gradient_memory_text(variable)
            return construct_tgd_prompt(
                do_constrained=self.do_constrained,
                do_in_context_examples=self.do_in_context_examples and len(self.in_context_examples) > 0,
                do_gradient_memory=self.do_gradient_memory and grad_memory != "",
                variable_desc=variable.get_role_description(),
                variable_value=variable.value,
                variable_grad=get_gradient_and_context_text(variable),
                variable_short=variable.value,
                constraint_text=self.constraint_text,
                new_variable_start_tag=self.new_variable_tags[0],
                new_variable_end_tag=self.new_variable_tags[1],
                in_context_examples="\n".join(self.in_context_examples),
                gradient_memory=grad_memory,
            )

    return _FullTextTGD


@dataclass
class TextGradOptimizer:
    """Evolve a skill body with TextGrad.

    ``gate`` takes a candidate body and returns the names and messages of the
    hard constraints it fails (empty list = passes).
    """

    skill_name: str
    forward: LLMClient
    critic: LLMClient
    optimizer: LLMClient
    judge: SkillJudge
    gate: Callable[[str], list[str]]
    max_chars: int
    max_growth: float
    log_dir: Path
    settings: TextGradSettings = TextGradSettings()

    def val_score(self, body: str, valset: list[EvalExample]) -> float:
        scores = []
        for ex in valset:
            output = self.forward.complete(ex.task_input, system_prompt=body)
            scores.append(self.judge.score(ex.task_input, ex.expected_behavior, output, body).composite)
        return sum(scores) / max(1, len(scores))

    def optimize(self, body: str, trainset: list[EvalExample],
                 valset: list[EvalExample]) -> OptimizeResult:
        if not trainset or not valset:
            raise ValueError("TextGrad needs at least one train and one val example")

        tg = _load_textgrad(self.log_dir)
        forward_engine = _make_engine(tg, self.forward)
        critic_engine = _make_engine(tg, self.critic)
        optimizer_engine = _make_engine(tg, self.optimizer)

        skill = tg.Variable(body, requires_grad=True,
                            role_description=ROLE_DESCRIPTION.format(name=self.skill_name))
        agent = tg.BlackboxLLM(engine=forward_engine, system_prompt=skill)
        constraints = [c.format(max_chars=self.max_chars, growth=self.max_growth) for c in CONSTRAINTS]
        tgd = _make_full_text_tgd(tg)([skill], engine=optimizer_engine, constraints=constraints,
                                      gradient_memory=self.settings.gradient_memory)
        rng = random.Random(self.settings.seed)

        result = OptimizeResult(evolved_body=body, baseline_val_score=0.0, best_val_score=0.0)
        try:
            result.baseline_val_score = result.best_val_score = self.val_score(body, valset)
        except BudgetExhausted:
            result.stopped_reason = "budget_exhausted_before_first_step"
            result.budget = self.forward.budget.summary()
            return result

        for step in range(1, self.settings.steps + 1):
            try:
                record = self._step(tg, step, agent, skill, tgd, critic_engine, rng,
                                    trainset, valset, result)
            except BudgetExhausted:
                result.stopped_reason = "budget_exhausted"
                break
            result.history.append(record)
            if record.accepted:
                result.evolved_body = skill.value
                result.best_val_score = record.val_score
            else:
                skill.set_value(result.evolved_body)

        skill.set_value(result.evolved_body)
        result.budget = self.forward.budget.summary()
        return result

    def _step(self, tg, step, agent, skill, tgd, critic_engine, rng,
              trainset, valset, result: OptimizeResult) -> StepRecord:
        batch = rng.sample(trainset, k=min(self.settings.batch_size, len(trainset)))
        tgd.zero_grad()
        losses = []
        for ex in batch:
            task = tg.Variable(ex.task_input, requires_grad=False,
                               role_description="task given to the agent")
            loss_fn = tg.TextLoss(LOSS_INSTRUCTION.format(rubric=ex.expected_behavior),
                                  engine=critic_engine)
            losses.append(loss_fn(agent(task)))
        tg.sum(losses).backward(engine=critic_engine)

        try:
            tgd.step()
        except IndexError as e:
            if "could not be indexed" not in str(e):
                raise
            return StepRecord(step, False, "optimizer reply had no <IMPROVED_VARIABLE> tags")

        candidate = skill.value
        if candidate.strip() == result.evolved_body.strip():
            return StepRecord(step, False, "no change", candidate_chars=len(candidate))
        failures = self.gate(candidate)
        if failures:
            return StepRecord(step, False, "gate failed: " + "; ".join(failures),
                              candidate_chars=len(candidate))
        score = self.val_score(candidate, valset)
        if score > result.best_val_score:
            return StepRecord(step, True, "improved val score", score, len(candidate))
        return StepRecord(step, False, "val score did not improve", score, len(candidate))
