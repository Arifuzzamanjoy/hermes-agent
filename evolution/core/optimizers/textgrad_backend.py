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

Long skills can be optimized one ``##`` section at a time (``mode="sections"``):
each section is its own ``tg.Variable``, the agent's system prompt is their
sum, and each step rewrites one section in turn. The rewriter then only has
to reproduce one section, which keeps its output short (no truncated or
collapsed rewrites of a 15 KB file) and keeps the rest of the skill verbatim.

``textgrad`` writes a JSONL log of every prompt to ``$TEXTGRAD_LOG_DIR``
(default ``./logs/``) the moment it is imported, so it is imported only inside
``TextGradOptimizer.optimize``, after the log directory has been pointed into
the run's output folder.
"""

import functools
import operator
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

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

SECTION_ROLE_DESCRIPTION = (
    "section {index} of {count} ('{heading}') of this text: {role} "
    "Only this section is being rewritten."
)

SECTION_CONSTRAINTS = [
    "Rewrite only this section. Keep it at most {growth:.0%} longer than it is now.",
    "Keep this section's heading line exactly as it is, and keep every safety warning, pitfall or incident lesson in it.",
    "Change what the feedback shows is missing or wrong in this section; do not drop or summarise content the feedback does not mention.",
    "Return only this section's markdown: no other sections, no YAML frontmatter and no '---' fences.",
]

# A body longer than this is optimized section by section in "auto" mode.
SECTION_MODE_THRESHOLD_CHARS = 8_000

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
    mode: str = "whole"  # "whole", "sections", or "auto" (sections above SECTION_MODE_THRESHOLD_CHARS)


def split_sections(body: str) -> list[str]:
    """Split a markdown body at ``## `` headings outside code fences.

    Text before the first ``##`` heading (title, intro) is its own section.
    ``"\n\n".join(split_sections(body))`` equals ``body`` up to blank lines
    around the headings.
    """
    sections, current, in_fence = [], [], False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("## ") and any(part.strip() for part in current):
            sections.append("\n".join(current).strip())
            current = []
        current.append(line)
    if any(part.strip() for part in current):
        sections.append("\n".join(current).strip())
    return sections


def join_sections(sections: list[str]) -> str:
    return "\n\n".join(section.strip() for section in sections)


def resolve_mode(mode: str, body: str) -> str:
    if mode not in ("whole", "sections", "auto"):
        raise ValueError(f"unknown TextGrad mode {mode!r}")
    if mode == "auto":
        mode = "sections" if len(body) > SECTION_MODE_THRESHOLD_CHARS else "whole"
    if mode == "sections" and len(split_sections(body)) < 2:
        return "whole"
    return mode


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
    name: str = "textgrad"
    # What the text is, for the critic and rewriter; default: a SKILL.md body.
    role_description: Optional[str] = None
    # Extra rules for every rewrite (both modes), e.g. "keep every (fixed) line".
    extra_constraints: tuple[str, ...] = ()

    @property
    def role(self) -> str:
        return self.role_description or ROLE_DESCRIPTION.format(name=self.skill_name)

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
        tgd_class = _make_full_text_tgd(tg)
        mode = resolve_mode(self.settings.mode, body)
        params = (_SectionParams(tg, body, self, tgd_class, optimizer_engine) if mode == "sections"
                  else _WholeParams(tg, body, self, tgd_class, optimizer_engine))
        rng = random.Random(self.settings.seed)

        result = OptimizeResult(evolved_body=body, baseline_val_score=0.0, best_val_score=0.0)
        result.stopped_reason = "steps_completed"
        try:
            result.baseline_val_score = result.best_val_score = self.val_score(body, valset)
        except BudgetExhausted:
            result.stopped_reason = "budget_exhausted_before_first_step"
            result.budget = self.forward.budget.summary()
            return result

        best_candidate = params.value()  # normalised form of the current best body
        for step in range(1, self.settings.steps + 1):
            try:
                record = self._step(tg, step, params, forward_engine, critic_engine, rng,
                                    trainset, valset, best_candidate, result)
            except BudgetExhausted:
                result.stopped_reason = "budget_exhausted"
                params.revert()
                break
            result.history.append(record)
            if record.accepted:
                best_candidate = params.value()
                result.evolved_body = best_candidate
                result.best_val_score = record.val_score
                params.accept()
            else:
                params.revert()

        result.budget = self.forward.budget.summary()
        result.mode = mode
        return result

    def _step(self, tg, step, params, forward_engine, critic_engine, rng,
              trainset, valset, best_candidate: str, result: OptimizeResult) -> StepRecord:
        batch = rng.sample(trainset, k=min(self.settings.batch_size, len(trainset)))
        system_prompt, tgd, label = params.prepare(step)
        agent = tg.BlackboxLLM(engine=forward_engine, system_prompt=system_prompt)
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
            return StepRecord(step, False, label + "optimizer reply had no <IMPROVED_VARIABLE> tags")

        candidate = params.value()
        if candidate.strip() == best_candidate.strip():
            return StepRecord(step, False, label + "no change", candidate_chars=len(candidate))
        failures = self.gate(candidate)
        if failures:
            return StepRecord(step, False, label + "gate failed: " + "; ".join(failures),
                              candidate_chars=len(candidate))
        score = self.val_score(candidate, valset)
        if score > result.best_val_score:
            return StepRecord(step, True, label + "improved val score", score, len(candidate))
        return StepRecord(step, False, label + "val score did not improve", score, len(candidate))


class _WholeParams:
    """The whole body as one trainable variable."""

    def __init__(self, tg, body, owner: TextGradOptimizer, tgd_class, engine):
        self.best = body
        self.skill = tg.Variable(body, requires_grad=True, role_description=owner.role)
        constraints = [c.format(max_chars=owner.max_chars, growth=owner.max_growth) for c in CONSTRAINTS]
        constraints += list(owner.extra_constraints)
        self.tgd = tgd_class([self.skill], engine=engine, constraints=constraints,
                             gradient_memory=owner.settings.gradient_memory)

    def prepare(self, step):
        return self.skill, self.tgd, ""

    def value(self) -> str:
        return self.skill.value

    def accept(self):
        self.best = self.skill.value

    def revert(self):
        self.skill.set_value(self.best)


class _SectionParams:
    """One trainable variable per ``##`` section; each step rewrites the next section."""

    def __init__(self, tg, body, owner: TextGradOptimizer, tgd_class, engine):
        self.tg = tg
        sections = split_sections(body)
        self.best = list(sections)
        self.headings = [section.splitlines()[0].strip() for section in sections]
        self.variables = [
            tg.Variable(section, requires_grad=False, role_description=SECTION_ROLE_DESCRIPTION.format(
                index=i + 1, count=len(sections), heading=self.headings[i][:80], role=owner.role))
            for i, section in enumerate(sections)
        ]
        self.role = owner.role
        constraints = [c.format(growth=owner.max_growth) for c in SECTION_CONSTRAINTS]
        constraints += list(owner.extra_constraints)
        self.tgds = [tgd_class([v], engine=engine, constraints=constraints,
                               gradient_memory=owner.settings.gradient_memory) for v in self.variables]
        self.separator = tg.Variable("\n\n", requires_grad=False, role_description="section separator")

    def prepare(self, step):
        index = (step - 1) % len(self.variables)
        for i, variable in enumerate(self.variables):
            variable.requires_grad = i == index
        parts = []
        for i, variable in enumerate(self.variables):
            if i:
                parts.append(self.separator)
            parts.append(variable)
        system_prompt = functools.reduce(operator.add, parts)
        system_prompt.set_role_description(self.role)
        return system_prompt, self.tgds[index], f"section '{self.headings[index][:60]}': "

    def value(self) -> str:
        return join_sections([v.value for v in self.variables])

    def accept(self):
        self.best = [v.value for v in self.variables]

    def revert(self):
        for variable, text in zip(self.variables, self.best, strict=True):
            variable.set_value(text)
