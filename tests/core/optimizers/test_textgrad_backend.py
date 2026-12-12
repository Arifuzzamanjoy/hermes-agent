"""Behaviour of the TextGrad backend, driven by a scripted model (no network)."""

import json
import os
import tempfile

import pytest

# textgrad opens a prompt log under $TEXTGRAD_LOG_DIR (default ./logs/) on import.
os.environ.setdefault("TEXTGRAD_LOG_DIR", tempfile.mkdtemp(prefix="textgrad-test-logs-"))
pytest.importorskip("textgrad")

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.core.dataset_builder import EvalExample
from evolution.core.judge import SkillJudge
from evolution.core.llm import LLMBudget, LLMClient
from evolution.core.optimizers.textgrad_backend import TextGradOptimizer, TextGradSettings
from evolution.skills.skill_module import reassemble_skill

FRONTMATTER = "name: demo\ndescription: A demo skill"
BASELINE = """# Demo

## Procedure
1. Read the request.
2. Answer it.

## Pitfalls
- Never run destructive commands without asking."""

IMPROVED = BASELINE.replace("2. Answer it.", "2. Answer; Cite the file.")
COLLAPSED = "# Demo\n\nAnswer the request."


def _reply(text):
    return {"choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class ScriptedModel:
    """Plays every role: agent, critic, TGD rewriter and judge.

    The judge scores 0.9 when the agent was given a skill that asks for
    citations, 0.4 otherwise; the rewriter returns ``rewrites`` in order.
    """

    def __init__(self, rewrites):
        self.rewrites = list(rewrites)
        self.rewrite_prompts = []

    def __call__(self, model, messages, temperature, max_tokens):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        user = messages[-1]["content"]
        if "<IMPROVED_VARIABLE>" in system:
            self.rewrite_prompts.append(user)
            return _reply(f"<IMPROVED_VARIABLE>{self.rewrites.pop(0)}</IMPROVED_VARIABLE>")
        if system.startswith("You grade"):
            score = 0.9 if "Cite the file" in user else 0.4
            return _reply(json.dumps({"correctness": score, "procedure_following": score,
                                      "conciseness": score, "feedback": "ok"}))
        if "rubric" in system.lower():
            return _reply("The response does not cite where its answer came from.")
        return _reply("Here is my answer.")


def _optimizer(tmp_path, rewrites, max_calls=None, steps=2):
    config = EvolutionConfig(hermes_agent_path=tmp_path)
    validator = ConstraintValidator(config)
    budget = LLMBudget(max_calls=max_calls)
    model = ScriptedModel(rewrites)

    def client(role):
        return LLMClient("scripted", budget, role=role, transport=model)

    def gate(body):
        results = validator.validate_all(reassemble_skill(FRONTMATTER, body), "skill",
                                         baseline_text=reassemble_skill(FRONTMATTER, BASELINE))
        return [r.constraint_name for r in results if not r.passed]

    optimizer = TextGradOptimizer(
        skill_name="demo", forward=client("forward"), critic=client("critique"),
        optimizer=client("rewrite"), judge=SkillJudge(client("judge")), gate=gate,
        max_chars=config.max_skill_size, max_growth=config.max_prompt_growth,
        log_dir=tmp_path / "logs", settings=TextGradSettings(steps=steps, batch_size=2),
    )
    optimizer.model = model
    return optimizer


TRAIN = [EvalExample(task_input=f"task {i}", expected_behavior="cites sources") for i in range(4)]
VAL = [EvalExample(task_input="val task", expected_behavior="cites sources")]


def test_accepted_rewrite_changes_the_skill_and_raises_val_score(tmp_path):
    result = _optimizer(tmp_path, [IMPROVED, IMPROVED + "\n"]).optimize(BASELINE, TRAIN, VAL)

    assert result.evolved_body == IMPROVED
    assert result.best_val_score > result.baseline_val_score
    assert result.history[0].accepted
    assert result.budget["llm_calls"] > 0 and result.budget["prompt_tokens"] > 0


def test_collapsed_rewrite_is_rejected_by_the_gate_and_reverted(tmp_path):
    result = _optimizer(tmp_path, [COLLAPSED, COLLAPSED]).optimize(BASELINE, TRAIN, VAL)

    assert result.evolved_body == BASELINE
    assert all("content_retention" in h.reason for h in result.history)


def test_budget_exhaustion_returns_best_so_far(tmp_path):
    # Baseline val (2 calls) + step 1 (2 fwd, 2 loss, 4 critiques, 1 rewrite, 2 val) = 13 fits; step 2 does not.
    result = _optimizer(tmp_path, [IMPROVED, IMPROVED], max_calls=20, steps=10).optimize(BASELINE, TRAIN, VAL)

    assert result.stopped_reason == "budget_exhausted"
    assert result.evolved_body == IMPROVED
    assert result.budget["llm_calls"] == 20


def test_rewriter_is_shown_the_whole_skill_not_a_truncated_span(tmp_path):
    long_body = BASELINE.replace("2. Answer it.", "2. Answer it. " + " ".join(f"word{i}" for i in range(60)))
    optimizer = _optimizer(tmp_path, [long_body], steps=1)
    optimizer.optimize(long_body, TRAIN, VAL)

    variable_span = optimizer.model.rewrite_prompts[0].split("<VARIABLE>")[1].split("</VARIABLE>")[0]
    assert variable_span.strip() == long_body


# --- Section-by-section mode ---------------------------------------------------

from evolution.core.optimizers.textgrad_backend import (  # noqa: E402
    SECTION_MODE_THRESHOLD_CHARS, join_sections, resolve_mode, split_sections,
)

PROCEDURE = "## Procedure\n1. Read the request.\n2. Answer it."
IMPROVED_PROCEDURE = PROCEDURE.replace("2. Answer it.", "2. Answer; Cite the file.")


def test_split_sections_keeps_preamble_and_ignores_headings_in_code_fences():
    body = "# T\nintro\n\n## A\na\n```\n## not a heading\n```\n\n## B\nb"
    assert split_sections(body) == ["# T\nintro", "## A\na\n```\n## not a heading\n```", "## B\nb"]
    assert join_sections(split_sections(BASELINE)) == BASELINE


def test_auto_mode_switches_to_sections_only_for_long_bodies():
    assert resolve_mode("auto", BASELINE) == "whole"
    long_body = BASELINE + "\n\n## Notes\n" + "x" * SECTION_MODE_THRESHOLD_CHARS
    assert resolve_mode("auto", long_body) == "sections"
    assert resolve_mode("sections", "# One section only") == "whole"
    with pytest.raises(ValueError):
        resolve_mode("paragraphs", BASELINE)


def _section_optimizer(tmp_path, rewrites, steps):
    optimizer = _optimizer(tmp_path, rewrites, steps=steps)
    optimizer.settings = TextGradSettings(steps=steps, batch_size=2, mode="sections")
    return optimizer


def test_sections_mode_rewrites_one_section_per_step_and_keeps_the_rest(tmp_path):
    # Step 1 targets the preamble (returned unchanged), step 2 the Procedure section.
    optimizer = _section_optimizer(tmp_path, ["# Demo", IMPROVED_PROCEDURE], steps=2)
    result = optimizer.optimize(BASELINE, TRAIN, VAL)

    assert result.mode == "sections"
    assert "no change" in result.history[0].reason and not result.history[0].accepted
    assert result.history[1].accepted and "Procedure" in result.history[1].reason
    assert result.evolved_body == IMPROVED
    assert result.best_val_score > result.baseline_val_score

    # The rewriter saw only the section it was rewriting.
    span = optimizer.model.rewrite_prompts[1].split("<VARIABLE>")[1].split("</VARIABLE>")[0]
    assert span.strip() == PROCEDURE
    assert "## Pitfalls" not in span


def test_sections_mode_reverts_a_section_that_fails_the_gate(tmp_path):
    # Dropping the Procedure heading fails the whole-file gate.
    optimizer = _section_optimizer(tmp_path, ["# Demo", "Answer; Cite the file."], steps=2)
    result = optimizer.optimize(BASELINE, TRAIN, VAL)

    assert result.evolved_body == BASELINE
    assert "gate failed" in result.history[1].reason
    assert not any(h.accepted for h in result.history)
