"""GEPA / MIPROv2 backends, driven by scripted models (no network)."""

import json

import pytest
from dspy.clients.engines.dummy_engine import AsyncDummyEngine, DummyEngine
from dspy.lm15 import Message, Response, TextPart, Usage
from dspy.utils import DummyLM

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.core.dataset_builder import EvalExample
from evolution.core.judge import SkillJudge
from evolution.core.llm import LLMBudget, LLMClient
from evolution.core.optimizers import dspy_backend
from evolution.core.optimizers.base import SkillOptimizer
from evolution.core.optimizers.dspy_backend import DSPyOptimizer, SkillAgent, iteration_reserve
from evolution.skills.skill_module import reassemble_skill

FRONTMATTER = "name: demo\ndescription: A demo skill"
BASELINE = """# Demo

## Procedure
1. Read the request.
2. Answer it.

## Pitfalls
- Never run destructive commands without asking."""

IMPROVED = BASELINE.replace("2. Answer it.", "2. Answer; Cite the file.")
COLLAPSED = "# Demo\n\nAnswer the request. Cite the file."
REFLECTION_MARKER = "current_instruction"


class _ScriptedEngine(DummyEngine):
    def _complete_messages(self, messages):
        text = self.owner.script(messages)
        return Response(id=None, model=self.owner.model, message=Message.assistant([TextPart(text)]),
                        finish_reason="stop", usage=Usage(input_tokens=7, output_tokens=3, total_tokens=10))


class ScriptedLM(DummyLM):
    """A DSPy LM whose reply is computed from the prompt."""

    def __init__(self, model, script):
        super().__init__([])
        self.model = model
        self.script_fn = script
        self._engine_spec = _ScriptedEngine(self)
        self._async_engine_spec = AsyncDummyEngine(self._engine_spec)

    def script(self, messages):
        return self.script_fn(self, messages)


def agent_script(lm, messages):
    """The agent cites the file only when its instructions tell it to."""
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    reply = "I read the request and cited the file." if "Cite the file" in system else "Here is my answer."
    return lm._format_answer_fields({"response": reply})


def reflection_script(rewrites):
    seen = []

    def script(lm, messages):
        prompt = messages[-1]["content"]
        assert REFLECTION_MARKER in prompt
        seen.append(prompt)
        return lm._format_answer_fields({"new_instruction": rewrites.pop(0) if rewrites else BASELINE})

    script.seen = seen
    return script


def judge_transport(model, messages, temperature, max_tokens):
    user = messages[-1]["content"]
    score = 0.9 if "cited the file" in user else 0.4
    feedback = "ok" if score > 0.5 else "The response does not cite where its answer came from."
    return {"choices": [{"message": {"content": json.dumps(
        {"correctness": score, "procedure_following": score, "conciseness": score, "feedback": feedback})}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4}}


def gate(body):
    validator = ConstraintValidator(EvolutionConfig(hermes_agent_path=None))
    results = validator.validate_all(reassemble_skill(FRONTMATTER, body), "skill",
                                     baseline_text=reassemble_skill(FRONTMATTER, BASELINE))
    return [r.constraint_name for r in results if not r.passed]


TRAIN = [EvalExample(task_input=f"task {i}", expected_behavior="cites sources") for i in range(4)]
VAL = [EvalExample(task_input=f"val task {i}", expected_behavior="cites sources") for i in range(2)]


def _optimizer(name, rewrites, max_calls=None, iterations=3):
    budget = LLMBudget(max_calls=max_calls)
    reflection = reflection_script(list(rewrites))
    optimizer = DSPyOptimizer(
        name=name,
        forward_lm=ScriptedLM("scripted-forward", agent_script),
        reflection_lm=ScriptedLM("scripted-reflection", reflection),
        judge=SkillJudge(LLMClient("scripted-judge", budget, role="judge", transport=judge_transport)),
        budget=budget, gate=gate, iterations=iterations, minibatch_size=2,
    )
    optimizer.reflection = reflection
    return optimizer


def test_skill_body_is_the_predictor_instructions_not_an_input():
    agent = SkillAgent(BASELINE)
    assert agent.agent.signature.instructions == BASELINE
    assert list(agent.agent.signature.input_fields) == ["task_input"]
    assert [name for name, _ in agent.named_predictors()] == [dspy_backend.PREDICTOR_NAME]


def test_backend_satisfies_the_optimizer_interface():
    assert isinstance(_optimizer("gepa", []), SkillOptimizer)


def test_gepa_rewrites_the_skill_and_counts_every_call():
    optimizer = _optimizer("gepa", [IMPROVED], max_calls=200)
    result = optimizer.optimize(BASELINE, TRAIN, VAL)

    assert result.evolved_body == IMPROVED
    assert result.best_val_score > result.baseline_val_score
    assert any(h.accepted for h in result.history)
    assert BASELINE in optimizer.reflection.seen[0]  # the reflection model saw the current skill
    calls = result.budget["calls_by_role"]
    assert calls["forward"] > 0 and calls["judge"] > 0 and calls["reflection"] >= 1
    assert result.budget["llm_calls"] == sum(calls.values()) <= 200
    assert result.budget["tokens_by_role"]["judge"]["prompt_tokens"] > 0


def test_gepa_candidate_that_fails_the_gate_is_not_returned():
    result = _optimizer("gepa", [COLLAPSED, COLLAPSED, COLLAPSED], max_calls=200).optimize(BASELINE, TRAIN, VAL)

    assert result.evolved_body == BASELINE
    assert result.best_val_score == result.baseline_val_score
    assert any("content_retention" in h.reason for h in result.history)


def test_gepa_stops_before_the_budget_runs_out():
    reserve = iteration_reserve(2, len(VAL))
    max_calls = 2 * len(VAL) + reserve + 5  # baseline val eval + about one iteration
    result = _optimizer("gepa", [IMPROVED] * 5, max_calls=max_calls, iterations=50).optimize(BASELINE, TRAIN, VAL)

    assert result.budget["llm_calls"] <= max_calls
    assert result.stopped_reason in ("budget_reserve_reached", "budget_exhausted")


def test_miprov2_result_goes_through_the_same_gate_and_scoring(monkeypatch):
    class FakeMIPRO:
        def __init__(self, **kwargs):
            assert kwargs["max_bootstrapped_demos"] == 0 and kwargs["max_labeled_demos"] == 0

        def compile(self, student, trainset, valset):
            program = student.deepcopy()
            program.agent.signature = program.agent.signature.with_instructions(IMPROVED)
            return program

    monkeypatch.setattr(dspy_backend.dspy, "MIPROv2", FakeMIPRO)
    result = _optimizer("miprov2", []).optimize(BASELINE, TRAIN, VAL)

    assert result.evolved_body == IMPROVED
    assert result.best_val_score == pytest.approx(0.9)
    assert result.baseline_val_score == pytest.approx(0.4)


def test_unknown_backend_name_is_rejected():
    with pytest.raises(ValueError):
        _optimizer("bogus", [])
