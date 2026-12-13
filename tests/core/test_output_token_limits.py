import pytest

from evolution.core.backends import RunSettings, build_text_optimizer
from evolution.core.llm import OUTPUT_LIMIT_ENV, LLMBudget, LLMClient, cap_output_tokens, max_output_tokens


@pytest.fixture(autouse=True)
def no_env_limits(monkeypatch):
    monkeypatch.delenv(OUTPUT_LIMIT_ENV, raising=False)


def test_known_models_have_a_ceiling_and_others_do_not():
    assert max_output_tokens("cohere_chat/command-a-03-2025") == 8192
    assert max_output_tokens("openai/command-r7b-12-2024") == 4000
    assert max_output_tokens("openai/gpt-4.1") is None
    assert cap_output_tokens("cohere_chat/command-a-03-2025", 20000) == 8192
    assert cap_output_tokens("cohere_chat/command-a-03-2025", 1024) == 1024
    assert cap_output_tokens("openai/gpt-4.1", 20000) == 20000
    assert cap_output_tokens("cohere_chat/command-a-03-2025", None) is None


def test_environment_sets_a_global_or_per_provider_ceiling(monkeypatch):
    monkeypatch.setenv(OUTPUT_LIMIT_ENV, "3000")
    assert max_output_tokens("openai/gpt-4.1") == 3000
    monkeypatch.setenv(OUTPUT_LIMIT_ENV, "aion=16000, COHERE=6000")
    assert max_output_tokens("aion/aion-labs/aion-3.0") == 16000
    assert max_output_tokens("cohere_chat/command-a-03-2025") == 6000  # env overrides the built-in 8192
    assert max_output_tokens("openai/gpt-4.1") is None
    monkeypatch.setenv(OUTPUT_LIMIT_ENV, "cohere")
    with pytest.raises(ValueError, match=OUTPUT_LIMIT_ENV):
        max_output_tokens("cohere_chat/command-a-03-2025")


def test_llm_client_never_asks_for_more_than_the_ceiling():
    sent = {}

    def transport(**kwargs):
        sent.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    client = LLMClient("cohere_chat/command-a-03-2025", LLMBudget(), role="rewrite", max_tokens=30000,
                       transport=transport)
    assert client.complete("hi") == "ok"
    assert sent["max_tokens"] == 8192


def test_gepa_reflection_model_is_capped_for_a_large_body(tmp_path):
    settings = RunSettings(optimizer="gepa", optimizer_model="cohere_chat/command-a-03-2025",
                           eval_model="cohere_chat/command-r7b-12-2024")
    opt = build_text_optimizer(settings, target_name="big", body="x" * 60000, judge=None, gate=lambda t: [],
                               budget=LLMBudget(10), max_chars=80000, max_growth=0.2, log_dir=tmp_path)
    assert opt.reflection_lm.kwargs["max_tokens"] == 8192
    assert opt.forward_lm.kwargs["max_tokens"] == 4000
