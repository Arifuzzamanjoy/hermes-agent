"""Budgeted LLM client shared by optimizer backends and the judge.

Every call goes through ``LLMClient.complete`` so a run can be compared
against another on the same number of LLM calls, and so token usage is
reported instead of guessed. Transport is LiteLLM (already a DSPy
dependency), which means model strings, ``OPENAI_API_BASE`` and provider
keys behave exactly as they do for ``dspy.LM`` in the GEPA path.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional


class BudgetExhausted(RuntimeError):
    """Raised when a call would exceed the run's LLM-call budget."""


@dataclass
class LLMBudget:
    """Counts calls and tokens; refuses calls past ``max_calls``.

    ``max_calls=None`` means unlimited (counting only).
    """

    max_calls: Optional[int] = None
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls_by_role: dict = field(default_factory=dict)

    @property
    def remaining(self) -> Optional[int]:
        if self.max_calls is None:
            return None
        return max(0, self.max_calls - self.calls)

    def reserve(self, role: str) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExhausted(f"LLM-call budget of {self.max_calls} spent")
        self.calls += 1
        self.calls_by_role[role] = self.calls_by_role.get(role, 0) + 1

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    def summary(self) -> dict:
        return {
            "llm_calls": self.calls,
            "max_llm_calls": self.max_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls_by_role": dict(self.calls_by_role),
        }


def _litellm_transport(**kwargs):
    import litellm

    return litellm.completion(**kwargs)


def _usage_tokens(response) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0
    get = usage.get if isinstance(usage, dict) else lambda k, d=0: getattr(usage, k, d)
    return int(get("prompt_tokens", 0) or 0), int(get("completion_tokens", 0) or 0)


def _message_text(response) -> str:
    choice = response["choices"][0] if isinstance(response, dict) else response.choices[0]
    message = choice["message"] if isinstance(choice, dict) else choice.message
    content = message["content"] if isinstance(message, dict) else message.content
    return content or ""


@dataclass
class LLMClient:
    """One model in one role (forward, critique, optimizer, judge).

    ``transport`` takes LiteLLM ``completion`` keyword arguments and returns
    an OpenAI-shaped response; the default calls LiteLLM.
    """

    model: str
    budget: LLMBudget
    role: str
    temperature: float = 0.0
    max_tokens: int = 4096
    transport: Callable = _litellm_transport

    def complete(self, prompt: str, system_prompt: Optional[str] = None,
                 max_tokens: Optional[int] = None) -> str:
        self.budget.reserve(self.role)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self.transport(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
        )
        self.budget.record_usage(*_usage_tokens(response))
        return _message_text(response)
