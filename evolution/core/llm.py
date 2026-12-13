"""Budgeted LLM client shared by optimizer backends and the judge.

Every call goes through ``LLMClient.complete`` so a run can be compared
against another on the same number of LLM calls, and so token usage is
reported instead of guessed. Transport is LiteLLM (already a DSPy
dependency), which means model strings, ``OPENAI_API_BASE`` and provider
keys behave exactly as they do for ``dspy.LM`` in the GEPA path.
"""

import os
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

# Largest completion some models accept; a request above it is rejected outright,
# not truncated. Matched as a case-insensitive substring of the model string.
KNOWN_OUTPUT_LIMITS: tuple[tuple[str, int], ...] = (
    ("command-a", 8192),
    ("command-r", 4000),
)
OUTPUT_LIMIT_ENV = "EVOLUTION_MAX_OUTPUT_TOKENS"


def _env_output_limits() -> list[tuple[str, int]]:
    """``EVOLUTION_MAX_OUTPUT_TOKENS``: one number for every model, or
    ``pattern=N`` pairs separated by commas (``cohere=8192,aion=16000``)."""
    raw = os.getenv(OUTPUT_LIMIT_ENV, "").strip()
    if not raw:
        return []
    if raw.isdigit():
        return [("", int(raw))]
    limits = []
    for part in raw.split(","):
        pattern, sep, value = part.partition("=")
        if not sep or not value.strip().isdigit() or not pattern.strip():
            raise ValueError(f"{OUTPUT_LIMIT_ENV}: expected a number or pattern=N pairs, got {part.strip()!r}")
        limits.append((pattern.strip().lower(), int(value)))
    return limits


def max_output_tokens(model: str) -> Optional[int]:
    """The completion-token ceiling for ``model``, or None when none is known.

    Patterns from ``EVOLUTION_MAX_OUTPUT_TOKENS`` take precedence over the
    built-in table; when several patterns match, the smallest limit wins.
    """
    name = (model or "").lower()
    for table in (_env_output_limits(), KNOWN_OUTPUT_LIMITS):
        hits = [limit for pattern, limit in table if pattern in name]
        if hits:
            return min(hits)
    return None


def cap_output_tokens(model: str, requested: Optional[int]) -> Optional[int]:
    """``requested`` lowered to the model's ceiling (None stays None: the provider default)."""
    limit = max_output_tokens(model)
    if requested is None or limit is None:
        return requested
    return min(requested, limit)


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
    tokens_by_role: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def remaining(self) -> Optional[int]:
        if self.max_calls is None:
            return None
        return max(0, self.max_calls - self.calls)

    def reserve(self, role: str) -> None:
        with self._lock:  # DSPy evaluates in threads
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExhausted(f"LLM-call budget of {self.max_calls} spent")
            self.calls += 1
            self.calls_by_role[role] = self.calls_by_role.get(role, 0) + 1

    def record_usage(self, prompt_tokens: int, completion_tokens: int, role: Optional[str] = None) -> None:
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            if role is not None:
                by_role = self.tokens_by_role.setdefault(role, {"prompt_tokens": 0, "completion_tokens": 0})
                by_role["prompt_tokens"] += prompt_tokens
                by_role["completion_tokens"] += completion_tokens

    def summary(self) -> dict:
        return {
            "llm_calls": self.calls,
            "max_llm_calls": self.max_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls_by_role": dict(self.calls_by_role),
            "tokens_by_role": {k: dict(v) for k, v in self.tokens_by_role.items()},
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
            max_tokens=cap_output_tokens(self.model, max_tokens or self.max_tokens),
        )
        self.budget.record_usage(*_usage_tokens(response), role=self.role)
        return _message_text(response)


def budgeted_dspy_lm(lm, budget: LLMBudget, role: str):
    """Make a DSPy LM instance draw every call from ``budget``.

    DSPy's own optimizers (GEPA, MIPROv2) call the LM directly, so the budget
    is enforced by reserving a call before each request. The instance's class
    is swapped for a subclass, which keeps it a real DSPy LM (adapters,
    ``dspy.context`` and deepcopies keep working). Tokens are collected with
    ``dspy.track_usage()`` and added with ``record_dspy_usage``.

    Build the LM with ``cache=False``: a cache hit costs nothing and returns
    the same text, which undercounts a run and makes repeats identical.
    """
    base = type(lm)

    class _BudgetedLM(base):
        def __call__(self, *args, **kwargs):
            budget.reserve(role)
            return super().__call__(*args, **kwargs)

        async def acall(self, *args, **kwargs):
            budget.reserve(role)
            return await super().acall(*args, **kwargs)

    _BudgetedLM.__name__ = _BudgetedLM.__qualname__ = f"Budgeted{base.__name__}"
    lm.__class__ = _BudgetedLM
    return lm


def record_dspy_usage(totals_by_model: dict, budget: LLMBudget, role_by_model: dict) -> None:
    """Add ``dspy.track_usage()`` totals to ``budget``, attributed to roles by model.

    DSPy reports usage per model string, so two roles on the same model are
    recorded under one combined role (``"forward+reflection"``); the cost is
    the same either way.
    """
    for model, usage in (totals_by_model or {}).items():
        usage = usage or {}
        budget.record_usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
                            role=role_by_model.get(model, model))
