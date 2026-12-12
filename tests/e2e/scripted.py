"""Scripted models for offline end-to-end runs against ``fake_llm_server``.

``ScriptedWorld`` answers every role a pipeline uses, recognised from the
prompt alone: the agent (plain chat or DSPy's chat format), GEPA's
reflection, MIPROv2's instruction proposer and helpers, TextGrad's critic
and rewriter, and the rubric judge. A test supplies two functions:

- ``agent(instructions, task) -> str``: what the agent replies given its system prompt
- ``improve(text) -> str``: how every optimizer rewrites the text it is shown

and optionally ``judge(task, rubric, output) -> float`` for LLM-judged phases.
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Callable, Optional

from tests.fake_llm_server import last_user, system_of

_FIELD_BLOCK = re.compile(r"\[\[ ## (\w+) ## \]\]\n(.*?)(?=\n\[\[ ## \w+ ## \]\]|\Z)", re.DOTALL)


def dspy_output_fields(system: str) -> list[str]:
    if "Your output fields are:" not in system:
        return []
    section = system.split("Your output fields are:", 1)[1]
    section = re.split(r"All interactions|Output format|In adhering", section, maxsplit=1)[0]
    return re.findall(r"^\d+\. `(\w+)`", section, re.MULTILINE)


def dspy_format(system: str, user: str = "") -> str:
    """Which reply format the DSPy adapter asked for: "json", "chat" ([[ ## field ## ]]) or "xml"."""
    if "will be a JSON object" in system or "Respond with a JSON object" in user:
        return "json"
    if "[[ ## completed ## ]]" in system:
        return "chat"
    return "xml"


def dspy_objective(system: str) -> str:
    if "your objective is:" not in system:
        return ""
    return textwrap.dedent(system.split("your objective is:", 1)[1]).strip()


_XML_BLOCK = re.compile(r"<(\w+)>\n?(.*?)\n?</\1>", re.DOTALL)


def dspy_inputs(user: str) -> dict[str, str]:
    found = {name: value.strip() for name, value in _FIELD_BLOCK.findall(user or "")}
    if not found:
        found = {name: value.strip() for name, value in _XML_BLOCK.findall(user or "")}
    return found


def dspy_reply(fields: dict[str, str], fmt: str = "chat") -> str:
    if fmt == "json":
        return json.dumps(fields)
    if fmt == "xml":
        return "\n".join(f"<{k}>\n{v}\n</{k}>" for k, v in fields.items())
    return "\n\n".join(f"[[ ## {k} ## ]]\n{v}" for k, v in fields.items()) + "\n\n[[ ## completed ## ]]"


def between(text: str, start: str, end: str) -> Optional[str]:
    if start not in text:
        return None
    rest = text.split(start, 1)[1]
    return rest.split(end, 1)[0] if end in rest else None


@dataclass
class ScriptedWorld:
    agent: Callable[[str, str], str]
    improve: Callable[[str], str]
    judge: Optional[Callable[[str, str, str], float]] = None
    calls: dict = field(default_factory=dict)

    def _count(self, role: str) -> None:
        self.calls[role] = self.calls.get(role, 0) + 1

    def __call__(self, messages: list[dict], model: str) -> str:
        system, user = system_of(messages), last_user(messages)

        if "I provided an assistant with the following instructions" in user:
            self._count("gepa_reflection")
            current = between(user, "```\n", "\n```") or ""
            return "```\n" + self.improve(current) + "\n```"

        if "<IMPROVED_VARIABLE>" in system or "<IMPROVED_VARIABLE>" in user:
            self._count("textgrad_rewrite")
            current = between(user, "<VARIABLE>", "</VARIABLE>") or ""
            return f"<IMPROVED_VARIABLE>{self.improve(current.strip())}</IMPROVED_VARIABLE>"

        outputs = dspy_output_fields(system)
        if outputs:
            inputs = dspy_inputs(user)
            fmt = dspy_format(system, user)
            proposal = next((f for f in ("proposed_instruction", "new_instruction") if f in outputs), None)
            if proposal:
                self._count("gepa_reflection" if proposal == "new_instruction" else "mipro_proposal")
                base = (inputs.get("current_instruction") or inputs.get("basic_instruction")
                        or dspy_objective(system))
                return dspy_reply({name: self.improve(base) if name == proposal else "ok"
                                   for name in outputs}, fmt)
            if outputs == ["response"] or "response" in outputs:
                self._count("agent")
                reply = self.agent(dspy_objective(system), inputs.get("task_input", ""))
                return dspy_reply({name: reply if name == "response" else "ok" for name in outputs}, fmt)
            self._count("dspy_helper")
            return dspy_reply({name: "ok" for name in outputs}, fmt)

        if system.startswith("You grade"):
            self._count("judge")
            task = between(user, "<TASK>\n", "\n</TASK>") or ""
            rubric = between(user, "<RUBRIC>\n", "\n</RUBRIC>") or ""
            output = between(user, "<AGENT_RESPONSE>\n", "\n</AGENT_RESPONSE>") or ""
            score = self.judge(task, rubric, output) if self.judge else 0.5
            return json.dumps({"correctness": score, "procedure_following": score, "conciseness": score,
                               "feedback": "Scripted feedback."})

        if "optimization system" in system or system.startswith("You evaluate"):
            self._count("textgrad_critic")
            return "The response misses what the rubric asks for; the instructions should cover it."

        self._count("agent")
        return self.agent(system, user)
