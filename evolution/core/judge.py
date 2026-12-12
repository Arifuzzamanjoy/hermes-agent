"""Rubric judge shared by optimizer backends and holdout scoring.

Same dimensions and weights as ``fitness.LLMJudge`` (correctness,
procedure_following, conciseness -> ``FitnessScore.composite``), but it
calls the model through a budgeted ``LLMClient`` so every judge call is
counted, and it returns the textual feedback alongside the score.
"""

import json
import re
from dataclasses import dataclass

from evolution.core.fitness import FitnessScore, _parse_score
from evolution.core.llm import LLMClient

JUDGE_SYSTEM_PROMPT = """You grade an AI agent's response against a rubric.

Score three dimensions from 0.0 to 1.0:
- correctness: did the response correctly address the task?
- procedure_following: did it follow the approach the rubric expects?
- conciseness: appropriately concise without omitting important information?

Then give specific, actionable feedback: what is missing or wrong, and which
part of the agent's instructions most likely caused it.

Reply with one JSON object and nothing else:
{"correctness": <float>, "procedure_following": <float>, "conciseness": <float>, "feedback": "<text>"}"""

JUDGE_PROMPT = """<TASK>
{task}
</TASK>

<RUBRIC>
{rubric}
</RUBRIC>

<AGENT_INSTRUCTIONS>
{skill}
</AGENT_INSTRUCTIONS>

<AGENT_RESPONSE>
{output}
</AGENT_RESPONSE>"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_judge_reply(reply: str) -> FitnessScore:
    """Parse the judge's JSON reply; an unparseable reply scores 0 with the raw text as feedback."""
    match = _JSON_OBJECT.search(reply or "")
    if not match:
        return FitnessScore(feedback=f"Unparseable judge reply: {reply[:500]}")
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return FitnessScore(feedback=f"Unparseable judge reply: {reply[:500]}")
    return FitnessScore(
        correctness=_parse_score(data.get("correctness", 0.0)),
        procedure_following=_parse_score(data.get("procedure_following", 0.0)),
        conciseness=_parse_score(data.get("conciseness", 0.0)),
        feedback=str(data.get("feedback", "")),
    )


@dataclass
class SkillJudge:
    client: LLMClient

    def score(self, task: str, rubric: str, output: str, skill: str) -> FitnessScore:
        if not output.strip():
            return FitnessScore(feedback="The agent returned an empty response.")
        reply = self.client.complete(
            JUDGE_PROMPT.format(task=task, rubric=rubric, skill=skill, output=output),
            system_prompt=JUDGE_SYSTEM_PROMPT,
            max_tokens=1024,
        )
        return parse_judge_reply(reply)
