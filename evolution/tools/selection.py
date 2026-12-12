"""Tool selection as an evaluation task.

The agent sees every tool description at once (one ``##`` section per tool,
with its parameters as a fixed line), gets a user request, and answers with
the tool it would call:

    {"tool": "read_file", "arguments": {"path": "notes.txt"}}

Scoring is exact, not an LLM opinion: the right tool scores 0.7, the
expected argument names add up to 0.3, an argument the tool doesn't have
costs 0.1, a wrong tool scores 0. The feedback names both tools, which is
what a reflective optimizer needs to know which description to change.

An example's rubric is two lines, so golden files stay readable:

    Correct tool: read_file
    Expected arguments: path
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from evolution.core.dataset_builder import EvalDataset, EvalExample
from evolution.core.fitness import FitnessScore
from evolution.core.llm import LLMClient
from evolution.core.text_bundle import TextSlot, fixed_line
from evolution.tools.tool_catalog import ToolSpec

NO_TOOL = "none"

TASK_FRAME = """User request:
{request}

Pick the one tool from your instructions that should handle this request first, or "none" if no tool fits.
Reply with only a JSON object: {{"tool": "<tool name>", "arguments": {{"<parameter>": <value>}}}}"""

ROLE_DESCRIPTION = (
    "Tool catalog an AI agent reads to decide which tool to call: one '## <tool name>' section per tool, "
    "a fixed parameters line, then the tool's description. It is the agent's system prompt."
)

REWRITE_RULES = (
    "Keep every '## ' heading and every line containing '(fixed):' exactly as it is, in the same order.",
    "Only rewrite description text; make each description say plainly when to use the tool and when not to.",
    "Do not mention tool or parameter names that are not in the catalog.",
)

_FRAME_SPLIT = re.compile(r"^User request:\n(.*?)\n\nPick the one tool", re.DOTALL)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_RUBRIC_TOOL = re.compile(r"^Correct tool:\s*(\S+)\s*$", re.MULTILINE)
_RUBRIC_ARGS = re.compile(r"^Expected arguments:\s*(.*)$", re.MULTILINE)


def frame(request: str) -> str:
    return TASK_FRAME.format(request=request.strip())


def unframe(task: str) -> str:
    m = _FRAME_SPLIT.match(task)
    return m.group(1) if m else task


def rubric(tool: str, arguments: list[str]) -> str:
    return f"Correct tool: {tool}\nExpected arguments: {', '.join(arguments) or 'none'}"


def parse_rubric(text: str) -> tuple[str, list[str]]:
    tool = _RUBRIC_TOOL.search(text or "")
    if not tool:
        raise ValueError(f"rubric has no 'Correct tool:' line: {text[:80]!r}")
    args_match = _RUBRIC_ARGS.search(text)
    args = []
    if args_match and args_match.group(1).strip().lower() != "none":
        args = [a.strip() for a in args_match.group(1).split(",") if a.strip()]
    return tool.group(1), args


def parse_choice(reply: str) -> Optional[tuple[str, dict]]:
    """The tool and arguments in the agent's reply, or None when there is no usable JSON."""
    text = (reply or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    match = _JSON_OBJECT.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("tool"), str):
        return None
    args = data.get("arguments")
    return data["tool"].strip(), args if isinstance(args, dict) else {}


# ── Slots ──────────────────────────────────────────────────────────────────

def tool_slots(tools: list[ToolSpec], max_chars: int) -> list[TextSlot]:
    return [TextSlot(key=t.name, text=t.description, max_chars=max_chars,
                     fixed_lines=[fixed_line("Parameters", t.params_line())], kind="tool_description",
                     meta={"file": t.file, "line": t.site.lineno if t.site else None})
            for t in tools]


def allowed_identifiers(tools: list[ToolSpec]) -> set[str]:
    """Names a rewritten description may mention without being 'invented': tools and parameters."""
    names = {t.name for t in tools}
    for t in tools:
        names.update(p.name for p in t.params)
    return names


# ── Judge ──────────────────────────────────────────────────────────────────

@dataclass
class SelectionJudge:
    """Exact-match scorer with the judge interface the optimizer backends use."""

    tools: dict[str, ToolSpec]
    baseline_chars: int = 0
    length_weight: float = 0.1  # score lost per 100% growth of the whole catalog

    def verdict(self, rubric_text: str, output: str) -> tuple[bool, float, str]:
        """(right tool?, score, feedback) before any length penalty."""
        want, want_args = parse_rubric(rubric_text)
        choice = parse_choice(output)
        if choice is None:
            return False, 0.0, ('The reply was not a JSON object with a "tool" field. '
                                f"Expected tool: {want}.")
        got, args = choice
        if got != want:
            if got != NO_TOOL and got not in self.tools:
                return False, 0.0, f'Named "{got}", which is not a tool. Expected {want}.'
            if want == NO_TOOL:
                return False, 0.0, (f"Picked {got} for a request no tool handles; "
                                    f"the {got} description may claim more than it does.")
            return False, 0.0, (f"Picked {got}, but the request needed {want}. The {want} description should "
                                f"make clear it covers requests like this; the {got} description may "
                                "overlap with it.")
        if want == NO_TOOL:
            return True, 1.0, "Correctly used no tool."
        given = set(args)
        recall = len(given & set(want_args)) / len(want_args) if want_args else 1.0
        known = {p.name for p in self.tools[want].params} if want in self.tools else given
        invented = sorted(given - known)
        score = max(0.0, 0.7 + 0.3 * recall - 0.1 * len(invented))
        notes = [f"Correct tool ({want})."]
        missing = sorted(set(want_args) - given)
        if missing:
            notes.append(f"Missing argument(s): {', '.join(missing)}.")
        if invented:
            notes.append(f"Invented argument(s) {want} does not have: {', '.join(invented)}.")
        return True, score, " ".join(notes)

    def score(self, task: str, rubric_text: str, output: str, instructions: str) -> FitnessScore:
        _, value, feedback = self.verdict(rubric_text, output)
        if self.baseline_chars and instructions and self.length_weight:
            growth = max(0.0, len(instructions) / self.baseline_chars - 1)
            if growth:
                value = max(0.0, value - self.length_weight * growth)
                feedback += f" The tool catalog is {growth:.0%} longer than the original."
        # composite == correctness here; the other two fields keep FitnessScore's weights meaningful
        return FitnessScore(correctness=value, procedure_following=value, conciseness=value, feedback=feedback)


# ── Datasets ───────────────────────────────────────────────────────────────

def example(request: str, tool: str, arguments: list[str], source: str = "golden",
            difficulty: str = "medium") -> EvalExample:
    return EvalExample(task_input=frame(request), expected_behavior=rubric(tool, arguments),
                       difficulty=difficulty, category=tool, source=source)


def load_golden(path: Path) -> list[EvalExample]:
    """JSONL lines ``{"request": ..., "tool": ..., "arguments": [...]}``."""
    out = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            out.append(example(row["request"], row["tool"], list(row.get("arguments") or []),
                               source=row.get("source", "golden"), difficulty=row.get("difficulty", "medium")))
        except KeyError as e:
            raise ValueError(f"{path}:{n}: missing field {e}") from e
    return out


def stratified_split(examples: list[EvalExample], seed: int = 0,
                     ratios: tuple[float, float] = (0.5, 0.25)) -> EvalDataset:
    """Split per tool, so every tool with three or more examples is in train, val and holdout."""
    by_tool: dict[str, list[EvalExample]] = defaultdict(list)
    for ex in examples:
        by_tool[ex.category].append(ex)
    rng = random.Random(seed)
    data = EvalDataset()
    for tool in sorted(by_tool):
        group = by_tool[tool][:]
        rng.shuffle(group)
        n = len(group)
        if n >= 3:
            n_train = max(1, round(n * ratios[0]))
            n_val = max(1, round(n * ratios[1]))
            if n_train + n_val >= n:
                n_train = n - 2
                n_val = 1
        else:
            n_train, n_val = n, 0
        data.train += group[:n_train]
        data.val += group[n_train:n_train + n_val]
        data.holdout += group[n_train + n_val:]
    for split in (data.train, data.val, data.holdout):
        rng.shuffle(split)
    return data


GENERATE_SYSTEM = """You write realistic requests that users send to a coding and computer-use agent.
Reply with only a JSON array of objects:
{"request": "<what the user types>", "arguments": ["<parameter names the call would need>"]}"""

GENERATE_PROMPT = """The agent has these tools:
{catalog}

Write {n} different requests that should be handled first by the tool "{tool}". Make some of them easy
to confuse with other tools in the list, and vary the wording, length and detail. Use only parameter
names that {tool} has: {params}."""


def generate_examples(tools: list[ToolSpec], client: LLMClient, per_tool: int = 6) -> list[EvalExample]:
    """Synthetic requests per tool from one model call each. Malformed replies are skipped."""
    catalog = "\n".join(f"- {t.name}: {t.description[:200]}" for t in tools)
    out = []
    for tool in tools:
        params = ", ".join(p.name for p in tool.params) or "none"
        reply = client.complete(GENERATE_PROMPT.format(catalog=catalog, n=per_tool, tool=tool.name, params=params),
                                system_prompt=GENERATE_SYSTEM)
        match = re.search(r"\[.*\]", reply or "", re.DOTALL)
        try:
            rows = json.loads(match.group()) if match else []
        except json.JSONDecodeError:
            rows = []
        known = {p.name for p in tool.params}
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and str(row.get("request", "")).strip():
                args = [a for a in row.get("arguments") or [] if isinstance(a, str) and a in known]
                out.append(example(row["request"], tool.name, args, source="synthetic"))
    return out


def save_examples(examples: list[EvalExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            tool, args = parse_rubric(ex.expected_behavior)
            f.write(json.dumps({"request": unframe(ex.task_input), "tool": tool, "arguments": args,
                                "source": ex.source, "difficulty": ex.difficulty}) + "\n")


# ── Holdout ────────────────────────────────────────────────────────────────

@dataclass
class SelectionReport:
    scores: list[float]
    correct: list[bool]
    per_tool: dict[str, tuple[int, int]]  # tool -> (correct, total)

    @property
    def accuracy(self) -> float:
        return sum(self.correct) / max(1, len(self.correct))

    @property
    def mean_score(self) -> float:
        return sum(self.scores) / max(1, len(self.scores))

    def to_dict(self) -> dict:
        return {"accuracy": self.accuracy, "mean_score": self.mean_score,
                "per_tool": {k: {"correct": c, "total": n} for k, (c, n) in sorted(self.per_tool.items())}}


def evaluate(body: str, examples: list[EvalExample], forward: LLMClient, judge: SelectionJudge) -> SelectionReport:
    scores, correct = [], []
    per_tool: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ex in examples:
        reply = forward.complete(ex.task_input, system_prompt=body)
        right, value, _ = judge.verdict(ex.expected_behavior, reply)
        scores.append(value)
        correct.append(right)
        tally = per_tool[ex.category]
        tally[0] += int(right)
        tally[1] += 1
    return SelectionReport(scores, correct, {k: (v[0], v[1]) for k, v in per_tool.items()})


def tool_regressions(baseline: SelectionReport, evolved: SelectionReport, max_drop: float = 0.0) -> list[str]:
    """Tools whose holdout accuracy fell by more than ``max_drop`` (a fraction) after evolution."""
    out = []
    for tool, (b_ok, n) in sorted(baseline.per_tool.items()):
        e_ok, _ = evolved.per_tool.get(tool, (0, n))
        drop = (b_ok - e_ok) / n
        if drop > max_drop + 1e-9:
            out.append(f"{tool}: {b_ok}/{n} -> {e_ok}/{n}")
    return out
