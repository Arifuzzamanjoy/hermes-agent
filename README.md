# 🧬 Hermes Agent Self-Evolution

**Evolutionary self-improvement for [Hermes Agent](https://github.com/NousResearch/hermes-agent).**

Hermes Agent Self-Evolution uses DSPy + GEPA (Genetic-Pareto Prompt Evolution) to automatically evolve and optimize Hermes Agent's skills, tool descriptions, system prompts, and code — producing measurably better versions through reflective evolutionary search.

**No GPU training required.** Everything operates via API calls — mutating text, evaluating results, and selecting the best variants. ~$2-10 per optimization run.

## How It Works

```
Read current skill/prompt/tool ──► Generate eval dataset
                                        │
                                        ▼
                                   GEPA Optimizer ◄── Execution traces
                                        │                    ▲
                                        ▼                    │
                                   Candidate variants ──► Evaluate
                                        │
                                   Constraint gates (tests, size limits, benchmarks)
                                        │
                                        ▼
                                   Best variant ──► PR against hermes-agent
```

GEPA reads execution traces to understand *why* things fail (not just that they failed), then proposes targeted improvements. ICLR 2026 Oral, MIT licensed.

## Quick Start

```bash
# Install
git clone https://github.com/NousResearch/hermes-agent-self-evolution.git
cd hermes-agent-self-evolution
pip install -e ".[dev]"

# Point at your hermes-agent repo
export HERMES_AGENT_REPO=~/.hermes/hermes-agent

# Evolve a skill (synthetic eval data)
python -m evolution.skills.evolve_skill \
    --skill github-code-review \
    --max-llm-calls 300 \
    --eval-source synthetic

# Or use real session history from Claude Code, Copilot, and Hermes
python -m evolution.skills.evolve_skill \
    --skill github-code-review \
    --max-llm-calls 300 \
    --eval-source sessiondb
```

### Optimizer backends

`--optimizer` picks the backend. All three get the same dataset split, the
same `--max-llm-calls` budget, the same LLM judge and the same full-file
constraint gate, and the result is scored on the holdout split by that judge,
so their numbers compare.

| `--optimizer` | What it does | Extra install |
|---|---|---|
| `gepa` (default) | DSPy GEPA: the skill body is the agent's instructions; GEPA reflects on judge feedback for failed tasks and proposes new instructions | none |
| `miprov2` | DSPy MIPROv2, instructions only (no few-shot demos, which a SKILL.md can't hold) | `pip install -e ".[miprov2]"` (optuna) |
| `textgrad` | TextGrad: rubric critiques are backpropagated to the skill and TGD rewrites it | `pip install -e ".[textgrad]"` |

```bash
pip install -e ".[textgrad,miprov2]"

python -m evolution.skills.evolve_skill \
    --skill github-code-review \
    --optimizer textgrad \
    --iterations 5 --batch-size 3 --max-llm-calls 300 --seed 0 \
    --judge-model openai/gpt-4.1
```

How a TextGrad step works: the skill body is the agent's system prompt; for a
minibatch of training tasks the agent's responses are critiqued against each
task's rubric, the critiques are backpropagated to the skill, and TGD rewrites
it. A rewrite is kept only if the reassembled `SKILL.md` passes every
constraint (size, growth, content retention, frontmatter) and its LLM-judge
score on the val split beats the best so far; otherwise the skill reverts.
Long skills (over 8,000 characters with `--textgrad-mode auto`, the default,
or always with `--textgrad-mode sections`) are rewritten one `##` section per
step, so the rewriter only has to return that section and the rest stays
verbatim.

GEPA and MIPROv2 candidates go through the same gate: the best gate-passing
candidate that beats the baseline on val is returned, otherwise the baseline.
GEPA searches until the budget is nearly spent. MIPROv2 (`auto="light"`) runs
a fixed number of trials and needs its budget to cover all of them: in an
offline run on a 20/10/10 dataset it used about 190 calls, and if the budget
runs out first it returns the baseline, so keep `--max-llm-calls` at 300 or
more for it.

- **Models:** `--eval-model` runs the agent, `--optimizer-model` writes the
  critiques, reflections and rewrites, `--judge-model` (default: `--eval-model`)
  scores train feedback, val and holdout. Calls go through LiteLLM, so an
  OpenAI-compatible endpoint works with `OPENAI_API_BASE` / `OPENAI_API_KEY`
  and `openai/<model>` names.
- **OpenRouter:** set `OPENROUTER_API_KEY` and use `openrouter/<provider>/<model>`
  names, e.g. `--optimizer-model openrouter/openai/gpt-4.1 --eval-model openrouter/openai/gpt-4.1-mini`.
- **Output length:** some models reject a request whose `max_tokens` is above
  their ceiling (Cohere `command-a` allows 8,192, `command-r` 4,000), so every
  request is capped per model. Known ceilings are built in;
  `EVOLUTION_MAX_OUTPUT_TOKENS` sets your own, either one number for every model
  or `pattern=N` pairs matched against the model name, e.g.
  `EVOLUTION_MAX_OUTPUT_TOKENS="cohere=8192,aion=16000"`.
- **Budget:** every optimization-phase LLM call (agent, judge, critique,
  reflection, rewrite) counts toward `--max-llm-calls`; GEPA stops early enough
  to finish its last evaluation, and TextGrad returns the best skill so far
  when the budget is spent. Holdout scoring is counted separately. Calls and
  tokens per role land in `metrics.json`.
- **Dataset:** synthetic sets are 40 examples (20 train / 10 val / 10 holdout,
  `--eval-size` to change). The set is saved to `--dataset-path` (default
  `datasets/skills/<skill>/`) and reused by later runs, so every backend and
  seed is scored on the same examples; `--regenerate-dataset` replaces it.
- **Output:** `output/<skill>/<time>_<optimizer>_s<seed>/` (or `--output-dir`)
  holds `baseline_skill.md`, `evolved_skill.md`, `metrics.json` (holdout scores
  per example, budget, every candidate and why it was kept or rejected) and the
  backend's logs.
- **Reproducibility:** `--seed` fixes the dataset split and sampling.

### Comparing backends

`compare_optimizers` runs every backend × seed on several skills with one
budget and writes `report.md` and `results.json`:

```bash
echo '{"openrouter/openai/gpt-4.1": {"input": 2.0, "output": 8.0},
       "openrouter/openai/gpt-4.1-mini": {"input": 0.4, "output": 1.6}}' > prices.json   # your current prices

python -m evolution.skills.compare_optimizers \
    --skills github-code-review,arxiv,systematic-debugging \
    --optimizers gepa,miprov2,textgrad --seeds 0,1,2 --max-llm-calls 300 \
    --optimizer-model openrouter/openai/gpt-4.1 --eval-model openrouter/openai/gpt-4.1-mini \
    --prices prices.json
```

For each skill the dataset is built once and shared. The unchanged baseline is
scored on the holdout split twice to measure the judge's own noise, and each
evolved skill is compared with the baseline example by example: the report
gives the mean holdout change with a paired 95% bootstrap interval, whether it
beats the noise floor, size change, LLM calls, tokens, cost (only when
`--prices` covers every model; no prices are built in) and wall time, plus a
diff per run. A run that fails is recorded and the others carry on.

## What It Optimizes

| Phase | Target | Engine | Status |
|-------|--------|--------|--------|
| **Phase 1** | Skill files (SKILL.md) | DSPy + GEPA | ✅ Implemented |
| **Phase 2** | Tool descriptions | DSPy + GEPA | ✅ Implemented |
| **Phase 3** | System prompt sections | DSPy + GEPA | ✅ Implemented |
| **Phase 4** | Tool implementation code | Built-in evolutionary search (Darwinian Evolver optional) | ✅ Implemented |
| **Phase 5** | Continuous improvement loop | Automated pipeline | ✅ Implemented |

Every phase is covered by unit tests and by an end-to-end test that runs the
real optimizers against a local fake model server (`pytest tests/`, no API
key, no network). Phases 2 to 5 have not yet been run against a paid model;
the commands below are how to do that.

### Phase 2: tool descriptions

Reads every statically defined tool schema in hermes-agent (`tools/*.py`),
evolves only the `description` strings, and writes them back in place, so
comments, formatting and parameter schemas stay untouched. A scripted
selection task checks that the agent picks the right tool with the right
arguments.

```bash
python -m evolution.tools.evolve_tool_descriptions --hermes-repo ~/src/hermes-agent --dry-run   # list tools, no calls

python -m evolution.tools.evolve_tool_descriptions --hermes-repo ~/src/hermes-agent \
    --tools read_file,search_files,terminal --eval-source synthetic --per-tool 6 \
    --optimizer gepa --iterations 10 --max-llm-calls 300 \
    --optimizer-model openrouter/openai/gpt-4.1 --eval-model openrouter/openai/gpt-4.1-mini
```

Add `--eval-source golden --dataset-path my_cases.jsonl` (rows of
`{"request", "tool", "arguments"}`, see `examples/tools/`) to use your own
cases. Gates: each description stays under `--max-desc-chars` (default 500)
and grows at most `--max-growth` (20%), parameter names stay as they are, no
tool's own holdout accuracy may drop (`--max-tool-drop`), holdout accuracy may not fall, and the holdout
score must rise. The result is a patch in the output folder; `--apply` also writes
the working tree (never commits).

### Phase 3: system prompt sections

Evolves the literal sections of `agent/prompt_builder.py` (identity, guidance
blocks, platform hints) with the same three optimizers.

```bash
python -m evolution.prompts.evolve_prompt_sections --hermes-repo ~/src/hermes-agent --list

python -m evolution.prompts.evolve_prompt_sections --hermes-repo ~/src/hermes-agent \
    --sections TASK_COMPLETION_GUIDANCE,DEFAULT_AGENT_IDENTITY --eval-source synthetic \
    --optimizer gepa --iterations 10 --max-llm-calls 300 \
    --optimizer-model openrouter/openai/gpt-4.1 --eval-model openrouter/openai/gpt-4.1-mini \
    --test-command "python -m pytest -q tests/agent"
```

Gates: per-section growth ≤20% and total prompt growth ≤5% (prompt cache and
token cost), product names and tool names in the baseline must survive
(`--require SECTION=phrase` adds your own), no new identifiers that are not
real tools, no holdout category may drop by more than 5%, holdout score must
rise (`--require-significant` also demands a paired bootstrap win), and
`--test-command` must pass on a copy of the repo with the new text, after
first passing on the unchanged copy. A section whose checkout changed since
extraction is refused rather than overwritten.

### Phase 4: tool implementation code

Evolves the code of one tool file. Each candidate is a SEARCH/REPLACE edit
proposed from the failing cases of its parent and scored in a throwaway copy
of the repo by running the tool's own tests (guard tests: any failure makes it
non-viable) plus what you want improved: objective tests or a score command.

```bash
python -m evolution.code.evolve_tool_code --hermes-repo ~/src/hermes-agent \
    --tool todo_list --python ~/src/hermes-agent/.venv/bin/python --dry-run    # finds the file and its tests, checks the baseline

python -m evolution.code.evolve_tool_code --hermes-repo ~/src/hermes-agent \
    --tool todo_list --python ~/src/hermes-agent/.venv/bin/python \
    --objective-tests repro/test_todo_edge_cases.py \
    --iterations 6 --max-llm-calls 40 --optimizer-model openrouter/openai/gpt-4.1 \
    --full-test-command "python -m pytest -q tests/tools"
```

A relative `--objective-tests` path is looked up in the hermes-agent checkout
first, then in the current folder. `--python` must be an interpreter where
hermes-agent's own test dependencies are installed. Static gates reject a candidate before any test runs if it
changes a public signature, a tool registration or a schema, adds a broad
`except` that swallows errors, calls `subprocess`/`os.system`/`eval`/`exec`,
imports a module that is not on the safe list (`--allow-import` adds one), or
grows the file by more than `--max-growth` (30%). The winner is re-checked in a
fresh copy, and `--full-test-command` can veto it. Output: `tool_code.patch`,
`lineage.json` (every candidate, its parent and why it lived or died) and
`metrics.json`.

`--engine darwinian` hands the same problem to
[Darwinian Evolver](https://github.com/imbue-ai/darwinian_evolver) instead of
the built-in search. It is not installed by default: it needs Python 3.11+,
is AGPL v3, and brings its own model SDKs. Install it with
`pip install -e ".[darwinian]"`. The adapter is written against its public
API but has not been run against the real package yet; `pytest
tests/code/test_engines.py` runs that check once it is installed. Without it,
`--engine darwinian` exits with the install command.

The sandbox is a separate copy of the repo with its own temporary home and a
timeout. It is not a security boundary: run Phase 4 on code and models you
trust, or inside a container.

### Phase 5: continuous improvement loop

One cycle reads recent hermes session logs (`~/.hermes/sessions/*.json`) and
optional event files, looks for tools that fail often, calls to look-alike
tool names, user corrections and skill failures, and turns the ones that
cross a threshold into at most `max_jobs` jobs. Each job runs the matching
phase, with all of its gates, in its own `git clone --shared` of your
checkout. An accepted result is committed there on a new
`evolution/<time>-<target>` branch and checked with `verify_command`, and the
cycle's `report.md` gives the PR description and the exact commands to fetch,
review, push and open the PR. The loop never pushes, opens a PR or merges, and
never writes your checkout.

```bash
cp examples/monitor/config.example.json evolution-monitor.json   # edit paths and models
python -m evolution.monitor.cycle --config evolution-monitor.json --dry-run   # signals and planned jobs only
python -m evolution.monitor.cycle --config evolution-monitor.json
```

`max_llm_calls` caps the whole cycle and is shared across its jobs; a target
that was just worked on waits `cooldown_days` before it is tried again; a lock
stops two cycles from overlapping. A Phase 4 job needs objective tests or a
score command for that tool in the config, and a Phase 3 job needs the
sections to evolve; otherwise the report lists the signal as a note. Event
files are JSON lines such as
`{"target": "skill", "name": "github-code-review", "kind": "failure", "time": "2026-12-01T10:00:00Z"}`.

To run it nightly from cron:

```cron
0 3 * * * cd ~/src/hermes-agent-self-evolution && OPENROUTER_API_KEY=... .venv/bin/python -m evolution.monitor.cycle --config evolution-monitor.json >> output/monitor/cron.log 2>&1
```

## Engines

| Engine | What It Does | License |
|--------|-------------|---------|
| **[DSPy](https://github.com/stanfordnlp/dspy) + [GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution — reads execution traces, proposes targeted mutations (MIPROv2 also available) | MIT |
| **[TextGrad](https://github.com/zou-group/textgrad)** (optional) | Textual gradient descent: rubric critiques backpropagated to the skill, validation-gated rewrites | MIT |
| **Built-in code search** | Phase 4 evolutionary search over SEARCH/REPLACE edits, scored by real test runs | MIT |
| **[Darwinian Evolver](https://github.com/imbue-ai/darwinian_evolver)** (optional) | Code evolution with Git-based organisms, as an alternative Phase 4 engine | AGPL v3 (optional install, not bundled) |

## Guardrails

Every evolved variant must pass:
1. **Full test suite** — `pytest tests/ -q` must pass 100%
2. **Size limits** — Skills ≤15KB, tool descriptions ≤500 chars
   - **Content retention** — an evolved skill keeps every heading and ≥70% of its baseline length
3. **Caching compatibility** — No mid-conversation changes
4. **Semantic preservation** — Must not drift from original purpose
5. **PR review** — All changes go through human review, never direct commit

## Full Plan

See [PLAN.md](PLAN.md) for the complete architecture, evaluation data strategy, constraints, benchmarks integration, and phased timeline.

## License

MIT — © 2026 Nous Research
