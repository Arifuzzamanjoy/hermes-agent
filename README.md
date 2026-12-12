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
| **Phase 2** | Tool descriptions | DSPy + GEPA | 🔲 Planned |
| **Phase 3** | System prompt sections | DSPy + GEPA | 🔲 Planned |
| **Phase 4** | Tool implementation code | Darwinian Evolver | 🔲 Planned |
| **Phase 5** | Continuous improvement loop | Automated pipeline | 🔲 Planned |

## Engines

| Engine | What It Does | License |
|--------|-------------|---------|
| **[DSPy](https://github.com/stanfordnlp/dspy) + [GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution — reads execution traces, proposes targeted mutations (MIPROv2 also available) | MIT |
| **[TextGrad](https://github.com/zou-group/textgrad)** (optional) | Textual gradient descent: rubric critiques backpropagated to the skill, validation-gated rewrites | MIT |
| **[Darwinian Evolver](https://github.com/imbue-ai/darwinian_evolver)** | Code evolution with Git-based organisms | AGPL v3 (external CLI only) |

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
