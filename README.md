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
    --iterations 10 \
    --eval-source synthetic

# Or use real session history from Claude Code, Copilot, and Hermes
python -m evolution.skills.evolve_skill \
    --skill github-code-review \
    --iterations 10 \
    --eval-source sessiondb
```

### TextGrad backend (optional)

`--optimizer textgrad` evolves the skill body with [TextGrad](https://github.com/zou-group/textgrad)
textual gradient descent instead of DSPy:

```bash
pip install -e ".[textgrad]"

python -m evolution.skills.evolve_skill \
    --skill github-code-review \
    --optimizer textgrad \
    --iterations 5 --batch-size 3 --max-llm-calls 300 --seed 0 \
    --eval-source golden --dataset-path datasets/skills/github-code-review/ \
    --judge-model openai/gpt-4.1
```

How a step works: the skill body is the agent's system prompt; for a minibatch
of training tasks the agent's responses are critiqued against each task's
rubric, the critiques are backpropagated to the skill, and TGD rewrites it. A
rewrite is kept only if the reassembled `SKILL.md` passes every constraint
(size, growth, content retention, frontmatter) and its LLM-judge score on the
val split beats the best so far; otherwise the skill reverts.

- **Models:** `--eval-model` runs the agent, `--optimizer-model` writes the
  critiques and rewrites, `--judge-model` (default: `--eval-model`) scores val
  and holdout. Calls go through LiteLLM, so an OpenAI-compatible endpoint works
  with `OPENAI_API_BASE` / `OPENAI_API_KEY` and `openai/<model>` names.
- **Budget:** every optimization-phase LLM call counts toward `--max-llm-calls`;
  when it is spent the best skill so far is returned. Holdout scoring is counted
  separately. Calls and tokens per role land in `metrics.json`.
- **Logs:** TextGrad's prompt log goes to `output/<skill>/textgrad_logs/`
  (override with `TEXTGRAD_LOG_DIR`).
- **Reproducibility:** `--seed` fixes the dataset split and minibatch sampling.
  For comparisons, generate a dataset once and reuse it with `--dataset-path`.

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
| **[DSPy](https://github.com/stanfordnlp/dspy) + [GEPA](https://github.com/gepa-ai/gepa)** | Reflective prompt evolution — reads execution traces, proposes targeted mutations | MIT |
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
