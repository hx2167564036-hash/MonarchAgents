# ResearchCrew

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Ruff](https://img.shields.io/badge/lint-ruff-blue)

**Use many models as one team — switch between them without losing context.**

ResearchCrew is a multi-agent research assistant. Ask it a question and a
small crew of specialized agents — a Planner, Researchers, a Writer and a
Critic — collaborate to produce a sourced Markdown report. Each agent can
run on a different model, and the system switches models mid-run whenever
it helps: cheap models for easy work, strong models for hard work, a
fallback when one fails, and a stronger model when an agent asks for one.
All of it shares one state, so switching never loses context or progress.

```bash
python -m researchcrew.main "What is the current state of multi-agent LLM systems?" -o report.md
```

## The problem

Everyone uses several AI models now — one for cheap bulk work, one for
careful writing, one for hard reasoning. But switching between them is
painful:

- **Context is lost.** Change models and you start over, re-explaining
  everything the last one knew.
- **Progress is lost.** A model hits a context limit or a rate limit
  mid-task, and the work done so far is gone.
- **Strengths can't combine.** The cheap model is right for the easy
  parts and the strong model for the hard parts, but nothing assigns
  work that way.
- **No handoff.** Agents don't hand work to each other — the human in
  the middle does the relaying.

ResearchCrew fixes all four: one shared state, checkpointed at every
step; per-role and per-task model assignment; automatic fallback on
errors; and agents that can ask for a stronger model when they need one.

## Example run

Real `--mode eco` run using `baifan/deepseek-v4.1-flash-eco` (output saved in
[`examples/real-run-2026-12-01-eco.md`](examples/real-run-2026-12-01-eco.md)):

```text
$ python -m researchcrew.main "What is the current state of multi-agent LLM systems?" --mode eco -o examples/real-run-2026-12-01-eco.md
Mode: eco (省钱模式)
Run ID: 0466aa0e8d0e (resume later with --resume 0466aa0e8d0e)
Planning...
Researching 3 sub-tasks...
  Routed: T1->deepseek-v4.1-flash-eco (medium), T2->deepseek-v4.1-flash-eco (hard), T3->deepseek-v4.1-flash-eco (medium)
Search returned no results for T3, retrying with a simpler query...
Search returned no results for T1, retrying with a simpler query...
Search returned no results for T2, retrying with a simpler query...
Writing draft...
Critique: revision requested (round 1).
Revising (round 1)...
Writing draft...
Critique: approved, no further revision needed.
Done.
Report written to examples/real-run-2026-12-01-eco.md
```

The run ends with a cost and time summary on stderr, so you can see
exactly what each agent used (token counts are reported by the
provider, never estimated; structured-output calls show `n/a`):

```text
Mode: eco

Run summary (time = wall-clock per agent; tokens = as reported by the provider):
role       model                      calls     time    tokens
planner    baifan/deepseek-v4.1-flash-eco     1     9.5s       n/a
researcher baifan/deepseek-v4.1-flash-eco     3    38.5s     3,114
writer     baifan/deepseek-v4.1-flash-eco     2   132.9s     8,932
critic     baifan/deepseek-v4.1-flash-eco     2    98.1s       n/a
total                                         279.1s    12,046
```

## How it works

```mermaid
flowchart LR
    Q[Research question] --> P[Planner\nbreaks the question\ninto sub-tasks\n+ tags difficulty\nand capabilities]
    P --> RT[Router\npicks a model\nper sub-task\nfrom the model pool]
    RT --> R1[Researcher\nsub-task 1]
    RT --> R2[Researcher\nsub-task 2]
    RT --> R3[Researcher\nsub-task 3]
    R1 --> W[Writer\nsynthesizes findings\ninto a report]
    R2 --> W
    R3 --> W
    W --> C{Critic\nreview the draft}
    C -->|needs work| W
    C -->|solid| Done[Markdown report\nwith sources]
```

1. **Planner** decomposes the question into 3–5 focused sub-tasks, each
   with its own search query, a difficulty (`easy` / `medium` / `hard`),
   and the capabilities it needs.
2. **Router** picks the best model for each sub-task from the `models:`
   pool — cheap models for easy fact lookups, strong models for hard
   reasoning (see [Capability-based routing](#capability-based-routing)).
3. **Researchers** run in parallel — one per sub-task, each on its
   assigned model. Each searches the web, fetches the most relevant
   pages, and summarizes what it found. When a search returns no
   results, the Researcher retries once with a simpler query (the
   sub-task title) before giving up, so a flaky search source does not
   starve a sub-task of evidence.
4. **Writer** synthesizes all findings into a structured Markdown report
   with a Sources section.
5. **Critic** reviews the draft for gaps, unsupported claims and errors.
   If it finds real problems, the draft goes back to the Writer for
   another round (at most `max_revisions`, default 2).

The orchestration is a [LangGraph](https://github.com/langchain-ai/langgraph)
`StateGraph`: the Planner fans out to Researchers with `Send`, the findings
accumulate with an `operator.add` reducer, and a conditional edge runs the
revise loop.

### Five mechanisms that make switching safe

- **Per-role models.** Each role has its own provider and model in
  `config.yaml`. Give the cheap model to high-volume roles (research)
  and a stronger model to writing and review.
- **Capability-based routing.** Sub-tasks are assigned by difficulty
  and required capability, not just by role — see below.
- **Handoff on errors.** A call that hits a rate limit or runs out of
  context is retried once on a fallback model with the same prompt,
  instead of failing the run. Transient connection errors (a dropped
  connection, a timeout, a 5xx response) are retried twice on the same
  model with a short backoff (2s, then 5s) before the fallback is
  tried; auth errors and bad requests fail fast instead.
- **Proactive escalation.** An agent that judges its own step too hard
  can ask for a stronger model: a Researcher whose evidence is thin,
  contradictory, or too complex asks a stronger model to redo its
  summary, and the Critic can ask for the next revision to be written
  by a stronger model. Each step escalates at most once per run.
- **Checkpoint + resume.** Every step is checkpointed to
  `runs/<run-id>.sqlite`. Interrupt a run with Ctrl+C and resume it
  later with `--resume <run-id>` — even with a different model, the
  progress is kept.

## Quickstart

### 1. Install

```bash
git clone https://github.com/hx2167564036-hash/research-crew.git
cd research-crew
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python 3.11 or newer is required.

### 2. Configure keys

```bash
cp .env.example .env
# then edit .env and add at least one LLM key
```

| Variable | Required | Notes |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | one of the two | Default provider is DeepSeek |
| `OPENAI_API_KEY` | one of the two | Set `LLM_PROVIDER=openai` to use it |
| `TAVILY_API_KEY` | no | Without it, search falls back to DuckDuckGo HTML (no key needed) |

### 3. Ask a question

```bash
python -m researchcrew.main "What is the current state of multi-agent LLM systems?"
```

Save the report to a file with `-o report.md`. See
[`examples/example_question.md`](examples/example_question.md) for a sample
question and the shape of the output.

Interrupted a run? Resume it — progress is checkpointed after every step:

```bash
python -m researchcrew.main --resume <run-id>
```

The run-id is printed when a run starts, and checkpoints live in `runs/`.

## Configuration

`config.yaml` holds the defaults; the CLI flag `--config` points at another
file. Environment variables override the config.

```yaml
provider: deepseek        # or "openai"
model: ""                 # empty = provider default (deepseek-chat / gpt-4o-mini)
temperature: 0.0
max_revisions: 2          # how many times the Critic may send a draft back

# Per-role models: cheap for research, stronger for writing and review.
agents:
  planner:    { provider: deepseek, model: deepseek-chat }
  researcher: { provider: deepseek, model: deepseek-chat }
  writer:     { provider: openai,   model: gpt-4o-mini }
  critic:     { provider: openai,   model: gpt-4o-mini }

# Handoff: on a rate-limit or context-length error, retry once here.
fallback:
  provider: openai
  model: gpt-4o-mini

# Escalation: a stronger model for steps an agent judges too hard.
# Omit this section to disable escalation entirely.
escalation:
  provider: openai
  model: gpt-4o-mini

# Model pool for capability-based routing: the Router scores each model
# for each sub-task and picks the best one (see below).
models:
  deepseek-chat:
    provider: deepseek
    model: deepseek-chat
    cost: 1
    best_for: [fact_lookup, general]
  gpt-4o-mini:
    provider: openai
    model: gpt-4o-mini
    cost: 1
    best_for: [fact_lookup, general, multilingual]
  gpt-4o:
    provider: openai
    model: gpt-4o
    cost: 3
    best_for: [deep_reasoning, analysis, writing]

search:
  max_results: 5          # results fetched per sub-task
  fetch_top_n: 3          # how many top results to fetch in full
  fetch_max_chars: 4000   # max characters kept per fetched page
```

### Capability-based routing

The Planner tags each sub-task with a difficulty (`easy` / `medium` /
`hard`) and 1–2 capability tags from this fixed taxonomy:

| Tag | Meaning |
| --- | --- |
| `fact_lookup` | Simple fact retrieval |
| `general` | General question answering |
| `analysis` | Reasoning and synthesis |
| `deep_reasoning` | Complex multi-step reasoning |
| `writing` | High-quality prose |
| `multilingual` | Non-English proficiency |

The Router (`src/researchcrew/router.py`) is a deterministic function —
no LLM call — that scores every model in the `models:` pool: each
needed capability a model covers is worth 10 points; easy tasks add a
`3 - cost` bonus (cheap wins), hard tasks add a `cost` bonus (strong
wins), medium tasks add nothing; ties go to the cheaper model. When no
model covers a sub-task's needs, or the `models:` section is missing, the
sub-task falls back to the `agents.researcher` model. Add your own models
to the pool with a `cost` (1 = cheap, 2 = medium, 3 = expensive) and a
`best_for` list, and the Router starts using them.

### Custom providers

Any OpenAI-compatible API can be used as a provider — a third-party
relay, a self-hosted gateway, or another vendor's compatible endpoint.
Define it once in `config.yaml`, then use its name anywhere a provider
is named (`agents:`, `models:`, `fallback:`, `escalation:`):

```yaml
custom_providers:
  baifan:
    base_url: https://baifanapi.awstme.top/v1
    api_key_env: BAIFAN_API_KEY
```

```bash
# .env — the key lives here, never in config.yaml
BAIFAN_API_KEY=sk-...
```

```yaml
# config.yaml — then use it like a built-in provider
agents:
  researcher:
    provider: baifan
    model: deepseek-v4.1-flash-eco
```

Rules: the entry needs a `base_url` and an `api_key_env` naming the
env var that holds the key; a missing key fails at startup with an
error naming that env var. Custom providers have no built-in default
model, so a role or pool entry naming one must also name a model.
Fallback and escalation can target a custom provider too, and the
`eco` / `quality` modes pick custom pool models up automatically when
they are the cheapest / most expensive in the pool.

## Modes

One flag picks a preset for the whole run's token budget — models,
sub-task count, search depth, revision rounds, escalation and routing
all adjust together. `balanced` is the default and matches running
without `--mode` at all.

| Mode | Token use | Quality | When to use |
| --- | --- | --- | --- |
| `eco` | Lowest | Basic | A quick first look at a question |
| `balanced` | Medium | Good | Most everyday research questions |
| `quality` | Highest | Best | A report that matters |

```bash
python -m researchcrew.main "Is remote work good for productivity?" --mode eco
python -m researchcrew.main "Is remote work good for productivity?" --mode quality
```

What each mode changes:

| Setting | `eco` | `balanced` | `quality` |
| --- | --- | --- | --- |
| Models | Cheapest pool model for every role | Configured per-role models | Strongest pool model for writer + critic |
| Max sub-tasks | 3 | 5 | 5 |
| Search results / fetched pages / chars per page | 3 / 1 / 2000 | 5 / 3 / 4000 | 8 / 5 / 8000 |
| Max revision rounds | 1 | 2 | 3 |
| Escalation | Off | On | On |
| Capability-based routing | Off | On | On |

The mode is printed when a run starts and again in the end-of-run
summary on stderr, so a saved summary always says which preset it used.
The presets live in `src/researchcrew/modes.py`; `config.yaml` values
for the same settings are overridden by the mode.

## Project layout

```text
research-crew/
├── config.yaml                 # default model / revision / search settings
├── pyproject.toml              # metadata, dependencies, ruff + pytest config
├── src/researchcrew/
│   ├── __init__.py             # version
│   ├── state.py                # shared graph state (TypedDict + reducers)
│   ├── llm.py                  # LLM factory: per-role routing, custom providers, fallback, escalation, model registry
│   ├── router.py               # capability-based routing: pick a model per sub-task
│   ├── modes.py                # run modes: eco / balanced / quality token presets
│   ├── tools.py                # web search (Tavily, DuckDuckGo fallback) + fetch
│   ├── agents.py               # Planner / Researcher / Writer / Critic nodes
│   ├── graph.py                # LangGraph StateGraph wiring
│   └── main.py                 # CLI entry point (--mode, --resume, run summary)
├── tests/                      # pytest: state + tools + e2e + v0.2 (mocked)
├── runs/                       # per-run SQLite checkpoints (git-ignored)
├── examples/
│   └── example_question.md     # sample question + expected output shape
└── .github/workflows/ci.yml    # ruff + pytest on Python 3.11 / 3.12
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -q
```

## Roadmap

- [x] Per-role model routing, handoff on rate-limit / context errors,
      proactive escalation to a stronger model, checkpoint + `--resume`,
      capability-based routing (easy tasks to cheap models, hard tasks to
      strong ones), run modes (`eco` / `balanced` / `quality` token
      presets), custom OpenAI-compatible providers (`custom_providers:`,
      e.g. the baifan relay), and a cost/time summary (v0.2)
- [ ] Web dashboard: view past runs, compare model configurations
- [ ] More agent roles (Fact-checker, Translator)
- [ ] Local models via Ollama
- [ ] Plugin system: custom agents and tools
- [ ] Community templates: preset configs (budget, quality, speed)

Contributions are welcome — open an issue first for larger changes so the
design can be discussed before code is written.

## License

MIT — see [LICENSE](LICENSE).
