# MonarchAgents

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Ruff](https://img.shields.io/badge/lint-ruff-blue)

**MonarchAgents — you are the monarch, they are the agents.**  
（你当君主，agents 替你办事。）

MonarchAgents is an open-source, local-first multi-agent collaboration platform.  
You give high-level direction; a configurable **Cabinet** agent clarifies requirements, proposes a division of labor, and presents a confirmation checklist; appointed **Minister** agents (your local CLI agents like Claude Code / Codex / Gemini CLI, or API-backed models) execute within scoped positions; the Cabinet reviews deliverables first and rejects substandard work before presenting approved results to you.

---

## Core Concepts

- **Neutral Core, Pluggable Metaphor Themes**: Internal logic uses neutral IDs (`monarch`, `cabinet`, `minister`, `memorial`, `appointments`), while the Web UI supports switchable cultural themes:
  - **中国朝廷 (`zh_court`)** — 君主 / 内阁大臣 / 臣子 / 奏折 / 吏部
  - **Western Royal Court (`en_royal`)** — Your Majesty / Chief Minister / Courtier / Petition / Privy Council
  - **Parliament (`parliament`)** — 首相 / 内阁秘书长 / 各部大臣 / 内阁文件 / 任命委员会
- **CLI + API + MCP**: Connect existing local CLI agents alongside OpenAI/Anthropic-compatible APIs (DeepSeek, OpenAI, Claude, Gemini, OpenRouter, Qwen, Kimi, GLM, Ollama, custom relays) and GitHub-installed skills.
- **Full Audit Trail**: Positions, appointments/dismissals, confirmation checklists, rejections (default threshold: 3), memorials, inter-agent messages, and provider-reported token costs are stored locally in SQLite.

---

## Quickstart (M0 Skeleton)

```bash
git clone https://github.com/hx2167564036-hash/research-crew.git
cd research-crew
git checkout monarch
uv sync --extra dev
.venv/bin/python -m monarchagents serve
```

Run tests & lint:

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check src tests
```

---

## Architecture & Reuse

- `src/monarchagents/` — Court core (`core/`), CLI & API adapters (`adapters/`), MCP/skills registry (`tools/`), SQLite persistence (`storage/`), multi-culture themes (`themes/`), and FastAPI Web UI (`web/`).
- `src/researchcrew/` — Preserved as the reusable LLM provider, fallback, routing, and mode foundation (imported directly by `monarchagents.adapters`).

### History (ResearchCrew)

MonarchAgents evolved from **ResearchCrew** (`main` branch, v0.1–v0.3): a LangGraph-based multi-agent research assistant featuring per-role model routing, automatic fallback/escalation, SQLite checkpoint resume, Ollama local models, and a live Web Studio. All ResearchCrew modules and tests remain intact and passing.
