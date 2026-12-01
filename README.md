# MonarchAgents

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Ruff](https://img.shields.io/badge/lint-ruff-blue)

**MonarchAgents — you are the monarch, they are the agents.**  
（你当君主，agents 替你办事。）

MonarchAgents is an open-source, local-first multi-agent collaboration platform.  
You give high-level direction; an appointed **Cabinet** agent clarifies requirements, proposes a division of labor, and presents a confirmation checklist; **Minister** agents (your local CLI agents like Claude Code, Codex, Gemini CLI, or API-backed models) execute within scoped positions; the Cabinet reviews deliverables first and rejects substandard work (with mandatory reasons) before presenting approved results to you.

---

## Why MonarchAgents?

- **Human-in-the-loop by design**: Nothing is dispatched until you confirm the Cabinet's checklist; nothing reaches you until the Cabinet verifies it. After 3 rejections (configurable), the Cabinet escalates to you (*Continue*, *Adjust Plan*, or *Accept As Is*).
- **CLI + API + MCP + GitHub Skills**: Connect local coding CLIs (**Claude Code**, **Codex**, **Gemini CLI**) alongside **10 built-in API providers** (DeepSeek, OpenAI, Anthropic Claude, Google Gemini, OpenRouter, xAI Grok, Qwen, Kimi, GLM, Ollama) and custom relays. Attach **stdio MCP servers** or install **GitHub `SKILL.md` skills** directly in the UI.
- **Pluggable Cultural Themes + 10 Languages**: Switch seamlessly between **Chinese Imperial Court (`zh_court`)**, **Western Royal Court (`en_royal`)**, and **Parliamentary Cabinet (`parliament`)**, with an independent **10-language switcher** (`zh`, `en`, `ja`, `ko`, `fr`, `de`, `es`, `pt`, `ru`, `ar`).
- **Local-first & Auditable**: Positions, appointments/dismissals, confirmation checklists, rejections, memorials, inter-agent messages, and provider-reported token costs (never estimated) are stored locally in SQLite (`runs/monarch.sqlite`). API keys stay in `.env`.

---

## 10-Minute Quickstart

### 1. Install

```bash
git clone https://github.com/hx2167564036-hash/MonarchAgents.git
cd MonarchAgents
git checkout monarch
uv sync --extra dev
```

Or with standard `pip`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure API Keys (Optional if using local CLIs or Ollama)

```bash
cp .env.example .env
# Add keys you use, e.g. DEEPSEEK_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, BAIFAN_API_KEY
```

### 3. Launch the Local Platform

```bash
.venv/bin/python -m monarchagents serve --host 127.0.0.1 --port 8000
```

Your browser opens `http://127.0.0.1:8000`:
1. **Settings**: Register your CLI (`claude_code` / `codex` / `gemini_cli`) or API agents.
2. **Appointments**: Appoint a **Cabinet** position (reports to Monarch) and one or more **Minister** positions (with explicit `scope` and allowed `tools`).
3. **Overview**: Issue an edict → review and confirm the Cabinet's checklist item by item → inspect deliverables & acceptance verdicts in **Memorials** and full logs/costs in **Tasks**.

---

## Standalone Bundle (Optional)

To build a single-file executable with PyInstaller:

```bash
pip install pyinstaller
bash scripts/build_bundle.sh
./dist/monarchagents serve
```

---

## Development & Contributing

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check src tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for adding new themes, CLI adapters, or skills.

---

## Architecture & History

- `src/monarchagents/` — Court core (`core/`), CLI & API adapters (`adapters/`), ToolRegistry / MCP client / GitHub skills installer (`tools/`), SQLite persistence (`storage/`), themes (`themes/`), 10-language locales (`locales/`), and FastAPI Web UI (`web/`).
- `src/researchcrew/` — Preserved from **ResearchCrew** (`main` branch, v0.1–v0.3) and imported directly by `monarchagents.adapters` and `monarchagents.tools` for LLM provider routing, fallback, and web search/fetch.
