# MonarchAgents

[English](README.md) | **简体中文**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Ruff](https://img.shields.io/badge/lint-ruff-blue)

**MonarchAgents —— 你当君主，agents 替你办事。**  
*(You are the monarch, they are the agents.)*

MonarchAgents 是一个开源、本地优先（Local-first）的多智能体协作平台。  
你只需下达高层指令；由你任命的 **内阁（Cabinet）** 负责澄清需求、拆解分工并呈报确认清单；各 **臣子（Minister）**（支持本机 Claude Code、Codex、Gemini CLI 或各类 API 模型）在明确职权与工具白名单内执行；内阁先对交付物逐项验收，不合格直接带理由打回重写，达标后再呈报给你批阅。

---

## 核心特性

- **全程可控的人机协同（Human-in-the-loop）**：确认清单未通过你批准前不会派发任务；交付物未经内阁验收前不会呈报给你。连续打回 3 次（可配置）自动升级呈报君主拍板（*继续 / 调整方案 / 照此接收*）。
- **CLI + API + MCP + GitHub Skills 全打通**：支持接入本机命令行代理（**Claude Code**、**Codex**、**Gemini CLI**），内置 **10 家主流 API 提供商**（DeepSeek、OpenAI、Anthropic Claude、Google Gemini、OpenRouter、xAI Grok、Qwen、Kimi、GLM、Ollama）及自定义中转站；支持直接在界面挂载 **stdio MCP 服务** 和一键安装 **GitHub `SKILL.md` 技能**。
- **可插拔文化主题 + 10 国语言**：支持在 **中国朝廷（`zh_court`）**、**西方王庭（`en_royal`）** 与 **议会内阁（`parliament`）** 之间无缝切换，并配备独立 **10 语言切换**（中文、English、日本語、한국어、Français、Deutsch、Español、Português、Русский、العربية）。
- **本地优先与全程可审计**：官职任命/罢免、确认清单、打回记录、奏折交付物、Agent 间通信与真实 Token 成本（仅记录接口实报，绝不估算）全部保存在本地 SQLite；API Key 仅存于本地 `.env`。

---

## 界面截图

中国朝廷主题 + 中文界面：朝堂场景、内阁之印与三步开朝：

![MonarchAgents — 中国朝廷](docs/images/overview-zh-court.png)

议会内阁主题 + 英文界面：同一个产品，另一个朝堂：

![MonarchAgents — 议会内阁](docs/images/overview-parliament-en.png)

设置页接入智能体，自动检测本机已安装的 CLI（Claude Code / Codex / Gemini CLI）：

![MonarchAgents — 设置与 CLI 检测](docs/images/settings-cli-detection.png)

---

## 快速上手

### 方式一：直接下载桌面 App（推荐，无需配置 Python）

前往 [GitHub Releases](https://github.com/hx2167564036-hash/MonarchAgents/releases/latest) 下载最新版本：

- **macOS（Apple Silicon / arm64）** —— v0.1.3 起：打开 `MonarchAgents-macos-arm64.dmg`，把 **MonarchAgents** 拖进「应用程序」文件夹，再从那里启动。
  *（首次打开：应用尚未做 Apple 开发者签名，系统可能拦截——右键应用 →「打开」→「打开」，放行一次即可。）*
- **Windows（x64）** —— v0.1.3 起：运行 `MonarchAgents-Setup-x64.exe` 按向导安装（开始菜单快捷方式、可选桌面快捷方式、自带卸载程序）。
  *（首次运行：SmartScreen 可能提示未签名应用——点「更多信息」→「仍要运行」。）*
- *v0.1.2 及更早版本是 `.zip` 形式：解压后直接打开应用。每个 Release 也会继续附带便携版 `.zip` 供选择。*

**下旨之前先接一个 agent**：MonarchAgents 本身不带 agent。本机 CLI（Claude Code、Codex、Gemini CLI）会自动检测，到**设置页**能看到检测结果。用 API agent 的，在应用数据文件夹里建一个 `.env` 文件——macOS：`~/Library/Application Support/MonarchAgents/.env`，Windows：`%LOCALAPPDATA%\MonarchAgents\.env`——按 `DEEPSEEK_API_KEY=...` 这样一行一个 key（支持的服务商见仓库里的 `.env.example`），然后重启应用。

### 方式二：从源码运行

```bash
git clone https://github.com/hx2167564036-hash/MonarchAgents.git
cd MonarchAgents
uv sync --extra dev
```

或使用标准 `pip`：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

配置 API Key（如仅使用本机 CLI 或 Ollama 可跳过）：

```bash
cp .env.example .env
# 填入所需 Key，例如 DEEPSEEK_API_KEY、OPENAI_API_KEY、ANTHROPIC_API_KEY、GEMINI_API_KEY、BAIFAN_API_KEY
```

启动本地 Web 服务（或使用 `desktop` 启动独立桌面窗口）：

```bash
.venv/bin/python -m monarchagents serve --host 127.0.0.1 --port 8000
```

首次使用流程：
1. **新手引导**：选择系统语言与文化主题，跟随 5 步交互式教程快速熟悉界面。
2. **人员配置（Settings）**：登记本机 CLI（`claude_code` / `codex` / `gemini_cli`）或 API Agent。
3. **封官授职（Appointments）**：任命一位 **内阁（Cabinet）**（直接对君主负责）以及若干 **臣子（Minister）** 官职，明确职责范围（`scope`）和允许使用的工具。
4. **总览御批（Overview）**：下达圣旨 → 逐项确认内阁提交的分工清单 → 在 **奏折（Memorials）** 查看交付物与验收结论，在 **任务（Tasks）** 查看完整日志与成本。

---

## 真实端到端运行归档

- [真实 Codex CLI + API 实测归档](examples/monarch-real-cli-run-2026-12-01.md) — 本机 `codex-cli` 任臣子 + `baifan/deepseek-v4.1-flash-eco` 任内阁（`tsk_08ba6d7213`，`presented`）。
- [真实 API 3 次打回升级实测归档](examples/monarch-real-run-2026-12-01.md) — 演示内阁连续打回 3 次后升级呈报君主拍板与真实成本记账（`tsk_3208540069`）。

---

## 本地构建桌面安装包

```bash
# macOS (.app + 拖放安装 .dmg + .zip)
uv sync --extra desktop
bash scripts/build_bundle.sh
```

```powershell
# Windows (.exe + .zip；装了 Inno Setup 6 时还会生成 MonarchAgents-Setup-x64.exe 安装包)
uv sync --extra desktop
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

---

## 开发与贡献

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check src tests
```

欢迎阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 了解如何新增文化主题、CLI 适配器或技能。

---

## 目录架构

- `src/monarchagents/` — 朝堂状态机核心（`core/`）、CLI/API 适配器（`adapters/`）、工具注册/MCP 客户端/GitHub Skills 安装器（`tools/`）、SQLite 持久化（`storage/`）、文化主题（`themes/`）、10 国语言包（`locales/`）、FastAPI Web 界面（`web/`）以及桌面端启动器（`desktop.py`）。
- `src/researchcrew/` — 保留自 **ResearchCrew**（`v0.1–v0.3`），由 `monarchagents.adapters` 与 `monarchagents.tools` 直接复用其多模型路由、降级策略与网页检索能力。
