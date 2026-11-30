# ResearchCrew 交接说明（Handoff）

> 写给接手后续阶段的 agent。读完这份文档就能直接开工，不需要再问用户要背景。
> 最后更新：2026-11-30。项目状态：v0.2 已完成并上 GitHub，下一阶段（v0.3 起）待启动。

---

## 1. 项目一句话

**ResearchCrew：把多个模型当成一个团队用，切换不丢上下文。** 一个多智能体研究助手：Planner 拆任务 → 多个 Researcher 并行联网查资料 → Writer 写 Markdown 报告 → Critic 审稿并要求修改（最多 N 轮）。用 LangGraph 编排，Python 实现。

**目标：** 开源到 GitHub，拿 **1,000 stars**，作为作者申研（计算机方向，对 agent 开发感兴趣）的项目经历。

---

## 2. 基本信息

| 项目 | 内容 |
|---|---|
| 作者 | Hux Chen |
| License | MIT |
| 本地路径 | `/home/hatch/workspace/projects/research-crew/` |
| GitHub（公开） | https://github.com/hx2167564036-hash/research-crew |
| 语言/栈 | Python 3.11+（venv 实际是 3.12.3），LangGraph + LangChain，src layout |
| 虚拟环境 | `…/research-crew/.venv`（已装好依赖） |
| 依赖 | langgraph 1.2.24、langchain-openai、pydantic、pytest 9.2.0、ruff、langgraph-checkpoint-sqlite 3.1.3 |

---

## 3. 当前状态（2026-11-30 晚）

- **v0.2 已完成**：设计文档 `docs/design-1k-stars.md` 里的 v0.2 清单全部打勾，**70 个测试全部通过，ruff clean**。
- **已上 GitHub**：公开仓库，**27/28 个文件**已推送。唯一缺失的是 `.github/workflows/ci.yml`（见 §7 限制）。
- **首次真实运行已完成**：2026-11-30，用 baifan 中转站的 `deepseek-v4.1-flash-eco`，eco 模式，约 6 分钟、11,503 tokens，报告在 `examples/real-run-2026-11-30-eco.md`。中途 Writer 曾因中转站断连失败，用 `--resume d34c35863a82` 断点续跑后完成。
- **本地 git**：已初始化并提交（main 分支，commit `182129a`）。注意：本地 commit SHA 与 GitHub 上的提交 SHA 不同（GitHub 那边是逐个文件传上去的），不要直接 `git push`，见 §7。

---

## 4. 已完成的功能（v0.2，全部有测试）

1. **按角色配模型**：`config.yaml` 的 `agents:` 给 planner/researcher/writer/critic 各配 provider + model。`get_llm_for_role(role, config)`。
2. **失败自动切换备用模型**：`invoke_with_fallback`。429 或上下文超长时，用 `fallback:` 模型重试一次；其他错误直接抛。
3. **Checkpoint 断点续跑**：LangGraph SqliteSaver，checkpoint 存 `runs/<run-id>.sqlite`（git-ignored）。`--resume <run-id>` 续跑。
4. **成本与耗时统计**：`UsageRecord`（role、model、秒数、tokens）。跑完后 stderr 打印按（role, model）分组的汇总表。tokens 只读模型返回的 usage metadata，**绝不估算**。Planner/Critic 用结构化输出，tokens 显示 n/a。
5. **主动升级到更强模型**：`escalation:` 配置。Researcher 自判证据是否单薄/矛盾/复杂，是则用升级模型重做摘要（每子任务最多 1 次）；Critic 的 `Critique.escalate_writer` 为真时，Writer 下一轮改稿用升级模型。无 escalation 配置时不产生额外调用。
6. **按任务能力路由分配模型**：`src/researchcrew/router.py`，纯函数 `route_subtask`，不调 LLM。6 个标签：`fact_lookup`、`general`、`analysis`、`deep_reasoning`、`writing`、`multilingual`。Planner 的 `PlanItem` 带 `difficulty`（easy/medium/hard）和 `needs`（1–2 个标签）。`models:` 池里每个模型有 `cost`（1 便宜 / 2 中等 / 3 贵）与 `best_for`。打分：覆盖度 ×10 + 难度加成（easy 偏便宜，hard 偏贵）；平局取更便宜的。只作用于 Researcher。
7. **三档运行模式**：`--mode eco | balanced | quality`（默认 balanced）。eco：最便宜模型、最多 3 子任务、搜索 3 条/取 1 页/2000 字符、最多改 1 轮、升级与路由关闭。balanced：按配置、最多 5 子任务、5/3/4000、改 2 轮、升级与路由开。quality：writer+critic 用池里最强模型、最多 5 子任务、8/5/8000、改 3 轮、升级与路由开。
8. **自定义 OpenAI 兼容接口**：`config.yaml` 的 `custom_providers:`，每项有 `base_url` + `api_key_env`（key 放 `.env`，绝不进 config）。已接示例 provider **baifan**（base_url `https://baifanapi.awstme.top/v1`，env var `BAIFAN_API_KEY`）。池里有 baifan 的三个模型：`deepseek-v4.1-flash-eco`（cost 1）、`deepseek-v4.1-flash`（cost 2）、`deepseek-v4-pro`（cost 3）。**只有 `deepseek-v4.1-flash-eco` 验证过能正常对话**，另两个只在模型列表里出现过，未实测。
9. **健壮性修复（真实跑通后加的）**：
   - 连接类错误（断连、超时、5xx/408）：同一模型重试 2 次（退避 2s、5s），再不行换 fallback 模型（同样 2 次重试）；401/403/400/404 直接失败，不重试不 fallback。
   - Researcher 搜不到结果时，用简化查询（子任务标题，或原查询前 6 个词）重试一次；最多 2 次搜索；重试绝不编造来源。
   - **注意：这两处修复目前只有 mock 测试验证过，还没有真实跑通过。**

---

## 5. 怎么运行与测试

```bash
cd /home/hatch/workspace/projects/research-crew

# 跑一次（问题用英文效果较好；报告输出到 stdout，用 -o 存文件）
.venv/bin/python -m researchcrew.main "What is the current state of multi-agent LLM systems?" --mode eco -o /tmp/report.md

# 断点续跑（run-id 会在启动时打印）
.venv/bin/python -m researchcrew.main --resume <run-id>

# 测试 + lint（改代码后必跑）
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m ruff check src tests
```

- **交互形式：CLI 一次性**（一条命令 + 一个问题，打印进度，输出 Markdown 报告）。没有聊天式交互，没有 Web UI。Web Dashboard 是 v0.3 的事。
- **配置**：`config.yaml`（角色模型、fallback、escalation、模型池、custom_providers、搜索设置）。`.env.example` 是模板，复制为 `.env` 后填 key。**项目里现在没有 `.env` 文件**，需要 key 时由用户自己建。
- **搜索**：有 Tavily key 就用 Tavily，否则回落到 DuckDuckGo HTML（免 key，但不稳定，见 §6）。

---

## 6. 已知问题与限制（不要重复踩）

1. **DuckDuckGo 搜索不稳定**：首次真实运行里，3 个子任务只有 1 个搜到证据（1 条 arXiv 摘要 2508.10146），另 2 个搜不到。报告如实写了证据不足，没有编造。后续复查：同样 3 个查询，2 个返回 5 条、1 个返回 0 条。接 Tavily key 大概率能解决覆盖问题。
2. **baifan 中转站慢**：单次调用经常几十秒；且只验证过 `deepseek-v4.1-flash-eco` 能正常对话。
3. **Planner/Critic 的 tokens 显示 n/a**：结构化输出返回的是解析后的 pydantic 对象，不带 usage metadata。这是已知行为，不是 bug。
4. **README 里的示例运行数据是示意性的**：README 的示例输出表格（token/耗时数字）是按 mock 运行格式写的**示意数字**，不是真实运行结果。等有了新的真实运行，要用真实输出替换。
5. **README 示例里 `git clone` 的 URL 占位符** `<your-account>` 要换成真实地址：`https://github.com/hx2167564036-hash/research-crew.git`。

---

## 7. 推送与权限限制（重要，别绕过）

- **GitHub App 不能新建仓库**（create_repository 返回 403）。仓库已由用户手动建好，不用再建。
- **批量推送接口 `push_files`（git/trees）被 403 拒**。这是该 App/token 的限制，不要反复重试。改用 **逐个文件** 的 Contents 接口（`create_or_update_file`）传文件，这是已验证可行的路。
- **`.github/workflows/*` 传不上去**（403，App 没有 workflow scope）。所以 GitHub 上的仓库目前**没有 CI**。这就是 `ci.yml` 缺失的原因。补 CI 要么等权限解决，要么让用户从他自己的 Mac 上 push，或在 GitHub 网页上手动建这个文件。**不要**试图用别的凭证绕过。
- **本地 git 与 GitHub 历史 SHA 不同**（GitHub 是逐个文件传的）。不要在本地直接 `git push`，会冲突。以后改代码要同步到 GitHub 时，用 Contents 接口逐个传改动的文件；或者等用户决定统一用哪边作为主。
- **`.env`、`runs/`、`.venv`、`__pycache__` 都在 `.gitignore` 里**，绝不要提交。真实 key 只进 `.env`，绝不进任何文件、git 记录或聊天记录。

---

## 8. 待办：下一阶段（v0.3 起）

按优先级排。做之前先读 `docs/design-1k-stars.md` 的 Roadmap 章节。

### P0（先做，收尾性质）
1. **真实重跑一次，验证 §4 第 9 条的两个修复**（连接重试、搜索重试）。用 baifan 的 `deepseek-v4.1-flash-eco` + eco 模式跑一遍；需要 key——key 在用户手里，**不要让用户把 key 贴到聊天里**，让他自己写进项目 `.env`（`BAIFAN_API_KEY=...`），或由他提供一个临时的调用方式。跑完后把报告存到 `examples/`，并更新 README 的示例输出为真实数据（去掉“示意”标注）。
2. **补 CI**：`ci.yml` 已在本地（`.github/workflows/ci.yml`），内容是跑 pytest + ruff。受 §7 限制传不上去，先留着，等权限或用户从 Mac 推。不要改 CI 内容去迁就推送限制。

### P1（v0.3 核心）
3. **Web Dashboard**：能提交问题、看实时进度、浏览历史报告。保持 CLI 可用，Dashboard 是新增入口，不是替换。
4. **更多 agent 角色**：设计文档里提到的 Fact-checker（事实核查）、Translator（翻译）。接入方式要复用现有的按角色配模型 + 路由机制，不要另起一套。
5. **Ollama 本地模型支持**：让本地模型能作为 provider 接入（走 OpenAI 兼容接口或单独适配），eco 模式优先用本地模型时要能真正省钱。

### P2（v0.4）
6. **插件系统 + 社区模板**：允许自定义 agent 角色与流程模板，模板可分享。

### P3（v1.0）
7. **稳定 API + 80% 测试覆盖率**：现在 70 个测试，覆盖率目标 80%。

---

## 9. 必须遵守的用户规则

- **花钱、删数据、改网络、线上发布，每项都要用户逐项明确授权**，不能打包默认。
- **未经用户单独确认，不 git push、不发/合 PR、不触发生产部署。**“提交代码”只授权 commit，不含 push、上线。
- **绝不用未标注的占位图或假数据冒充交付物。** 拿不到真实内容时必须标注示意与缺口。证据不足时要像首次真实运行那样如实写“证据不足”，不要编造。
- 用户说“先停”时立即停止并等待确认。
- 用户沟通偏好：直白、客观、务实；先给结论后讲论据；中等偏短、高信息密度；结构化 Markdown；不确定时如实说，严禁编造。
- 工作方式：以真实运行命令的实际输出为准，不接受只凭口头说的“已完成”；小步验证再扩大；先找已有命令或脚本，不重复造轮子。
- 用户信息：陈宏旭，叫他“豆皮”；常驻杭州，UTC+8；浙大城市学院大三在读，计算机与软件工程相关专业。日常中文沟通，技术术语保留英文。

---

## 10. 关键文件索引

```
README.md                          项目说明（示例输出是示意的，见 §6.4）
LICENSE                            MIT，作者 Hux Chen
pyproject.toml                     包配置
config.yaml                        角色模型、fallback、escalation、模型池、custom_providers
.env.example                       环境变量模板（.env 不存在，需用户自建）
docs/design-1k-stars.md            1k-star 设计文档（定位、卖点、v0.2 清单、Roadmap）
docs/handoff.md                    本文件
examples/example_question.md       示例问题
examples/real-run-2026-11-30-eco.md  首次真实运行报告
src/researchcrew/
  state.py                         ResearchState（TypedDict，findings 用 operator.add）
  llm.py                           LLM 工厂（get_llm / get_llm_for_role / get_llm_by_key / fallback / escalation）
  tools.py                         搜索（Tavily / DuckDuckGo）与抓取
  agents.py                        Planner / Researcher / Writer / Critic
  graph.py                         LangGraph 编排（Send 并行）
  router.py                        能力路由（纯函数，无 LLM 调用）
  modes.py                         eco / balanced / quality 三档预设
  main.py                          CLI 入口（--mode / --resume / -o）
tests/                             9 个文件，70 个测试
.github/workflows/ci.yml          CI（仅本地，GitHub 上缺失，见 §7）
runs/                              checkpoint SQLite（git-ignored，每次运行一个文件）
```

---

## 11. 交接检查清单（接手 agent 第一件事）

- [ ] 读 `docs/design-1k-stars.md` 与本文件
- [ ] 跑通测试：`.venv/bin/python -m pytest tests/ -q`（应为 70 passed）与 `ruff check`
- [ ] 确认 GitHub 仓库状态：https://github.com/hx2167564036-hash/research-crew，核对 27 个文件在不在
- [ ] 明确下一阶段要做的条目（§8），先做 P0 再做 P1
- [ ] 需要 key 才能跑真实运行时，找用户要 key 的**存放方式**（写进 `.env`），不要让 key 出现在聊天记录里
