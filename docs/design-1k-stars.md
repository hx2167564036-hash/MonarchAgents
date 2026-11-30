# ResearchCrew v2 设计：为 1k stars 而生

目标：让 ResearchCrew 成为「多 agent 协作」这个赛道里最容易上手、最能解决真实痛点的开源项目。

## 一、核心痛点：大家在 agent 之间切换时到底在痛什么

现在人人都在用多个 AI agent：Claude 写东西、Codex 写代码、DeepSeek 跑批量任务、GPT 做推理。但切换的代价很高：

1. **上下文丢失**——换一个 agent 就要从头解释一遍，前面聊的、查的、定的结论全没了。
2. **状态丢失**——一个 agent 做到一半卡住了（上下文满了、限流了、能力不够），换另一个就得重头再来。
3. **各有所长但无法组合**——便宜的模型适合跑量，强的模型适合写稿和评审，但没人帮你按任务自动分配。
4. **被单一厂商绑定**——一个 provider 挂了、涨价了、限流了，整个工作流就停了。
5. **没有交接机制**——agent 之间不会「交班」，人得在中间当传话筒。

这些痛点不是某一个人的，是所有重度用 AI 的人的共同痛点。解决它，项目就有广泛的受众。

## 二、ResearchCrew 的定位

一句话：**多 agent 协作研究系统，agent 之间可以无缝切换，上下文和进度永不丢失。**

不是「又一个 LangGraph 例子」，而是「帮你把多个模型当成一个团队来用」的工具。

四个卖点，对应四个痛点：

| 痛点 | ResearchCrew 的解法 |
|---|---|
| 上下文丢失 | 所有 agent 共享同一个状态（LangGraph State），换模型不丢上下文 |
| 状态丢失 | 全程 checkpoint，可暂停、可恢复，换模型续跑 |
| 各有所长无法组合 | 每个 agent 角色可配不同的模型，按任务自动路由 |
| 没有交接机制 | agent 可以主动要求「换一个更强的模型来接手」，交接时带完整上下文 |

## 三、架构：v2 新增的部分

现有 v0.1 已有：Planner → 并行 Researcher → Writer → Critic（最多 2 轮修改），LangGraph 编排。

v2 在此基础上加五块：

### 1. 按角色配模型（Per-role model routing）

`config.yaml` 里每个角色独立配 provider + model：

```yaml
agents:
  planner:
    provider: deepseek
    model: deepseek-chat
  researcher:
    provider: deepseek
    model: deepseek-chat
  writer:
    provider: openai
    model: gpt-4o-mini
  critic:
    provider: openai
    model: gpt-4o-mini
```

默认全部用 DeepSeek（便宜），关键角色（写稿、评审）可以换更强的模型。用户按自己的预算和需求自由组合。

### 2. 交接机制（Handoff）

agent 在运行中可以发出 handoff 请求，两种触发：

- **能力不足**：比如 Researcher 发现某个子任务需要更强的推理，请求换一个更强的模型重做这一步。
- **上下文/限流**：模型返回上下文超限或限流错误时，自动降级或切换到备用 provider，而不是直接失败。

交接时 LangGraph 的 state 原样保留，新模型接手后继续，不用重新解释。

实现状态：两半都已落地（v0.2）。错误触发的 fallback 用 `invoke_with_fallback`（限流/上下文超限时换 `fallback:` 模型重试一次）；主动升级用 `escalation:` 配置——Researcher 先自判证据是否不足（`EscalationJudgment` 结构化输出），需要时用更强模型重做该子任务；Critic 可通过 `escalate_writer` 要求下一轮改稿用更强模型。每步最多升级一次，升级调用记在 usage 里，汇总表按（角色，模型）分组展示。健壮性补强（2026-11-30，第一次真实跑通后）：瞬时连接错误（断连、超时、5xx）先在同一模型上重试 2 次（退避 2s、5s），再交 fallback，认证/400/404 错误直接失败不重试；搜索零结果时 Researcher 用子任务标题重试一次，避免一次空返回就让子任务没证据。

### 3. Checkpoint + 恢复（Checkpoint / Resume）

用 LangGraph 的 checkpointer（SQLite）保存每一步的状态：

- 跑一半可以 Ctrl+C 停下，之后用 `--resume <run-id>` 继续跑。
- 恢复时可以换模型（比如上次用 DeepSeek，这次换 GPT），进度不丢。
- 每次运行生成一个 run-id，报告和中间状态都按 run-id 存档，方便复盘和对比。

### 4. 成本与耗时统计（Cost tracking）

每次运行结束打印一张表：每个 agent 用了哪个模型、多少 token（估算）、耗时多久。用户一眼能看到「把 Writer 换成 GPT-4o-mini 贵了多少、值不值」，方便调优配置。

### 5. 按能力分配任务（Capability-based routing）

实现状态：已落地。按角色配模型解决的是「哪个角色用什么模型」，但同一角色内部的任务难度也不同——一个简单查年份的子任务和一个需要多步推理的对比分析，不该用同一个模型。

做法分三步：

- **Planner 打标签**：拆子任务时，顺带判断每个子任务的难度（easy / medium / hard）和需要的 1–2 个能力标签。能力分类固定六个：`fact_lookup`（简单查事实）、`general`（一般问答）、`analysis`（推理与综合）、`deep_reasoning`（复杂多步推理）、`writing`（高质量写作）、`multilingual`（非英文能力）。标签非法时自动纠正（难度回落 medium，标签回落 general），不让一次模型输出异常毁掉整轮运行。
- **Router 打分**：`config.yaml` 的 `models:` 里放一个模型池，每个模型标 `cost`（1 便宜 / 2 中等 / 3 贵）和 `best_for`（擅长的能力标签）。Router 是纯函数，不调 LLM：每个覆盖到的能力得 10 分；easy 任务加 `3 - cost`（便宜加分）、hard 任务加 `cost`（强模型加分）、medium 不加分；同分选更便宜的。没有模型覆盖需求、或没配模型池时，回落到 `agents.researcher` 的模型。
- **Researcher 按分配执行**：子任务上带的 `assigned_model` 是模型池的 key，Researcher 按 key 取模型跑；key 查不到时回落到角色默认模型，绝不崩。usage 记录里记实际用的模型，所以汇总表能直接看到「哪个子任务用了哪个模型」。

这个设计让「按任务分配」和「按角色分配」互补：角色定默认，任务定微调。用户只要往模型池里加模型、标好 cost 和 best_for，Router 就会自动用起来。

### 6. 运行模式（Modes）

实现状态：已落地。上面五块都是「怎么配」，但用户真正想要的是一句话：「帮我省着点用」或「这份报告很重要，给我最好的」。所以加三个预设模式，一条 `--mode` 命令调动整轮运行：

| 模式 | 模型策略 | 子任务 | 检索 | 修改轮次 | 升级 | 路由 |
| --- | --- | --- | --- | --- | --- | --- |
| `eco`（省钱模式） | 池里最便宜的模型，四个角色全用它 | 最多 3 | 3 条结果 / 抓 1 页 / 每页 2000 字 | 1 | 关 | 关 |
| `balanced`（均衡模式，默认） | 按 `agents:` 的配置 | 最多 5 | 5 / 3 / 4000 | 2 | 开 | 开 |
| `quality`（质量模式） | 池里最贵的模型写稿和评审 | 最多 5 | 8 / 5 / 8000 | 3 | 开 | 开 |

实现上模式就是一个 dict（`src/researchcrew/modes.py`），CLI 的 `--mode` 读到后统一应用到 config：改写 `max_revisions` / `max_subtasks`、把检索参数写进环境变量（模式优先于配置文件和 shell）、按 `model_policy` 合并角色模型覆盖、禁用升级时删掉 `escalation:`、禁用路由时删掉 `models:`（Router 没池子就回落到默认模型）。Planner 的提示词按 `max_subtasks` 参数化（eco 要「恰好 3 个」，其余要「3 到 5 个」），并对返回的计划做截断兜底，保证 eco 绝不超过 3 个子任务。模式名在运行开始时打印，结束的汇总表也带 `Mode:` 一行，方便复盘时知道这次用的是哪档。

`balanced` 与不加 `--mode` 的行为完全一致，老用户不受影响。

### 7. 自定义 provider（Custom providers）

实现状态：已落地。官方 DeepSeek/OpenAI 只是两个内置 provider；现实中很多人用的是第三方中转站（一个 key、一个地址，能调很多模型），如果只能用官方的，这些用户就接不进来。所以加一个通用机制：`config.yaml` 的 `custom_providers:` 里每条只写 `base_url` 和 `api_key_env`（key 存在 `.env` 里，配置里永远不出现真实 key），之后这个名字就能在所有配 provider 的地方用——`agents:`、`models:`、`fallback:`、`escalation:`，连 `eco`/`quality` 模式的最便宜/最贵模型选取也会自动把池子里的自定义模型算进去。

实现上就是在 llm 工厂里加一层：内置 provider 走原来的分支，其他名字去 `custom_providers` 里查，查到就按 `base_url` + 对应 env var 的 key 建 `ChatOpenAI`；查不到、缺 `base_url`/`api_key_env`、key 没配、或没给模型，都抛一个指名道姓的 ValueError（说清是哪个 env var、哪个 provider），不在运行时静默失败。回落（`invoke_with_fallback`）和升级、路由、按角色取模型都透传这份配置，所以自定义 provider 能进的地方和内置 provider 一样多。

现成的例子是 `baifan` 中转站（`https://baifanapi.awstme.top/v1`，key 存在 `BAIFAN_API_KEY`），模型池里加了它的三个 DeepSeek 模型（flash-eco / flash / pro，cost 1/2/3）。注意：只有 flash-eco 实际调通过一次对话调用，另外两个只是在中转站的模型列表里标着支持 OpenAI 端口，还没试过——第一次真实跑通后再确认。

## 四、为什么这样能拿 1k stars

1. **痛点真实且广泛**——切换 agent 的痛是所有 AI 重度用户的共痛点，受众不局限于研究场景。
2. **一句话能讲清**——「多个模型当成一个团队用，切换不丢上下文」，不用解释半天。
3. **5 分钟能跑起来**——`pip install` + 填一个 key + 一条命令出报告，门槛低。
4. **可扩展**——加一个 agent 角色、换一个 provider、加一个工具，都是小改动，方便社区贡献。
5. **透明可验证**——每次运行都看得见每个 agent 干了什么、用了什么模型、花了多少，信任感强。
6. **有演示**——README 里放一张运行截图 / 录屏，比文字有说服力。

## 五、路线图

### v0.2（现在做）：切换痛点的最小闭环
- [x] 按角色配模型（config.yaml + llm 工厂按角色取模型）
- [x] Handoff：上下文超限 / 限流时自动切换备用 provider；agent 可请求更强模型
- [x] Checkpoint + `--resume` 恢复运行
- [x] 成本与耗时统计（每次运行结束打印表）
- [x] 运行模式：eco / balanced / quality 三档 token 预设（`--mode`）
- [x] README 重写：突出「切换不丢上下文」这个卖点，加架构图和运行输出示例（2026-11-30 完成；真实截图待第一次真实 key 跑通后替换示例输出）
- [x] 自定义 provider：任意 OpenAI 兼容接口可配进 `custom_providers:`（base_url + key 的 env var 名），角色/模型池/回落/升级都能用，`baifan` 中转站为例（2026-11-30 完成；仅 flash-eco 实测通过）
- [x] 健壮性：瞬时连接错误自动重试（同一模型 2 次，退避 2s、5s，再交 fallback；认证/400/404 直接失败），搜索零结果时用子任务标题重试一次（2026-11-30 完成，第一次真实跑通后发现的问题）

### v0.3：让人看得见
- [ ] Web 仪表盘：查看历史运行、对比不同模型配置的效果和成本
- [ ] 更多 agent 角色（比如 Fact-checker、Translator）
- [ ] 支持本地模型（Ollama）

### v0.4：让社区能参与
- [ ] 插件机制：自定义 agent、自定义工具
- [ ] 社区模板：预设的配置模板（省钱版、质量版、速度版）

### v1.0：稳定版
- [ ] 稳定 API、完整文档、测试覆盖率 80%+

## 六、不做的事（保持聚焦）

- 不做通用 agent 框架（已经有 LangChain、AutoGen 等），我们只做「多模型协作研究」这一件事。
- 不做复杂的 Web 应用，v0.2 还是 CLI 优先，仪表盘等 v0.3。
- 不做账号系统、云端同步，保持本地运行、数据在自己手里。
