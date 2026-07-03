# LaoyuClaw 设计文档（design.md）

> 活文档：随代码同步演进，实时更新。本文件是 LaoyuClaw 的**项目真相来源**——意图、架构、设计决策、现状、待办。
> 行为细节以代码为准（函数签名 / 类型 / registry 里的 pydantic schema / 测试）；本文只讲“是什么 / 为什么”，不抄代码细节。

## 1. 目标

学习/实验一个**能自我校验的 coding agent CLI**：给一个自然语言任务，agent 先规划、再执行、再独立验收，验收不过就带着错误信息回去改计划、重试，直到通过或用尽次数。用途是练习 ReAct + 工具调用 + **LangGraph 多节点编排** + **多 agent（supervisor）编排** + DeepSeek。

演进为六个阶段，代码里多条路径共存：

- **Stage-1（单环 ReAct）**：`core/single_agent.py:stream_agent_events`。最小的 think→act→observe 单循环，保留作简单一次性模式与底层复用；`core/agent.py` 继续兼容导出。
- **Stage-2（plan/act/verify 图）**：LangGraph 编排的 planner→actor→verifier→final，带失败回环。已被 stage-3 取代（actor 节点并入 supervisor 委派），其 prompt 常量保留在 `prompts/stage2.py` 作参考/stage-1 复用。
- **Stage-3（supervisor 多 agent）**：planner 升级为 **supervisor**，节点内经工具委派两个专家 sub-agent（searchAgent / codeAgent），不再有独立 actor 节点。**当前 CLI 默认走 stage-3**。
- **Stage-4（上下文管理外壳）**：在 stage-3 循环外包一层 `context_monitor` → `context_compressor`：每次 planner/verifier 跳转先过 monitor 估算 token 足迹（messages + 分层 memory），超限则先压缩再继续。**`build_workflow()` 现默认含此外壳**。
- **Stage-5（治理/可观测外壳）**：在图入口 `stream_workflow_events` 外包 human approval（风险命令审批）+ checkpoint（断点/恢复）+ trace（链路追踪）三件套，`RuntimeState` 携带其配置。见 §2.5。
- **Stage-6（多轮入口 + TUI）**：新增 `build_entry_workflow()` 做 intent router（chat vs workflow），`core/session.py` 维护 workspace 级多轮 session，`stream_session_events()` 把 session context 注入入口图和主工作流；`cli/tui/` 提供 Textual 多轮界面和审批弹窗。

## 2. 架构

### 2.1 通用层（各阶段共用）

| 层 | 模块 | 职责 |
|----|------|------|
| CLI | `cli/app.py` + `cli/rich_renderer.py` + `cli/tui/` | typer 入口 + `rich` 一次性工作流渲染；`--tui` 进入 Textual 多轮界面（Plan 面板 / 事件流 / 输入框 / 审批弹窗） |
| Provider | `providers/deepseek_provider.py` | `create_model()` 工厂，返回配置好的 `ChatOpenAI`（DeepSeek 兼容端点，思考模式默认开） |
| Tools | `tools/registry.py` + `file_tools.py`/`grep_tool.py`/`bash_tool.py` | 工具实现 + `build_tools(state)`（全量）/ `build_read_only_tools(state)`（只读子集：Read+Grep+NotepadRead） |
| Core | `core/state.py`/`core/paths.py` | `RuntimeState`（携带 workspace + stage-5 的 approval/checkpoint/trace 配置，`create_runtime` 工厂）+ 路径 sandbox 校验 |
| ReAct 原语 | `core/react.py:react_steps` | 可复用的 think/act/observe 生成器：invoke→yield 事件→跑工具→回灌 ToolMessage；**就地改** `messages`。supervisor 节点、两个 sub-agent、verifier 节点都建在它上面；`core/agent.py` 仅保留兼容导出 |

### 2.2 Stage-3 图（`graph/`）

```
START → planner(supervisor) → verifier ──(passed | attempts 用尽)──→ final → END
              ^                          │
              └──────── (failed) ────────┘
```

| 节点 | 模块 | 职责 |
|------|------|------|
| planner (supervisor) | `graph/supervisor.py:planner_node` | `bind_tools([TodoWriteTool, CallSearchAgentTool, CallCodeAgentTool])`，跑 `react_steps`（≤`SUPERVISOR_MAX_LOOPS`）：先发 TodoWriteTool 发布计划（其 args 即计划，从 tool_call 事件读出），再按需委派 search/code sub-agent。失败重来时用 `last_error` 修订（`SUPERVISE_REVISE_TEMPLATE`） |
| verifier | `graph/verifier.py:verifier_node` | 只读 agent（Read+Grep+**NotepadRead**）独立审查 + **另外真跑** `verification_commands`（subprocess 收退出码）。`passed = LLM 判定 AND 所有命令退出码 0` |
| final | `graph/final.py:final_node` | 把结构化结果（含 sources）拼成确定性报告，再用 `FINAL_PROMPT` 让 LLM 润色成散文；LLM 失败则回退确定性报告 |
| context_monitor | `graph/context.py:context_monitor_node` | 估算 `messages + 分层 memory` 的 token（`get_num_tokens_from_messages`，异常回退 `len//4`），`should_compress = tokens > context_token_limit`（默认 400k，env `LAOYU_CONTEXT_TOKEN_LIMIT` 覆盖）。**不自判 max_attempts**——终点由上游写入的 `context_next_node` 决定 |
| context_compressor | `graph/context.py:context_compressor_node` | 用 LLM 把 messages+memory 蒸馏成 JSON 摘要，`RemoveMessage(REMOVE_ALL_MESSAGES)` 清空消息窗口 + 一条 `AIMessage(summary)` 起新，落 `HISTORY_SUMMARY.md`，并截断 research_notes/handoffs/code_summary；LLM/JSON 失败回退确定性摘要 |

### 2.3 专家 sub-agent（`agents/`，被 supervisor 用工具委派）

| agent | 模块 | 职责 |
|-------|------|------|
| searchAgent | `agents/search_agent.py:run_search_agent` | 只 `bind_tools([WebSearchTool])`，跑 `react_steps`（≤4 环）做联网检索，收集 queries/sources/answers，返回精炼研究摘要 + source URLs。**不写文件/不产代码** |
| codeAgent | `agents/code_agent.py:run_code_agent` | `build_tools(runtime)+TodoUpdateTool+Notepad(Append/Read)`，跑 `react_steps`（≤10 环）实现 supervisor 的指令；显式标 todo 进度、把持久要点写进 NOTEPAD.md，返回合并后的 todos + 摘要 |

- **委派工具**：`CallSearchAgentTool`/`CallCodeAgentTool`（schema `CallAgentArgs.instruction`）在 `graph/supervisor.py` 内以闭包构造，闭进 `state`/`writer`/共享 `work` 累加器；工具体真跑 sub-agent，把结果写进 `work` 并回一段摘要给 supervisor 模型。
- **状态**：`graph/state.py:LaoyuGraphState`（`TypedDict, total=False`）。stage-3 新增 `research_notes: str`、`sources: list[SourceItem]`、`agent_handoffs: list[AgentHandoff]`、`code_agent_summary: str`。stage-4 新增 `session_id/session_turn`、`verifier_summary`、`context_summary/context_token_count/context_token_limit/context_should_compress/context_next_node`、`compression_events: list[CompressionEvent]`、`memory_snapshot: LayeredMemory`、`history_summary`。stage-6 新增 `session_context`、`intent_route/intent_reason/intent_confidence`、`chat_response`。只有 `messages` 用 `add_messages` reducer 合并，其余键被节点返回值覆盖。`TodoItem/SourceItem/AgentHandoff/VerificationResult/VerificationCheck` 都定义在同文件。
- **兼容导出**：`graph/nodes.py` 现在是 façade，继续导出旧 node/route 名称，实际实现分散在 `intent/supervisor/context/verifier/final`。
- **prompts**：`prompts/stage3.py` 集中放 supervisor/searchAgent/codeAgent/verifier/final 的 system prompt + 各自 human 模板。
- **提示词工具**：`tools/todo_tools.py`——`TodoWriteTool`（结构化输出计划载体，body no-op，supervisor 从 tool_call 事件读 args）/`TodoUpdateTool`（codeAgent 进度记录，closure 写 sink）/`merge_todo_updates`（把 update 合并回 todos，supervisor 与 codeAgent 共用）。

**事件协议**（`core/workflow_runner.py:stream_workflow_events` 消费 `graph.stream(stream_mode=["updates","custom"])` 后再 yield 统一事件给 CLI）：
- 节点/子 agent 内每步经 `get_stream_writer()` 发 `custom` 事件：`ai_message`/`tool_call`/`tool_result`（带 `node` 标签：planner/searchAgent/codeAgent/verifier）、`plan`、`handoff`、`search_results`、`code_summary`、`supervisor_summary`、`verdict`。
- `final_answer`（含 `passed`）从 `updates` 流里 final 节点的 delta 取。
- stage-6 `stream_session_events()` 额外 yield `session`、`intent_route`、`session_saved`；chat 分支直接 yield `final_answer(route=chat)`，workflow 分支原样透传 `stream_workflow_events()` 事件。

### 2.4 Stage-4 分层记忆 + 上下文管理层（`graph/memory.py`）

三层记忆全部由 **runtime 组装**，不作为工具暴露给 agent：

1. **Rules 层**（`RULES_LAYER`，固定规则）。
2. **Working memory**（当前任务状态：task/plan/todos/research_notes/handoffs/last_error/attempts…，随节点与 attempt 变化）。
3. **History-summary store**（磁盘上的耐久层：`NOTEPAD.md` 耐久笔记 + `HISTORY_SUMMARY.md` 压缩历史，加上 in-state `context_summary` 与最近 3 条 `compression_events`）。

- `build_layered_memory(state, node=...)` 把 state 快照成上述结构；`format_layered_memory_for_prompt` 渲染成 JSON，拼进 **planner / codeAgent / verifier** 的 HumanMessage（并各发一条 `memory` 事件）。长字段用 `_short_text` 截断、委派轨迹用 `_trim_handoffs` 只留最近 6 条，令 payload 有界——**这份有界 payload 也正是 monitor 用来权衡是否压缩的东西**。
- `read_notepad` / `read_history_summary` / `write_history_summary` 均经 `resolve_in_workspace` sandbox；compressor 是 `HISTORY_SUMMARY.md` 的唯一写者。
- **图拓扑/路由**：`planner→context_monitor→(超限→context_compressor)→verifier`；`verifier→context_monitor` 回环。`context_monitor_route`：passed→final；should_compress→context_compressor；否则→`context_next_node`。`context_compressor_route`→`context_next_node`。

### 2.5 Stage-5 治理与可观测外壳（approval + checkpoint + trace）

在图入口 `core/workflow_runner.py:stream_workflow_events` 外包三层横切能力，配置经 `RuntimeState` 透传（`create_runtime` 工厂）。⚠️ 集成点选 `stream_workflow_events`（CLI 实际走的图路径），非 spec 字面的 stage-1 `stream_agent_events`。

- **Human approval**（`core/approval.py`）：`classify_command_risk` 用正则在命令边界（行首 / `&&` / `||` / `;`）匹配风险动词（pip/uv/npm/pnpm/yarn/curl/wget/uvicorn/http.server），`BashTool` 执行前咨询，按 `approval_mode`：`auto` 放行（标记需审批）/ `deny` 拒跑 / `inline` 调 `approval_handler` 等人工决策（CLI 接 `terminal_approval_handler`）。⚠️ **偏离 spec**：BashTool 返回值保持**字符串**（模型契约不变），审批结果经 `approval` **流事件**（`get_stream_writer`，同节点机制）外溢给 trace/checkpoint，而非把 tool 返回改成 dict。
- **Checkpoint**（`core/checkpoint.py`）：每次节点切换（light）或每关键事件（strict）把快照写到 `<ws>/.laoyuclaw/checkpoints/`：`checkpoint.json`（可恢复状态摘要）+ `RECOVERY.md`（人读 + 恢复命令）+ `workspace_git/`（**独立 git-dir** 快照工作区，不往被建项目里塞 `.git`，排除 `.laoyuclaw/`）；strict 另存 `state.json` + `events.jsonl`。模式 light|strict|off。
- **Trace**（`core/trace.py`）：`TraceRecorder` 消费同一批事件，写 `<ws>/.laoyuclaw/traces/<trace_id>/`：`events.jsonl` + `trace.json`（node_visits / tool_calls / failed / approval / handoff / compression / checkpoint 计数 + 时长 + timeline head20/tail80）+ `timeline.md`。模式 on|off。
- **Resume（粗粒度）**：`--resume <ws>` 从 `checkpoint.json` 恢复 task/plan/todos/attempts/history + 盘上 workspace 文件，图从 **planner 重入**带旧计划续跑；非 LangGraph 原生断点（不回中断的具体节点）。
- **集成契约**：`stream_workflow_events` 用 `stream_mode=["values","updates","custom"]`——values 取全量 state 供快照，updates 触发 checkpoint + 认节点，custom 喂 trace；**仍原样 yield 既有事件流**（不按 spec 包成 `{"type":"custom_event",...}`，否则破坏 CLI），另加 `approval`/`checkpoint_saved`/`resume`/`trace_saved` 事件（CLI 只渲染认得的）。`KeyboardInterrupt` 时存 interrupted checkpoint + 结 trace 再抛。

### 2.6 Stage-6 多轮入口、Session 与 Textual TUI

- **入口图**（`graph/workflow.py:build_entry_workflow`）：`START → intent_router → (chat_responder | END)`。`graph/intent.py:intent_router_node` 用 `INTENT_ROUTER_PROMPT` 让 LLM 返回 JSON：`route=chat|workflow`、reason、confidence；JSON 无效、route 非法或 confidence < 0.55 一律默认 workflow。`intent_route_fn` 只看 state，chat 进入 `chat_responder_node`，workflow 映射到 END，交回 `stream_session_events()` 继续跑主 `build_workflow()`。
- **聊天分支**：`chat_responder_node` 不绑定任何工具，只用 `CHAT_RESPONDER_PROMPT` 直接回复；prompt 明确禁止声称读文件、跑命令、搜网或检查 workspace。若用户问需要工具/项目上下文的事，应交给 workflow route。
- **Session 存储**（`core/session.py`）：workspace 下 `.laoyuclaw/session/session.json` 保存 `session_id`、递增 `turn_index`、最近 turns；`SESSION_SUMMARY.md` 是人读摘要。`build_session_context()` 组装 session_id/turn、最近 30 个 workspace 文件（排除 `.git/.laoyuclaw/.venv` 等）、最近 10 条对话摘要，总长上限 7000 字符；单条 turn 内容上限 4000 字符。
- **多轮流入口**（`core/session_runner.py:stream_session_events`）：先加载/创建 session，记录 user turn 并落盘，再构建 `session_context` 跑入口图。chat 分支追加 assistant turn 后结束；workflow 分支把 `session_id/session_turn/session_context` 传入 `stream_workflow_events()`，主工作流通过 `graph/memory.py` 的 working memory 看到多轮摘要，完成后记录 assistant turn。
- **TUI**（`cli/tui/app.py`）：`LaoyuClawTuiApp` 后台线程运行 `stream_session_events()`，用 `AgentEventMessage` 把事件送回 UI 线程；Plan 面板消费 `plan/plan_snapshot`，事件流消费 tool/handoff/checkpoint/approval/final 等事件，输入框每次提交就是一个新的 session turn。`cli/tui/event_renderer.py` 负责事件格式化，`cli/tui/approval.py` 用 `ApprovalGate` + `ApprovalModal` 把 BashTool 的同步审批挂到 Textual 弹窗；`cli/tui/logo.py` 用 Rich Text 渲染启动 ASCII logo。

## 3. 工具契约（详见各模块 docstring 与 registry 的 pydantic schema）

| 工具 | 参数 | 行为 |
|------|------|------|
| FileReadTool | `file_path, offset, limit` | 读文件，`cat -n` 风格；先做 sandbox 路径检查 |
| FileWriteTool | `file_path, content` | 创建/覆写；自动建父目录 |
| FileEditTool | `file_path, old_text, new_text` | 唯一匹配才替换；0 次或多次匹配均报错 |
| GrepTool | `pattern, path, glob, head_limit, ignore_case` | 正则递归搜索，返回 `relpath:lineno:line` |
| BashTool | `command, timeout_seconds` | workspace 内执行 shell，带超时；捕获 stdout+stderr+退出码。**stage-5：执行前经 `classify_command_risk` 审批**（见 §2.5）|
| TodoWriteTool | `plan_summary, todos, acceptance_criteria, verification_commands` | supervisor 专用，结构化输出计划（body no-op，从 tool_call 读 args） |
| TodoUpdateTool | `id, status, note` | codeAgent 标记单个 todo 进度 |
| WebSearchTool | `query, max_results` | searchAgent 专用，Tavily 联网检索；返回 `{ok, query, answer, results:[{title,url,content,score}]}`；无 `$TAVILY_API_KEY` 时回 `{ok:False, error:"missing TAVILY_API_KEY"}` 优雅降级；**无 workspace 副作用，不注入 RuntimeState** |
| NotepadAppendTool | `text` | codeAgent 把持久要点追加进 workspace 内 `NOTEPAD.md`（时间戳行） |
| NotepadReadTool | （无参） | 读 `NOTEPAD.md`；codeAgent 恢复上下文 / verifier 只读交叉核对 |
| CallSearchAgentTool | `instruction` | supervisor 委派研究给 searchAgent |
| CallCodeAgentTool | `instruction` | supervisor 委派实现给 codeAgent |

## 4. 关键设计决策

- **Sandbox / State 注入 / Key 加载 / 思考模式**：见 stage-1 既有决策（未变）。所有路径经 `resolve_in_workspace` 校验；`functools.partial` 把 `RuntimeState` 闭进工具；`$DEEPSEEK_API_KEY` 优先，否则向上找 `deepseekAPI.md`；思考模式默认 `effort=high`。
- **planner→supervisor 多 agent（stage-3 核心）**：planner 不再自己动手，改为**协调者**，通过工具委派 searchAgent/codeAgent。sub-agent 各跑**本地** messages 的独立 ReAct 会话（同 stage-2 actor 只回写轻量 summary 的思路），规避 DeepSeek「含 tool_calls 后续轮必须回传 reasoning_content 否则 400」的坑，也避免历史膨胀。supervisor 自身的 react 循环含真实 tool_calls（Call*/TodoWrite），沿用 `react_steps`——它已在 stage-2 actor 实战证明能正确带 DeepSeek 思考+工具往返。
- **supervisor 的 `work` 累加器 + 委派顺序保证**：`planner_node` 用一个就地可变的 `work` 字典累加 plan/todos/research_notes/sources/handoffs/code_summary；TodoWriteTool 从 tool_call **事件**拿到 args（原始 dict）即更新 `work`，随后同轮的 CallCodeAgentTool 闭包读 `work["todos"]` 时**已是本轮新计划**（而非 state 里的旧值）。这依赖 `react_steps` 是惰性生成器、由 planner 的 for 循环驱动：处理完 TodoWriteTool 的 tool_call 事件后，CallCodeAgentTool 的 execute 才发生。有确定性测试（stub 模型+stub sub-agent）钉死此顺序。
- **planner 用 tool call 做结构化输出**：TodoWriteTool body 是 no-op；从 tool_call 事件读 args。模型没发 tool call 时不强制回退（supervisor 被 prompt 要求先发 TodoWriteTool）。
- **verifier 的双重判定（抗演示造假的核心）**：`passed = LLM 判定 AND verification_commands 全部退出码 0`。LLM 只读审查（Read+Grep+NotepadRead，**不能改**），客观执行由 planner 给出的命令真跑（subprocess 收 exit code）决定。⚠️ **刻意偏离原始 spec**：spec 的 VERIFIER_PROMPT 提到 verifier 可「run safe shell checks / 搜网」，但那会破坏「verifier 只读」这条抗造假核心决策，且客观命令执行已覆盖 shell 校验——故 verifier **仍严格只读**，prompt 措辞与实际绑定工具对齐（只承诺 Read/Grep/NotepadRead）。
- **NOTEPAD.md = 分层记忆的第一片**：codeAgent 用 NotepadAppend/Read 把「发现/决策/重要文件/阻塞/下一步」落到 workspace 内 `NOTEPAD.md`，跨 sub-agent 与未来上下文压缩存活；verifier 也拿到只读 NotepadRead。⚠️ **偏离/补齐 spec**：原始 spec 的 code_agent 代码只 bind `+TodoUpdateTool`，但其 prompt 却让模型用 Notepad 工具——若照字面模型会调不存在的工具报错。故**补齐实现 Notepad 工具并绑定**，令 prompt 自洽。（stage-4 已补齐）分层记忆快照 / session 上下文 / 压缩现由 `graph/memory.py` + context_monitor/compressor 实现，见 §2.4 与下条。
- **分层记忆 + 上下文压缩（stage-4 核心）**：⚠️ **对原始 spec 的三处刻意偏离**：①**命名**——spec 抄自 MokioClaw（`mokioclaw`/`MOKIO_*`/`laoyuGraphState`），全部改回本项目 `Laoyuclaw`/`LaoyuGraphState`，env 用 `LAOYU_CONTEXT_TOKEN_LIMIT`。②**补 spec 的路由 bug**——spec 的 `context_monitor_route`/`context_compressor_route` 只看 passed/should_compress/next_node，**丢了 stage-3 的 max_attempts 封顶**；改由 verifier 把「用尽→final」写进 `context_next_node`，router 保持 dumb，封顶得以保留。③**架构诚实说明**——LaoyuClaw 刻意让图级 `messages` 很小（sub-agent 各跑本地 messages，只回写一条 `[planner]` 记录），故压缩器的真实价值是把增长的**状态字段**（research_notes/handoffs/summary）蒸馏进 `HISTORY_SUMMARY.md`，而非削减大消息流；monitor 按 spec 计 `messages + memory_payload`，在 400k 真实上限下压缩是**安全网而非常态热路径**（实测需调低上限才触发，见 §5）。
- **验证命令执行上下文归 harness**（同 stage-2）：`verification_commands` 由 `_run_verification` 用 `cwd=workspace` 跑，命令**只能相对路径、不得 `cd`/绝对路径**；`_sanitize_command` 在边界剥掉开头绝对路径 `cd`，prompt + `PlanArgs` 亦写明。
- **失败回环 + 修订**：verifier 失败把 `last_error`（含失败命令与 `recommended_next_instruction`）写回 state；supervisor 下轮据此修订并清空 `last_error`。`max_attempts`（CLI `--max-attempts`，默认 3）封顶。
- **final 确定性优先 + LLM 润色**：先拼确定性报告（状态/计划/todos/验证结果/sources），再 LLM 润色；LLM 挂了回退报告。
- **循环与渲染解耦**：节点/子 agent 只 `yield`/`writer(...)` 结构化事件，不打印；CLI 消费渲染。
- **stage-5 集成点与 BashTool 契约（治理外壳核心）**：⚠️ 三处对 spec 的刻意偏离，均在 §2.5 记录并实测：①集成进 `stream_workflow_events`（真图路径）而非 spec 的 stage-1 `stream_agent_events`；②BashTool 保持返回字符串 + 审批走 `approval` 流事件，不改 tool 返回类型（否则牵动 react_steps/verifier 全链）；③checkpoint 用独立 git-dir 快照（不污染被建项目的 `.git`），resume 取粗粒度（改动小、贴合手写文件方案）。approval 正则只在命令边界匹配，`echo pip install` / `pipx` 不误报。
- **stage-6 入口图不直接嵌入主图**：workflow route 在 entry graph 中映射到 END，由 `stream_session_events()` 再调用主 `stream_workflow_events()`。这样 chat 分支可轻量返回，workflow 分支仍完整复用 stage-5 的 approval/checkpoint/trace 外壳，避免把两个图的 checkpoint/trace 生命周期混在一起。
- **session_context 进入分层 memory，而不是作为工具**：session 上下文由 runtime 构造并作为只读 state 字段注入，`build_layered_memory()` 把它放进 working memory；agent 不能写 session，只能通过最终事件由 harness 追加 turn。这样多轮摘要可被 planner/code/verifier 看到，同时避免模型直接改 session 文件。
- **TUI 审批保持 BashTool 契约**：Textual 弹窗只实现 `approval_handler`，返回 `ApprovalDecision`；BashTool 仍返回字符串，审批结果仍经 `approval` 流事件外溢，和 Rich CLI / trace / checkpoint 共用同一协议。
- **2026-07-03 保守整理重构**：大文件只做职责拆分，不改外部行为。`graph/nodes.py` 与 `core/agent.py` 保留兼容 façade；实际实现移动到 focused modules。CLI/TUI 渲染 helper 独立出来，runner、事件协议、session 文件格式、工具 schema、prompt 语义均保持不变。

## 5. 现状（易变 · 最后核验 2026-07-03）

- **Stage-3 已落地并端到端跑通**。新增依赖 `tavily-python`。`pip install -e .` 后 `laoyuclaw "<task>" -w <ws> --max-attempts N`。
- **Stage-4 分层记忆 + 上下文压缩已落地并端到端跑通**（2026-07-02，本会话 Claude 亲验；详见下方实测证据）。
- **Stage-5 approval + checkpoint + trace 已落地并端到端跑通**（2026-07-02，本会话 Claude 亲验）。证据：52 条无 API 单测全过（10 memory + 32 approval + 10 checkpoint/trace；approval 用**真副作用**断言——deny 模式下 `wget --help ; touch RAN_MARKER` 真不生成 RAN_MARKER，证明确实拦截而非贴标签；`echo pip install` / `pipx` 不误报）。**真 API 端到端**（hello 任务，approval=auto/checkpoint=light/trace=on）：跑完 `checkpoint.json`（status=finished@final、git 快照 8b1df56、attempts=1）+ `RECOVERY.md` + `traces/*/trace.json`（node_visits={planner, context_monitor×2, verifier, final}、tool_calls=9、checkpoints=7、dur≈22s）+ `timeline.md` 全部生成；**workspace 内无 `.git`**（独立 git-dir 确认非侵入）；`hello.txt` 内容为 hello（含换行）；`CheckpointManager.load` + `_merge_resume` 粗粒度恢复出 task/attempts/todos。
- **Stage-6 intent router + session + Textual TUI 已落地（2026-07-03，本会话 Codex 实测）**。新增依赖 `textual>=0.86`，本机 `.venv` 实装 `textual 8.2.8`。无 API 单测扩到 58 条并全过：新增覆盖 session.json/SESSION_SUMMARY.md 往返、workspace 最近文件进入 session_context、intent router 低置信/非法 JSON 默认 workflow、entry graph 拓扑、chat 分支 `stream_session_events()` 真实写 user+assistant turn、TUI 模块导入。
- **代码整理重构已完成（2026-07-03，本会话 Codex 实测）**：`graph/nodes.py`/`core/agent.py` 已瘦身为兼容 façade，Graph/Core/CLI/TUI 的实际实现按职责拆分；新增 façade import 测试，锁住旧路径兼容。
- **实测证据（2026-07-01，本会话 Claude 亲验）**：
  - 无 API 确定性单测（自造新输入）：①WebSearchTool 无 key 优雅降级；②Notepad append/read 往返（sandbox 内真写 NOTEPAD.md）；③`merge_todo_updates`（合法/非法 status/未知 id/保序）；④**supervisor 顺序+累加器**（stub 模型发 TodoWrite+CallCode，stub code-agent 断言看到的是本轮新 todos 而非旧 state；回传 merged todos/handoff/summary 正确）——全过。
  - 端到端真调用 API（`python -m Laoyuclaw`，任务 FizzBuzz）：supervisor→codeAgent（真建 fizzbuzz.py、真用 NotepadAppend 记录、TodoUpdate 标进度）→verifier（Grep+NotepadRead 只读审查 + 真跑断言命令）。**attempt 1 真失败**（环境无 `python`、命令 127）→ supervisor **真修订**（改用 `python3`）→ attempt 2 通过 → final。独立复验生成文件：`fizzbuzz(16)` 在 15 处为 `FizzBuzz`、n=1/3 泛化正确——**非硬编码**。这同时首次实测了**真实失败→修订**的 API 全链路。
  - 端到端真调用 API + **真 Tavily 检索**（任务「检索 Tavily API 并生成带来源 URL 的 tavily_facts.py」）：supervisor 发 TodoWriteTool→`CallSearchAgentTool`（handoff→searchAgent 跑 **2 次真 WebSearchTool**，返回真实 answer/results）→`CallCodeAgentTool`（codeAgent 用检索到的真实 URL 建文件 + TodoUpdate + NotepadAppend）→verifier（Grep/Read/NotepadRead 只读 + 真跑断言）→ attempt 1 通过。独立核验：生成文件里 3 个 URL **全部能在检索结果里溯源**（检索均发生在 FileWrite 之前），非模型臆造。
  - 图拓扑：`build_workflow()` 节点 = {planner, verifier, final}（无 actor），边含 verifier→planner 回环与 verifier→final。
  - 图拓扑（stage-4）：`build_workflow()` 节点 = {planner, context_monitor, context_compressor, verifier, final}；planner→context_monitor→(超限→context_compressor)→verifier；verifier→context_monitor 回环；终点经 `context_next_node` 封顶。
  - **Stage-4 实测（2026-07-02，本会话 Claude 亲验）**：10 条无 API 确定性单测（`tests/test_layered_memory.py`，自造新输入：_short_text 截断 / _trim_handoffs 保留最近 6 / build_layered_memory 三层 shape（sources 只留 title+url、handoffs 裁到 6）/ 两个路由表 / monitor stub / compressor stub 断言「模型摘要真落 HISTORY_SUMMARY.md + RemoveMessage 清窗 + 字段截断 + 事件 before/after」/ 回退摘要 / 拓扑）全过。**真 API 端到端**（task「建 hello.txt 内容 hello」，`LAOYU_CONTEXT_TOKEN_LIMIT=200` 强制触发）：monitor tokens=825>200→**真调 DeepSeek 压缩** 825→29、removed 1 msg、写 118B `HISTORY_SUMMARY.md`→verifier passed→final；独立核验 `hello.txt`==`hello`（真实现非硬编码）。
- **环境**：langgraph / langchain-core / langchain-openai / typer / rich / tavily-python 0.7.26 / textual 8.2.8 / Python 3.12.3（venv 在 `.venv/`）。
- git 已初始化；当前主分支 `master`，阶段性 checkpoint commit 作为增量边界。

## 6. 待办 / 下一步

- searchAgent 真实联网路径**已实测通过**（见 §5，2026-07-01）。`TAVILY_API_KEY` 在远端 `~/.bashrc` 导出，非登录/非交互 ssh 不载入——跑需 `bash -ic` 或显式 source。
- ~~分层记忆快照未做~~ **（2026-07-02 完成）**：三层 memory（`graph/memory.py`）+ context_monitor/compressor 已实现并实测（§2.4、§5）。后续可选：真实 400k 上限下压缩少见（图级 messages 小），如需常态压缩需让图累积更多消息或按状态字段体积触发；`HISTORY_SUMMARY.md` 目前每次覆写，可考虑增量/多轮归并。
- **[stage-5 · 2026-07-02] approval 图内触发未做真 API 演示**：审批拦截已用真副作用单测钉死，但「codeAgent 真跑中触发 pip/curl → inline 人工审批 / deny 阻断」的端到端真调演示尚未做（易 flaky）；可用诱导装包的任务 + `--approval-mode deny` 实测 approval_count 与阻断链路。
- **[stage-5 · 2026-07-02] resume 为粗粒度**：从 planner 重入而非回中断节点；精确断点续跑需引入 LangGraph 原生 checkpointer。`--resume` 的完整真跑（恢复后再跑一遍图）本会话未烧 API 验证，仅验证了 load+merge 出正确 inputs。
- **[stage-6 · 2026-07-03] TUI 尚未做真终端交互验收**：当前已做导入和无 API chat/session 路径测试；仍需在真实 terminal 中跑 `laoyuclaw --tui -w <ws>`，人工确认布局、输入提交、审批 modal 键盘快捷键、长事件滚动体验。
- **[stage-6 · 2026-07-03] intent router 真 API 分类未做批量评估**：当前用 stub 单测钉住兜底策略；后续可准备 greetings/概念问答/继续修/运行测试/读文件等样例集，实测 route、reason、confidence 的稳定性。
- pytest 固化上述手测（纯逻辑 + supervisor stub + 图拓扑；API 端到端可选/打标）。
- 验证命令健壮性 Tier-2/3/4（同 stage-2 遗留）：区分「跑不起来(127/cd/pytest 2,5)」vs「断言失败」；verifier 交叉核对退出码与文件；抬高抽象让 planner 只声明验证意图、harness 编译成带正确 cwd 的命令。
- 可选：token/用量统计；各 prompt 调优；stage-1 `stream_agent_events` 与 stage-2 prompt 常量是否标注 legacy 或清理。
- **[stage-4 观察 · 2026-07-02] supervisor 工具路由 bug**：曾把「列目录 / find」这类文件系统操作误派给 searchAgent（它只有 WebSearchTool，不能跑 shell）——白烧一次 API。需在 PLANNER_PROMPT 讲清 searchAgent=联网检索、codeAgent=文件/shell，禁止把文件系统活派给 searchAgent。
- **[stage-4 观察 · 2026-07-02] supervisor 过度重复核对**：一次任务里多条 handoff 是重复「ls/find 确认文件结构」，tool_call 偏高、效率低。可让 codeAgent 交付摘要更明确（建了哪些文件/路由），减少 supervisor 反复往返确认。
```
