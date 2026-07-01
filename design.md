# LaoyuClaw 设计文档（design.md）

> 活文档：随代码同步演进，实时更新。本文件是 LaoyuClaw 的**项目真相来源**——意图、架构、设计决策、现状、待办。
> 行为细节以代码为准（函数签名 / 类型 / registry 里的 pydantic schema / 测试）；本文只讲“是什么 / 为什么”，不抄代码细节。

## 1. 目标

学习/实验一个**能自我校验的 coding agent CLI**：给一个自然语言任务，agent 先规划、再执行、再独立验收，验收不过就带着错误信息回去改计划、重试，直到通过或用尽次数。用途是练习 ReAct + 工具调用 + **LangGraph 多节点编排** + DeepSeek。

演进为两个阶段，代码里两条路径共存：

- **Stage-1（单环 ReAct）**：`core/agent.py:stream_agent_events`。最小的 think→act→observe 单循环，保留作简单一次性模式与底层复用。
- **Stage-2（plan/act/verify 图）**：LangGraph 编排的 planner→actor→verifier→final，带失败回环。**当前 CLI 默认走 stage-2**。

## 2. 架构

### 2.1 通用层（两阶段共用）

| 层 | 模块 | 职责 |
|----|------|------|
| CLI | `cli/app.py` | typer 入口 + `rich` 实时渲染工作流事件流（📋 Planner / 🔧 Actor / ✅❌ Verifier / 📝 Final） |
| Provider | `providers/deepseek_provider.py` | `create_model()` 工厂，返回配置好的 `ChatOpenAI`（DeepSeek 兼容端点，思考模式默认开） |
| Tools | `tools/registry.py` + `file_tools.py`/`grep_tool.py`/`bash_tool.py` | 工具实现 + `build_tools(state)`（全量）/ `build_read_only_tools(state)`（只读子集：Read+Grep） |
| Core | `core/state.py`/`core/paths.py` | `RuntimeState`（携带 workspace）+ 路径 sandbox 校验 |
| ReAct 原语 | `core/agent.py:react_steps` | 可复用的 think/act/observe 生成器：invoke→yield 事件→跑工具→回灌 ToolMessage；**就地改** `messages`。actor / verifier 节点都建在它上面 |

### 2.2 Stage-2 图（`graph/`）

```
START → planner → actor → verifier ──(passed | attempts 用尽)──→ final → END
                    ^                        │
                    └──────── (failed) ──────┘
```

| 节点 | 模块 | 职责 |
|------|------|------|
| planner | `graph/nodes.py:planner_node` | 生成/修订计划。`bind_tools([TodoWriteTool])`，模型发**一个 tool call**、其 args 即计划（`plan_summary/todos/acceptance_criteria/verification_commands`），从 tool call 里读出（工具本身不执行）；失败重来时用 `last_error` 修订 |
| actor | `graph/nodes.py:actor_node` | `build_tools(state)+TodoUpdateTool`，跑 `react_steps`（≤10 环）实现计划；`TodoUpdateTool` 把状态更新写进 sink，节点末尾并回 `todos` |
| verifier | `graph/nodes.py:verifier_node` | 只读 agent（Read+Grep）独立审查 + **另外真跑** `verification_commands`（subprocess 收退出码）。`passed = LLM 判定 AND 所有命令退出码 0` |
| final | `graph/nodes.py:final_node` | 把结构化结果拼成确定性报告，再用 `FINAL_PROMPT` 让 LLM 润色成散文；LLM 失败则回退确定性报告 |

- **状态**：`graph/state.py:LaoyuGraphState`（`TypedDict, total=False`）。只有 `messages` 用 `add_messages` reducer 合并，其余键被节点返回值覆盖。`TodoItem/VerificationResult/VerificationCheck` 定义在同文件。
- **路由**：`graph/nodes.py:verifier_route` —— `passed`→final；`attempts>=max_attempts`→final；否则→planner。
- **prompts**：`prompts/stage2.py` 集中放 4 个 system prompt + 各节点的 human 模板（`*_TEMPLATE`），便于统一评审措辞。
- **提示词工具**：`tools/todo_tools.py`——`TodoWriteTool`（planner 结构化输出载体）/`TodoUpdateTool`（actor 进度记录，closure 写 sink）。

**事件协议**（`core/agent.py:stream_workflow_events` 消费 `graph.stream(stream_mode=["updates","custom"])` 后再 yield 统一事件给 CLI）：
- 节点内每步经 `get_stream_writer()` 发 `custom` 事件：`ai_message`/`tool_call`/`tool_result`（带 `node` 标签）、`plan`、`actor_summary`、`verdict`。
- `final_answer`（含 `passed`）从 `updates` 流里 final 节点的 delta 取。

## 3. 工具契约（详见各模块 docstring 与 registry 的 pydantic schema）

| 工具 | 参数 | 行为 |
|------|------|------|
| FileReadTool | `file_path, offset, limit` | 读文件，`cat -n` 风格；先做 sandbox 路径检查 |
| FileWriteTool | `file_path, content` | 创建/覆写；自动建父目录 |
| FileEditTool | `file_path, old_text, new_text` | 唯一匹配才替换；0 次或多次匹配均报错 |
| GrepTool | `pattern, path, glob, head_limit, ignore_case` | 正则递归搜索，返回 `relpath:lineno:line` |
| BashTool | `command, timeout_seconds` | workspace 内执行 shell，带超时；捕获 stdout+stderr+退出码 |
| TodoWriteTool | `plan_summary, todos, acceptance_criteria, verification_commands` | planner 专用，结构化输出计划（不真执行） |
| TodoUpdateTool | `id, status, note` | actor 标记单个 todo 进度 |

## 4. 关键设计决策

- **Sandbox / State 注入 / Key 加载 / 思考模式**：见 stage-1 既有决策（未变）。所有路径经 `resolve_in_workspace` 校验；`functools.partial` 把 `RuntimeState` 闭进工具；`$DEEPSEEK_API_KEY` 优先；思考模式默认 `effort=high`。
- **planner 用 tool call 做结构化输出**：`bind_tools([TodoWriteTool])` 后**只 invoke 一次**读 tool call 的 args——单轮、不回灌，**天然绕开** DeepSeek「含 tool_calls 后续轮必须回传 reasoning_content 否则 400」的坑。模型没发 tool call 时回退解析 content 里的 JSON（`_parse_json` 容错 ```json 围栏 / 裸 {...}）。
- **verifier 的双重判定（抗演示造假的核心）**：`passed = LLM 判定 AND verification_commands 全部退出码 0`。LLM 只读审查（Read+Grep，不能改），客观执行由 planner 给出的命令真跑（subprocess 收 exit code）决定。因此 planner 被要求至少给一条**会因失败而非零退出**的验证命令。这样“通过”有客观依据，不是模型自说自话。
- **验证命令的执行上下文归 harness（Tier-1 修复，2026-07-01）**：`verification_commands` 已由 `_run_verification` 用 `cwd=workspace` 跑，所以命令**只能相对路径、不得 `cd`/绝对路径**。这与既有「模型不能控制 workspace」决策同源——planner 写裸 shell 是个口子，模型常自造 `/workspace` 绝对路径导致 `cd` 失败(退出 2)、`&&` 短路、python 根本没跑，从而**每次 attempt 都假失败、烧光重试预算**（实测 Conway GoL 任务：代码 23 测试全过，却被判 3 次失败）。修法两层:①`nodes.py:_sanitize_command` 在边界**剥掉开头的绝对路径 `cd /… &&|;`**（相对 cd 保留;把 planner 输出当不可信输入,同 `_parse_json`/`_normalize_todos` 思路）;②`PLANNER_PROMPT` + `PlanArgs.verification_commands` 写明该约定,与 actor 对齐。prompt 求听话、规范化强制兜底,两者都要。
- **actor 只回写轻量 summary 到共享 `messages`**：actor 的 ReAct 子循环用**本地** messages 跑（含 tool/reasoning 往返），只把一条 `AIMessage(summary)` 并回共享 state——跨 attempt 不重放 tool_calls/reasoning_content，规避 400，也避免历史无限膨胀。
- **失败回环 + 修订**：verifier 失败把 `last_error`（含失败命令与 verifier 的 `recommended_next_instruction`）写回 state；planner 下轮据此修订并清空 `last_error`。`max_attempts`（CLI `--max-attempts`，默认 3）封顶。
- **final 确定性优先 + LLM 润色**：先拼确定性报告（状态/计划/todos/验证结果），再 LLM 润色；LLM 挂了回退报告，保证总有输出、事实不丢。
- **循环与渲染解耦**：节点只 `yield`/`writer(...)` 结构化事件，不打印；CLI 消费渲染。换前端无需改图。

## 5. 现状（易变 · 最后核验 2026-07-01）

- **Stage-2 已落地并端到端跑通**。`pip install -e .`（新增依赖 `langgraph>=1.0`）后 `laoyuclaw "<task>" -w <ws> --max-attempts N`。
- **实测证据（2026-07-01，本会话 Claude 亲验）**：
  - 纯逻辑单测（自造新输入）：`verifier_route` 三分支、`_parse_json` 容错、`_normalize_todos`（非法 status→pending / 补 id）、`_merge_todo_updates`、`_run_verification`（真退出码 0/3/7 + stdout/stderr）全过。
  - 端到端真调用 API：任务「写 prime.py（is_prime/primes_up_to）并保证 primes_up_to(20)==[...]」→ planner→actor→verifier（只读 grep 审查 + 真跑 `python -c "assert ..."` 退出 0）→ final，**attempt 1 通过**。独立复验生成文件：91 正确判非素、97 判素、`primes_up_to` 泛化正确——**非硬编码**。
  - 图拓扑确定性测试（stub 节点）：fail attempt1→`last_error` 确实到达 planner→revise→attempt2 pass→final；`max_attempts` 封顶时失败也强制进 final。
- **环境**：langgraph 1.2.7 / langchain 1.3.11 / langchain-core 1.4.8 / langchain-openai 1.3.3 / typer / rich / Python 3.12.3。
- git 尚未初始化。

## 6. 待办 / 下一步

- pytest 固化上述手测（纯逻辑 + 图拓扑；API 端到端可选/打标）。
- 尚未实测**真实失败→修订**的 API 全链路（happy path 一次就过；回环仅用 stub 验证）。可造一个易错任务观察真修订。
- **验证命令健壮性的 Tier-2/3/4（未做）**：②区分「跑不起来(infra 错误:127/cd 失败/pytest 2,5)」vs「跑了但断言失败」,前者不该当代码失败、不该烧预算;③verifier 用 Read+Grep 交叉核对退出码与实际文件,矛盾则报 infra 问题;④抬高抽象——planner 只声明验证意图,harness 编译成带正确 cwd 的命令,让 LLM 彻底不碰环境细节。
- 可选：verifier 只读工具是否加受限 bash；token/用量统计；planner/verifier prompt 调优；stage-1 `stream_agent_events` 是否保留或标注为 legacy。
