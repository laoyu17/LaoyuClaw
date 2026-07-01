# LaoyuClaw 设计文档（design.md）

> 活文档：随代码同步演进，实时更新。本文件是 LaoyuClaw 的**项目真相来源**——意图、架构、设计决策、现状、待办。
> 行为细节以代码为准（函数签名 / 类型 / registry 里的 pydantic schema / 测试）；本文只讲“是什么 / 为什么”，不抄代码细节。

## 1. 目标

最小可用的 **ReAct coding agent CLI**：给一个自然语言任务，模型在一个 sandbox 工作区里反复「思考 → 调用工具 → 观察」直到完成。用途是学习 ReAct + 工具调用 + DeepSeek 的实践。

## 2. 架构

| 层 | 模块 | 职责 |
|----|------|------|
| CLI | `cli/app.py` | typer 入口 + 用 `rich` 实时渲染 agent 事件流 |
| Agent | `core/agent.py` | ReAct 事件流生成器 `stream_agent_events` + `ACTOR_PROMPT` + `execute_tool` |
| Provider | `providers/deepseek_provider.py` | `create_model()` 工厂，返回配置好的 `ChatOpenAI`（DeepSeek 兼容端点） |
| Tools | `tools/registry.py` + `file_tools.py` / `grep_tool.py` / `bash_tool.py` | 工具实现 + `build_tools(state)` 包成 `StructuredTool` |
| Core | `core/state.py` / `core/paths.py` | `RuntimeState`（携带 workspace）+ 路径 sandbox 校验 |

**数据流**：CLI → `stream_agent_events(task, workspace=..., max_loops=...)`。生成器内部：`ensure_workspace` → `RuntimeState` → `build_tools(state)` → `model.bind_tools(tools)` → ReAct loop（`invoke` → `yield ai_message` → 无 tool_calls 则 break → 否则逐个 `yield tool_call`、`execute_tool`、回灌 `ToolMessage`、`yield tool_result`）→ 结束 `yield final_answer`。

**事件协议**（解耦循环与渲染，便于 CLI/TUI/web 复用）：
- `{"type": "ai_message", "content": str}` — 每轮模型输出（中间态）
- `{"type": "tool_call", "name": str, "args": dict}`
- `{"type": "tool_result", "name": str, "result": dict}` — `result` 为 `{"output": str}` 或 `{"error": str}`
- `{"type": "final_answer", "content": str}` — 最后一条 AI 内容

CLI 渲染 `tool_call / tool_result / final_answer` 三类；`ai_message` 是中间态不单独打印（最终结论由 `final_answer` 给出，避免重复）。

## 3. 工具契约（详见各模块 docstring 与 registry 的 pydantic schema）

| 工具 | 参数 | 行为 |
|------|------|------|
| FileReadTool | `file_path, offset, limit` | 读文件，`cat -n` 风格;先做 sandbox 路径检查 |
| FileWriteTool | `file_path, content` | 创建/覆写;自动建父目录 |
| FileEditTool | `file_path, old_text, new_text` | 唯一匹配才替换;0 次或多次匹配均报错 |
| GrepTool | `pattern, path, glob, head_limit, ignore_case` | 正则递归搜索，返回 `relpath:lineno:line` |
| BashTool | `command, timeout_seconds` | workspace 内执行 shell，带超时;捕获 stdout+stderr+退出码 |

## 4. 关键设计决策

- **Sandbox**：所有路径经 `resolve_in_workspace` 解析符号链接 / `..` 后校验是否在 workspace 内，越界抛 `PathSecurityError`。这是“工具操作限制在 workspace 内”的唯一事实来源。
- **State 注入**：用 `functools.partial` 把 `RuntimeState` 闭包进工具函数，模型看不到也无法控制 `workspace` 参数（避免模型越权指定工作区）。
- **DeepSeek 思考模式（默认开启，effort=high）**：`DeepSeekAPI使用.md` 警告“含 tool_calls 的轮次，后续轮次必须回传 `reasoning_content` 否则 400”。**实测结论**：langchain_openai 1.3.x 能正确往返 `reasoning_content`，多轮工具调用未触发 400;`cli/app.py:_carry_reasoning` 作为额外保险保留。
- **Key 加载**：`$DEEPSEEK_API_KEY` 优先，否则从 cwd / 本文件向上查找 `deepseekAPI.md` 提取 `sk-...`;绝不硬编码。
- **CLI UX**：用 `typer.run(main)` 实现无子命令的 `laoyuclaw <task>`;workspace 默认 `./laoyuclaw_workspace` 且自动创建。`rich` 渲染：工具调用一行(青色)、结果用 panel、最终答案绿色 panel。
- **循环与渲染解耦**：核心循环是 `core/agent.py` 的生成器,只 `yield` 结构化事件、不打印;渲染层(CLI)消费事件。换前端(TUI/web)无需改循环。
- **ToolMessage 内容**：工具结果以 `json.dumps({"output"/"error": ...})` 回灌给模型,结构化、稳定可解析。

## 5. 现状（易变 · 最后核验 2026-06-30）

- 已落地并**端到端跑通**。venv 在 `REACT/LaoyuClaw/.venv`，`pip install -e .` 后用 `laoyuclaw "<task>" -w <ws>` 运行。
- **实测证据**：
  - 工具单测全过：write→read→edit（重复匹配正确报错）→grep→bash;`../` 逃逸被拦截;`sleep 5 timeout=1` 正确超时。
  - 端到端 ①「创建 hello.py 并运行」→ FileWriteTool→BashTool 两轮，输出 `hello from laoyuclaw`。
  - 端到端 ②「grep 找含 laoyuclaw 的文件再读首行」→ GrepTool→FileReadTool 两轮，正确返回。
  - 端到端 ③（事件流 + rich）「创建 calc.py(add 函数)并运行确认输出 5」→ FileWriteTool→BashTool,`tool_call/tool_result/final_answer` 事件正确流式渲染,输出 5。
- **环境**：langchain 1.3.11 / langchain_openai 1.3.3 / typer 0.26.8 / rich / pydantic 2.13.4 / Python 3.12.3。
- git 尚未初始化。

## 6. 待办 / 下一步

- pytest 单测固化（目前是手测脚本）。
- 可选增强：流式输出、token 用量统计、更多工具。
