"""The ReAct loop, exposed as a stream of events.

``stream_agent_events`` drives the actor node: it asks the model what to do,
runs any tool calls, feeds results back, and repeats. Instead of printing, it
*yields* structured events so any front-end (CLI, TUI, web) can render them.

Event shapes:
    {"type": "ai_message",   "content": str}
    {"type": "tool_call",    "name": str, "args": dict}
    {"type": "tool_result",  "name": str, "result": dict}
    {"type": "final_answer", "content": str}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool

from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from ..tools.registry import build_tools
from .paths import ensure_workspace
from .state import RuntimeState

ACTOR_PROMPT = """You are the actor node in LaoyuClaw's ReAct workflow.

You implement the user's task using tools. Work inside the workspace only.

Rules:
- Use FileWriteTool for new files.
- Use FileReadTool before editing existing files.
- Use FileEditTool for focused edits.
- Use BashTool to run commands and test results.
- BashTool already runs inside the workspace. Use relative paths, never "cd /workspace".
- End with a concise summary of files changed and commands run.
"""


def execute_tool(tool_map: dict[str, StructuredTool], call: dict) -> dict[str, Any]:
    """Run one tool call and return a JSON-serialisable result dict."""
    name = call.get("name", "")
    args = call.get("args", {}) or {}
    tool = tool_map.get(name)
    if tool is None:
        return {"error": f"unknown tool: {name}"}
    try:
        output = tool.invoke(args)
        return {"output": output}
    except Exception as exc:  # noqa: BLE001 - surface tool failure back to the model
        return {"error": f"{type(exc).__name__}: {exc}"}


def stream_agent_events(
    task: str,
    *,
    workspace: str | Path,
    max_loops: int = 10,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
) -> Iterator[dict]:
    """Run the ReAct loop for ``task``, yielding events as they happen.

    Args:
        task: Natural-language task for the agent.
        workspace: Directory that bounds every tool operation (auto-created).
        max_loops: Hard cap on think/act iterations.
        model: DeepSeek model id.
        reasoning_effort: Thinking effort ("high" or "max").

    Yields:
        Event dicts (see module docstring).
    """
    state = RuntimeState(workspace=ensure_workspace(workspace))
    tools = build_tools(state)
    tool_map = {t.name: t for t in tools}
    agent = create_model(model=model, reasoning_effort=reasoning_effort).bind_tools(tools)

    messages: list[BaseMessage] = [
        SystemMessage(content=ACTOR_PROMPT),
        HumanMessage(content=task),
    ]
    last_ai_content = ""

    for _ in range(max_loops):
        response = agent.invoke(messages)
        messages.append(response)
        last_ai_content = response.content or last_ai_content
        yield {"type": "ai_message", "content": response.content or ""}

        tool_calls = response.tool_calls
        if not tool_calls:
            break

        for call in tool_calls:
            name = call["name"]
            args = call.get("args", {}) or {}
            yield {"type": "tool_call", "name": name, "args": args}

            result = execute_tool(tool_map, call)
            messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=call["id"],
                )
            )
            yield {"type": "tool_result", "name": name, "result": result}

    yield {"type": "final_answer", "content": last_ai_content}
