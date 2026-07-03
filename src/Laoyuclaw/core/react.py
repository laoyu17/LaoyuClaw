"""Reusable ReAct primitives shared by the workflow and specialist agents."""

from __future__ import annotations

import json
from typing import Any, Iterator

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import StructuredTool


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


def react_steps(
    agent: Any,
    tool_map: dict[str, StructuredTool],
    messages: list[BaseMessage],
    *,
    max_loops: int = 10,
) -> Iterator[dict]:
    """Drive a ReAct loop over ``messages`` (mutated in place), yielding events."""
    for _ in range(max_loops):
        response = agent.invoke(messages)
        messages.append(response)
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
