"""ReAct primitives and the workflow driver.

This module exposes:

- ``react_steps`` — the reusable think/act/observe loop. It invokes a bound
  model, runs any tool calls, feeds results back, and *yields* structured
  events. It mutates the passed ``messages`` list in place so the caller keeps
  the full transcript. The supervisor node, its specialist sub-agents
  (``agents/``), and the verifier node all build on it.
- ``stream_agent_events`` — the stage-1 single-loop agent (kept for the simple
  one-shot mode / tests), built on ``react_steps``.
- ``stream_workflow_events`` — the stage-3 entry point: it runs the compiled
  planner(supervisor)→verifier→final graph and re-yields unified events for a UI.

Event shapes (stage-1 / low level):
    {"type": "ai_message",   "content": str}
    {"type": "tool_call",    "name": str, "args": dict}
    {"type": "tool_result",  "name": str, "result": dict}
    {"type": "final_answer", "content": str}
"""

from __future__ import annotations

import json
import os
import uuid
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

# Kept for the stage-1 single-loop mode. Workflow prompts live in prompts/.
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


def react_steps(
    agent: Any,
    tool_map: dict[str, StructuredTool],
    messages: list[BaseMessage],
    *,
    max_loops: int = 10,
) -> Iterator[dict]:
    """Drive a ReAct loop over ``messages`` (mutated in place), yielding events.

    Yields ``ai_message`` / ``tool_call`` / ``tool_result`` events. Stops when
    the model returns no tool calls or after ``max_loops`` iterations. Does not
    yield ``final_answer`` — the caller decides how to conclude.
    """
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


def stream_agent_events(
    task: str,
    *,
    workspace: str | Path,
    max_loops: int = 10,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
) -> Iterator[dict]:
    """Stage-1 single-loop ReAct agent: think/act until done, then summarise.

    Kept for the simple one-shot path and tests; the multi-node workflow uses
    :func:`stream_workflow_events`.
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
    for event in react_steps(agent, tool_map, messages, max_loops=max_loops):
        if event["type"] == "ai_message":
            last_ai_content = event["content"] or last_ai_content
        yield event

    yield {"type": "final_answer", "content": last_ai_content}


def stream_workflow_events(
    task: str,
    *,
    workspace: str | Path,
    max_attempts: int = 3,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
) -> Iterator[dict]:
    """Stage-3 entry point: run the supervisor→verify→final graph, yield events.

    Unified events for a UI:
        {"type": "plan", "node": "planner", plan_summary, todos, ...}
        {"type": "handoff", "node": "planner", from_agent, to_agent, instruction}
        {"type": "tool_call" / "tool_result" / "ai_message", "node": ...}
        {"type": "search_results", "node": "searchAgent", queries, sources}
        {"type": "code_summary", "node": "codeAgent", "content": str}
        {"type": "supervisor_summary", "node": "planner", "content": str}
        {"type": "verdict", "node": "verifier", passed, reason, checks, ...}
        {"type": "final_answer", "content": str, "passed": bool}
    """
    # Local import breaks the import cycle (graph.nodes imports react_steps here).
    from ..graph.workflow import build_workflow

    runtime = RuntimeState(workspace=ensure_workspace(workspace))
    app = build_workflow()
    # Context budget: explicit arg-less default, overridable via env.
    token_limit = int(os.environ.get("LAOYU_CONTEXT_TOKEN_LIMIT", 400_000))
    inputs: dict[str, Any] = {
        "task": task,
        "runtime": runtime,
        "messages": [],
        "session_id": uuid.uuid4().hex[:12],
        "session_turn": 0,
        "todos": [],
        "research_notes": "",
        "sources": [],
        "agent_handoffs": [],
        "code_agent_summary": "",
        "context_token_limit": token_limit,
        "context_should_compress": False,
        "context_next_node": "verifier",
        "compression_events": [],
        "history_summary": "",
        "attempts": 0,
        "max_attempts": max_attempts,
        "model": model,
        "reasoning_effort": reasoning_effort,
    }

    for mode, chunk in app.stream(inputs, stream_mode=["updates", "custom"]):
        if mode == "custom":
            # Per-step events written by nodes via get_stream_writer().
            yield chunk
        elif mode == "updates":
            # Node-level state deltas; surface the final answer here.
            for node, delta in chunk.items():
                if node == "final" and "final_answer" in delta:
                    yield {
                        "type": "final_answer",
                        "content": delta.get("final_answer", ""),
                        "passed": delta.get("passed", False),
                    }
