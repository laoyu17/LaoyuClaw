"""codeAgent: a focused implementation specialist.

``run_code_agent`` runs a ReAct loop with the full workspace toolset plus
TodoUpdateTool and the NOTEPAD tools, executes the supervisor's instruction,
marks todo progress, and returns the merged todos and a concise summary.

The layered-memory snapshot spliced into its prompt is assembled by
``graph/memory.build_layered_memory`` (rules + working memory + durable
history/notepad store), replacing the earlier research-notes-only stub. See
design.md §stage-4.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

from ..core.react import react_steps
from ..core.state import RuntimeState
from ..graph.memory import (
    build_layered_memory,
    format_layered_memory_for_prompt,
    memory_event,
)
from ..prompts.stage3 import CODE_AGENT_PROMPT, CODE_AGENT_TEMPLATE
from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from ..tools.notepad_tools import build_notepad_append_tool, build_notepad_read_tool
from ..tools.registry import build_tools
from ..tools.todo_tools import build_todo_update_tool, merge_todo_updates


def _noop_writer(*_a: Any, **_k: Any) -> None:
    return None


def _model(state: dict):
    return create_model(
        model=state.get("model", DEFAULT_MODEL),
        reasoning_effort=state.get("reasoning_effort", "high"),
    )


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "(none)"


def _todos_text(todos: list[dict]) -> str:
    if not todos:
        return "(none)"
    lines = []
    for t in todos:
        note = f" — {t['note']}" if t.get("note") else ""
        lines.append(
            f"[{t.get('status', 'pending')}] {t.get('id', '?')}: "
            f"{t.get('content', '')}{note}"
        )
    return "\n".join(lines)


def run_code_agent(
    state: dict,
    instruction: str,
    *,
    writer: Callable[[dict], Any] | None = None,
    max_loops: int = 10,
) -> dict:
    """Run the implementation sub-agent for one supervisor instruction.

    Returns ``{ok, summary, todos, messages, tool_events}``. ``todos`` is the
    state's todo list merged with the in_progress/completed/blocked updates the
    agent recorded via TodoUpdateTool.
    """
    writer = writer or _noop_writer
    runtime: RuntimeState = state["runtime"]

    updates_sink: list[dict] = []
    tools = build_tools(runtime) + [
        build_todo_update_tool(updates_sink),
        build_notepad_append_tool(runtime),
        build_notepad_read_tool(runtime),
    ]
    tool_map = {t.name: t for t in tools}
    agent = _model(state).bind_tools(tools)

    memory = build_layered_memory(state, node="codeAgent")
    writer(memory_event(memory, node="codeAgent"))

    human = CODE_AGENT_TEMPLATE.format(
        task=state.get("task", ""),
        instruction=instruction,
        plan_summary=state.get("plan_summary", ""),
        todos=_todos_text(state.get("todos", []) or []),
        acceptance=_bullets(state.get("acceptance_criteria", []) or []),
        commands=_bullets(state.get("verification_commands", []) or []),
        memory=format_layered_memory_for_prompt(memory),
    )
    messages = [SystemMessage(content=CODE_AGENT_PROMPT), HumanMessage(content=human)]

    last_ai = ""
    tool_events: list[dict] = []
    for event in react_steps(agent, tool_map, messages, max_loops=max_loops):
        if event["type"] == "ai_message":
            last_ai = event["content"] or last_ai
        elif event["type"] == "tool_result":
            tool_events.append({"name": event["name"], "result": event.get("result")})
        writer({**event, "node": "codeAgent"})

    merged = merge_todo_updates(state.get("todos", []) or [], updates_sink)
    writer({"type": "code_summary", "node": "codeAgent", "content": last_ai})
    return {
        "ok": True,
        "summary": last_ai,
        "todos": merged,
        "messages": messages,
        "tool_events": tool_events,
    }
