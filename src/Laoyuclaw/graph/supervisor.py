"""Supervisor planner node and specialist-agent delegation tools."""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..agents.code_agent import run_code_agent
from ..agents.search_agent import run_search_agent
from ..core.react import react_steps
from ..prompts.stage3 import (
    PLANNER_PROMPT,
    SUPERVISE_REVISE_TEMPLATE,
    SUPERVISE_TEMPLATE,
)
from ..tools.todo_tools import TODO_STATUSES, build_todo_write_tool
from .common import (
    _clip,
    _memory_section,
    _model,
    _sources_text,
    _todos_text,
    _writer,
)
from .memory import build_layered_memory, memory_event
from .state import AgentHandoff, LaoyuGraphState, TodoItem

SUPERVISOR_MAX_LOOPS = 8


def _normalize_todos(raw: list) -> list[TodoItem]:
    todos: list[TodoItem] = []
    for i, item in enumerate(raw or [], start=1):
        if not isinstance(item, dict):
            continue
        status = item.get("status", "pending")
        if status not in TODO_STATUSES:
            status = "pending"
        todos.append(
            TodoItem(
                id=str(item.get("id") or f"t{i}"),
                content=str(item.get("content", "")),
                status=status,
                note=str(item.get("note", "")),
            )
        )
    return todos


class CallAgentArgs(BaseModel):
    """Argument schema for the CallSearchAgentTool / CallCodeAgentTool."""

    instruction: str = Field(
        description="A clear, self-contained instruction for the specialist agent."
    )


def _supervisor_delegation_tools(
    state: LaoyuGraphState, writer: Callable[[dict], Any], work: dict
) -> list[StructuredTool]:
    """Build delegation tools closed over the shared work accumulator."""

    def _call_search(instruction: str) -> str:
        writer(
            {
                "type": "handoff",
                "node": "planner",
                "from_agent": "planner",
                "to_agent": "searchAgent",
                "instruction": instruction,
            }
        )
        sub_state = {
            **state,
            "research_notes": work["research_notes"],
            "sources": work["sources"],
            "todos": work["todos"],
        }
        result = run_search_agent(sub_state, instruction, writer=writer)
        summary = result.get("summary", "")
        note = f"### Research: {instruction}\n{summary}".strip()
        work["research_notes"] = (
            (work["research_notes"] + "\n\n" + note).strip()
            if work["research_notes"]
            else note
        )
        for src in result.get("sources", []):
            if src not in work["sources"]:
                work["sources"].append(src)
        work["handoffs"].append(
            AgentHandoff(
                from_agent="planner",
                to_agent="searchAgent",
                instruction=instruction,
                result=summary[:500],
            )
        )
        srcs = _sources_text(result.get("sources", []))
        return (
            summary + (f"\n\nSources:\n{srcs}" if result.get("sources") else "")
        ) or "(no findings)"

    def _call_code(instruction: str) -> str:
        writer(
            {
                "type": "handoff",
                "node": "planner",
                "from_agent": "planner",
                "to_agent": "codeAgent",
                "instruction": instruction,
            }
        )
        sub_state = {
            **state,
            "todos": work["todos"],
            "plan_summary": work["plan_summary"],
            "acceptance_criteria": work["acceptance_criteria"],
            "verification_commands": work["verification_commands"],
            "research_notes": work["research_notes"],
            "sources": work["sources"],
        }
        result = run_code_agent(sub_state, instruction, writer=writer)
        work["todos"] = result.get("todos", work["todos"])
        work["code_agent_summary"] = result.get("summary", "")
        work["handoffs"].append(
            AgentHandoff(
                from_agent="planner",
                to_agent="codeAgent",
                instruction=instruction,
                result=result.get("summary", "")[:500],
            )
        )
        return result.get("summary", "") or "(code agent produced no summary)"

    search_tool = StructuredTool.from_function(
        func=_call_search,
        name="CallSearchAgentTool",
        description="Delegate web/document research to searchAgent (pass a focused instruction).",
        args_schema=CallAgentArgs,
    )
    code_tool = StructuredTool.from_function(
        func=_call_code,
        name="CallCodeAgentTool",
        description="Delegate file/code implementation to codeAgent (pass a concrete instruction).",
        args_schema=CallAgentArgs,
    )
    return [search_tool, code_tool]


def planner_node(state: LaoyuGraphState) -> dict:
    writer = _writer()
    task = state["task"]
    last_error = state.get("last_error", "")
    revising = bool(state.get("todos")) and bool(last_error)

    work: dict[str, Any] = {
        "plan_summary": state.get("plan_summary", "") or "",
        "todos": list(state.get("todos", []) or []),
        "acceptance_criteria": list(state.get("acceptance_criteria", []) or []),
        "verification_commands": list(state.get("verification_commands", []) or []),
        "research_notes": state.get("research_notes", "") or "",
        "sources": list(state.get("sources", []) or []),
        "handoffs": list(state.get("agent_handoffs", []) or []),
        "code_agent_summary": state.get("code_agent_summary", "") or "",
    }

    tools = [build_todo_write_tool(), *_supervisor_delegation_tools(state, writer, work)]
    tool_map = {t.name: t for t in tools}
    agent = _model(state).bind_tools(tools)

    if revising:
        human = SUPERVISE_REVISE_TEMPLATE.format(
            task=task,
            plan_summary=work["plan_summary"],
            todos=_todos_text(work["todos"]),
            last_error=last_error,
            research_notes=_clip(work["research_notes"]) or "(none)",
        )
    else:
        human = SUPERVISE_TEMPLATE.format(task=task)

    memory = build_layered_memory(state, node="planner")
    writer(memory_event(memory, node="planner"))
    human = f"{human}\n\n{_memory_section(memory)}"
    messages = [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=human)]

    last_ai = ""
    for event in react_steps(agent, tool_map, messages, max_loops=SUPERVISOR_MAX_LOOPS):
        if event["type"] == "ai_message":
            last_ai = event["content"] or last_ai
        elif event["type"] == "tool_call" and event["name"] == "TodoWriteTool":
            plan = event.get("args", {}) or {}
            work["plan_summary"] = str(plan.get("plan_summary", work["plan_summary"]))
            new_todos = _normalize_todos(plan.get("todos", []))
            if new_todos:
                work["todos"] = new_todos
            new_ac = [str(x) for x in plan.get("acceptance_criteria", [])]
            if new_ac:
                work["acceptance_criteria"] = new_ac
            new_vc = [str(x) for x in plan.get("verification_commands", [])]
            if new_vc:
                work["verification_commands"] = new_vc
            writer(
                {
                    "type": "plan",
                    "node": "planner",
                    "revised": revising,
                    "plan_summary": work["plan_summary"],
                    "todos": work["todos"],
                    "acceptance_criteria": work["acceptance_criteria"],
                    "verification_commands": work["verification_commands"],
                }
            )
        writer({**event, "node": "planner"})

    writer({"type": "supervisor_summary", "node": "planner", "content": last_ai})
    return {
        "plan_summary": work["plan_summary"],
        "todos": work["todos"],
        "acceptance_criteria": work["acceptance_criteria"],
        "verification_commands": work["verification_commands"],
        "research_notes": work["research_notes"],
        "sources": work["sources"],
        "agent_handoffs": work["handoffs"],
        "code_agent_summary": work["code_agent_summary"],
        "last_error": "",
        "context_next_node": "verifier",
        "messages": [AIMessage(content=f"[planner] {last_ai}")],
    }
