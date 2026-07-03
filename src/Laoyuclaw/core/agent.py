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
from .checkpoint import CheckpointManager
from .session import (
    append_assistant_turn,
    append_user_turn,
    build_session_context,
    load_or_create_session,
    save_session,
)
from .state import RuntimeState, create_runtime
from .trace import TraceRecorder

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


def _base_inputs(
    task: str | None,
    runtime: RuntimeState,
    max_attempts: int,
    model: str,
    reasoning_effort: str,
    *,
    session_id: str | None = None,
    session_turn: int = 0,
    session_context: str = "",
) -> dict[str, Any]:
    """Fresh initial graph state (single source of truth for the input shape)."""
    token_limit = int(os.environ.get("LAOYU_CONTEXT_TOKEN_LIMIT", 400_000))
    return {
        "task": task or "",
        "runtime": runtime,
        "messages": [],
        "session_id": session_id or uuid.uuid4().hex[:12],
        "session_turn": session_turn,
        "session_context": session_context,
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


def _merge_resume(inputs: dict, data: dict) -> dict:
    """Overlay a saved checkpoint payload onto fresh inputs (coarse resume)."""
    for key in (
        "plan_summary", "todos", "acceptance_criteria", "verification_commands",
        "research_notes", "sources", "code_agent_summary", "history_summary", "attempts",
    ):
        if data.get(key) not in (None, "", [], {}):
            inputs[key] = data[key]
    if not inputs.get("task"):
        inputs["task"] = data.get("task", "")
    inputs["session_turn"] = data.get("attempts", 0)
    inputs["context_summary"] = data.get("history_summary", "")
    return inputs


_CHECKPOINT_EVENT_TYPES = {"plan", "verdict", "compression", "approval", "code_summary"}


def _custom_event_needs_checkpoint(event: dict) -> bool:
    """Whether a custom event is worth a strict-mode checkpoint of its own."""
    return event.get("type") in _CHECKPOINT_EVENT_TYPES


def stream_workflow_events(
    task: str | None,
    *,
    workspace: str | Path | None = None,
    max_attempts: int = 3,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
    approval_mode: str = "inline",
    approval_handler=None,
    checkpoint_mode: str = "light",
    trace_mode: str = "on",
    resume_workspace: str | Path | None = None,
    session_id: str | None = None,
    session_turn: int = 0,
    session_context: str = "",
) -> Iterator[dict]:
    """Stage-5 entry point: run the graph with approval + checkpoint + trace.

    Yields the same UI event stream as before (plan / handoff / tool_* / verdict /
    final_answer / ...) plus, when enabled, ``approval`` / ``checkpoint_saved`` /
    ``resume`` / ``trace_saved`` events (the CLI ignores the ones it does not
    render). Pass ``resume_workspace`` to coarse-resume a prior run: prior
    plan/todos/history are restored and the graph re-enters from ``planner``.
    """
    # Local import breaks the import cycle (graph.nodes imports react_steps here).
    from ..graph.workflow import build_workflow

    resumed = resume_workspace is not None
    ws = resume_workspace if resumed else workspace
    if ws is None:
        raise ValueError("stream_workflow_events needs a workspace or resume_workspace")

    runtime = create_runtime(
        ws,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        checkpoint_mode=checkpoint_mode,
        trace_mode=trace_mode,
        resume_from=ws if resumed else None,
    )
    inputs = _base_inputs(
        task,
        runtime,
        max_attempts,
        model,
        reasoning_effort,
        session_id=session_id,
        session_turn=session_turn,
        session_context=session_context,
    )

    resume_event = None
    if resumed:
        data = CheckpointManager.load(runtime)
        inputs = _merge_resume(inputs, data)
        resume_event = {
            "type": "resume",
            "workspace": str(runtime.workspace),
            "task": inputs["task"],
            "attempts": inputs.get("attempts", 0),
            "git_commit": data.get("git_commit"),
        }

    app = build_workflow()
    manager = CheckpointManager(runtime, task=inputs["task"])
    trace = TraceRecorder(runtime, task=inputs["task"])
    trace.start(inputs, resumed=resumed, resume_event=resume_event)
    if resume_event:
        yield resume_event

    current_state: dict = dict(inputs)
    latest_node = "start"
    started_ev = manager.save(current_state, status="started", latest_node="start")
    if started_ev:
        trace.record_custom_event(started_ev)

    try:
        for mode, chunk in app.stream(inputs, stream_mode=["values", "updates", "custom"]):
            if mode == "values":
                current_state = chunk
            elif mode == "custom":
                trace.record_custom_event(chunk)
                if manager.mode == "strict" and _custom_event_needs_checkpoint(chunk):
                    ev = manager.save(
                        current_state, status="running", latest_node=latest_node, event=chunk
                    )
                    if ev:
                        trace.record_custom_event(ev)
                        yield ev
                yield chunk
            elif mode == "updates":
                trace.record_graph_update(chunk)
                for node, delta in chunk.items():
                    latest_node = node
                    if node == "final" and "final_answer" in delta:
                        yield {
                            "type": "final_answer",
                            "content": delta.get("final_answer", ""),
                            "passed": delta.get("passed", False),
                        }
                ev = manager.save(current_state, status="running", latest_node=latest_node)
                if ev:
                    trace.record_custom_event(ev)
                    yield ev
    except KeyboardInterrupt:
        manager.save(current_state, status="interrupted", latest_node=latest_node)
        tev = trace.end(status="interrupted", latest_node=latest_node, final_state=current_state)
        if tev:
            yield tev
        raise

    finished_ev = manager.save(current_state, status="finished", latest_node=latest_node)
    if finished_ev:
        trace.record_custom_event(finished_ev)
    tev = trace.end(status="finished", latest_node=latest_node, final_state=current_state)
    if tev:
        yield tev


def stream_session_events(
    task: str,
    *,
    session_workspace: str | Path | None = None,
    workspace: str | Path | None = None,
    max_attempts: int = 3,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
    approval_mode: str = "inline",
    approval_handler=None,
    checkpoint_mode: str = "light",
    trace_mode: str = "on",
) -> Iterator[dict]:
    """Stage-6 multi-turn entry point with intent routing and session memory.

    The entry graph decides whether the latest user message is lightweight chat
    or a workspace workflow. Chat returns immediately without tools. Workflow
    delegates to :func:`stream_workflow_events` and receives the same session
    context through graph state / layered memory.
    """
    from ..graph.workflow import build_entry_workflow

    ws = ensure_workspace(session_workspace or workspace or Path("./laoyuclaw_workspace"))
    session = load_or_create_session(ws)
    user_turn = append_user_turn(session, task or "")
    session = save_session(ws, session)
    session_context = build_session_context(ws, session)
    session_id = str(session.get("session_id", ""))

    yield {
        "type": "session",
        "session_id": session_id,
        "turn": user_turn,
        "workspace": str(ws),
    }

    runtime = create_runtime(
        ws,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        checkpoint_mode=checkpoint_mode,
        trace_mode=trace_mode,
    )
    entry_inputs = _base_inputs(
        task,
        runtime,
        max_attempts,
        model,
        reasoning_effort,
        session_id=session_id,
        session_turn=user_turn,
        session_context=session_context,
    )
    entry_state = build_entry_workflow().invoke(entry_inputs)
    route = entry_state.get("intent_route") or "workflow"
    if route != "chat":
        route = "workflow"

    yield {
        "type": "intent_route",
        "route": route,
        "reason": entry_state.get("intent_reason", ""),
        "confidence": entry_state.get("intent_confidence", 0.0),
        "session_id": session_id,
        "turn": user_turn,
    }

    if route == "chat":
        content = entry_state.get("final_answer") or entry_state.get("chat_response") or ""
        append_assistant_turn(
            session, turn=user_turn, route="chat", content=content, summary=content
        )
        save_session(ws, session)
        yield {
            "type": "final_answer",
            "content": content,
            "passed": True,
            "route": "chat",
            "session_id": session_id,
            "turn": user_turn,
        }
        return

    final = ""
    passed = False
    for event in stream_workflow_events(
        task,
        workspace=ws,
        max_attempts=max_attempts,
        model=model,
        reasoning_effort=reasoning_effort,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        checkpoint_mode=checkpoint_mode,
        trace_mode=trace_mode,
        session_id=session_id,
        session_turn=user_turn,
        session_context=session_context,
    ):
        if event.get("type") == "final_answer":
            final = event.get("content", "")
            passed = bool(event.get("passed", False))
        yield event

    append_assistant_turn(
        session, turn=user_turn, route="workflow", content=final, summary=final
    )
    save_session(ws, session)
    yield {
        "type": "session_saved",
        "session_id": session_id,
        "turn": user_turn,
        "route": "workflow",
        "passed": passed,
    }
