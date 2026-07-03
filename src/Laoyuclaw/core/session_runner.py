"""Stage-6 multi-turn session runner with intent routing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ..providers.deepseek_provider import DEFAULT_MODEL
from .paths import ensure_workspace
from .session import (
    append_assistant_turn,
    append_user_turn,
    build_session_context,
    load_or_create_session,
    save_session,
)
from .state import create_runtime
from .workflow_runner import _base_inputs, stream_workflow_events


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
    """Multi-turn entry point: route chat locally or delegate to the workflow."""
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
