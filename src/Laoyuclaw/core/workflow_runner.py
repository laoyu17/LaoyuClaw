"""Stage-5 workflow runner with approval, checkpoint, trace, and resume."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Iterator

from ..providers.deepseek_provider import DEFAULT_MODEL
from .checkpoint import CheckpointManager
from .state import RuntimeState, create_runtime
from .trace import TraceRecorder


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
        "plan_summary",
        "todos",
        "acceptance_criteria",
        "verification_commands",
        "research_notes",
        "sources",
        "code_agent_summary",
        "history_summary",
        "attempts",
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
    """Run the main graph with approval + checkpoint + trace wrappers."""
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
