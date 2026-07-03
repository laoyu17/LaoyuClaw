"""Stage-4 context monitor and compressor graph nodes."""

from __future__ import annotations

import os

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from ..core.state import RuntimeState
from ..prompts.stage4 import CONTEXT_COMPRESSION_PROMPT
from .common import _msg_text, _model, _parse_json, _todos_text, _writer
from .memory import (
    _short_text,
    _trim_handoffs,
    build_layered_memory,
    format_layered_memory_for_prompt,
    write_history_summary,
)
from .state import CompressionEvent, LaoyuGraphState

DEFAULT_CONTEXT_TOKEN_LIMIT = 400_000


def context_monitor_node(state: LaoyuGraphState) -> dict:
    """Estimate live token footprint and flag whether compression is needed."""
    writer = _writer()
    messages = list(state.get("messages", []) or [])
    memory = build_layered_memory(state, node="context_monitor")
    memory_msg = HumanMessage(content=format_layered_memory_for_prompt(memory))

    limit = int(
        state.get("context_token_limit")
        or os.environ.get("LAOYU_CONTEXT_TOKEN_LIMIT")
        or DEFAULT_CONTEXT_TOKEN_LIMIT
    )
    try:
        token_count = _model(state).get_num_tokens_from_messages(messages + [memory_msg])
    except Exception:  # noqa: BLE001 - token counting must never crash the graph
        text = "".join(_msg_text(m) for m in messages) + memory_msg.content
        token_count = len(text) // 4

    should_compress = token_count > limit
    next_node = state.get("context_next_node", "verifier")
    writer(
        {
            "type": "context_monitor",
            "node": "context_monitor",
            "token_count": token_count,
            "token_limit": limit,
            "should_compress": should_compress,
            "next_node": next_node,
        }
    )
    return {
        "context_token_count": token_count,
        "context_token_limit": limit,
        "context_should_compress": should_compress,
        "context_next_node": next_node,
        "memory_snapshot": memory,
    }


def _deterministic_compression_summary(state: LaoyuGraphState, memory: dict) -> str:
    """Fallback summary so compression always makes progress if the LLM/JSON fails."""
    wm = memory.get("working_memory", {})
    lines = [
        f"Task: {wm.get('task', '')}",
        f"Plan: {wm.get('plan_summary', '')}",
        "Todos:",
        _todos_text(state.get("todos", []) or []),
        f"Latest code summary: {wm.get('code_agent_summary', '')}",
        f"Latest verifier note: {wm.get('verifier_summary', '')}",
        f"Last error: {wm.get('last_error', '')}",
        f"Attempts: {wm.get('attempts', 0)}/{wm.get('max_attempts', 3)}",
    ]
    return "\n".join(lines)


def context_compressor_node(state: LaoyuGraphState) -> dict:
    """Compress context into a compact summary, reset the window, and persist it."""
    writer = _writer()
    runtime: RuntimeState = state["runtime"]
    messages = list(state.get("messages", []) or [])
    memory = build_layered_memory(state, node="context_compressor")

    transcript = (
        "\n\n".join(f"[{type(m).__name__}] {_msg_text(m)}" for m in messages)
        or "(empty transcript)"
    )
    payload = (
        "Message transcript so far:\n"
        + transcript
        + "\n\nLayered memory snapshot:\n"
        + format_layered_memory_for_prompt(memory)
    )

    summary = ""
    try:
        response = _model(state).invoke(
            [
                SystemMessage(content=CONTEXT_COMPRESSION_PROMPT),
                HumanMessage(content=payload),
            ]
        )
        verdict = _parse_json(response.content or "")
        summary = str(verdict.get("summary", "")).strip()
    except Exception:  # noqa: BLE001 - deterministic fallback below
        summary = ""
    if not summary:
        summary = _deterministic_compression_summary(state, memory)

    write_history_summary(runtime, summary)

    research_notes = _short_text(state.get("research_notes", ""), 1600)
    handoffs = _trim_handoffs(state.get("agent_handoffs", []))
    code_agent_summary = _short_text(state.get("code_agent_summary", ""), 1000)

    new_messages = [RemoveMessage(id=REMOVE_ALL_MESSAGES), AIMessage(content=summary)]

    try:
        after_tokens = _model(state).get_num_tokens_from_messages(
            [
                AIMessage(content=summary),
                HumanMessage(content=format_layered_memory_for_prompt(memory)),
            ]
        )
    except Exception:  # noqa: BLE001
        after_tokens = len(summary) // 4

    event: CompressionEvent = {
        "node": "context_compressor",
        "before_tokens": int(state.get("context_token_count", 0) or 0),
        "after_tokens": int(after_tokens),
        "summary_chars": len(summary),
        "removed_messages": len(messages),
    }
    writer({"type": "compression", **event})

    return {
        "messages": new_messages,
        "context_summary": _short_text(summary, 1600),
        "context_token_count": after_tokens,
        "context_should_compress": False,
        "research_notes": research_notes,
        "agent_handoffs": handoffs,
        "code_agent_summary": code_agent_summary,
        "history_summary": summary,
        "compression_events": list(state.get("compression_events", []) or []) + [event],
    }


def context_monitor_route(state: LaoyuGraphState) -> str:
    """After monitoring: finish on success, compress if over budget, else continue."""
    if state.get("passed"):
        return "final"
    if state.get("context_should_compress"):
        return "context_compressor"
    return state.get("context_next_node", "verifier")


def context_compressor_route(state: LaoyuGraphState) -> str:
    """After compressing: go wherever the monitor was originally headed."""
    return state.get("context_next_node", "verifier")
