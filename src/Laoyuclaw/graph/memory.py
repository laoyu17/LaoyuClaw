"""Layered memory assembly for the LaoyuClaw workflow (stage-4).

Three layers, all assembled by the runtime and never exposed as agent-writable
tools:

1. **Rules layer** (:data:`RULES_LAYER`) — fixed operating rules.
2. **Working memory** — the live task state that changes every node / attempt
   (task, plan, todos, research notes, handoffs, last error, ...).
3. **History-summary store** — durable, compressed context read off disk
   (``NOTEPAD.md`` durable notes + ``HISTORY_SUMMARY.md`` compressed history)
   plus the in-state ``context_summary`` and the most recent
   ``compression_events``.

``build_layered_memory`` snapshots a :class:`~..graph.state.LaoyuGraphState` into
this structure; ``format_layered_memory_for_prompt`` renders it as JSON to splice
into a node's HumanMessage. Long fields are clipped with ``_short_text`` and the
delegation trail is trimmed with ``_trim_handoffs`` so the payload stays bounded
as a run grows — that same bounded payload is what ``context_monitor_node``
weighs to decide when to compress.

This module only *reads* the workspace (NOTEPAD.md / HISTORY_SUMMARY.md) through
``resolve_in_workspace`` sandboxing; ``context_compressor_node`` is the only
writer of HISTORY_SUMMARY.md (via :func:`write_history_summary`).
"""

from __future__ import annotations

import json
from typing import Any

from ..core.paths import resolve_in_workspace
from ..core.state import RuntimeState

# Keep in sync with tools/notepad_tools.NOTEPAD_FILE (single durable-notes file).
NOTEPAD_FILE = "NOTEPAD.md"
HISTORY_SUMMARY_FILE = "HISTORY_SUMMARY.md"


# --------------------------------------------------------------------------- #
# Layer 1: fixed rules
# --------------------------------------------------------------------------- #
RULES_LAYER: dict[str, Any] = {
    "scope": "workspace",
    "storage": "internal",
    "rules": [
        "Work inside the current workspace only.",
        "Use paths relative to the workspace; do not prefix paths with workspace/.",
        "Keep durable task context outside the raw messages transcript when possible.",
        "Treat TODO.md as working plan state, NOTEPAD.md as durable notes, and "
        "HISTORY_SUMMARY.md as compressed history.",
        "Do not expose memory write tools to agents; layered memory is assembled "
        "by the runtime.",
    ],
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _short_text(text: Any, limit: int) -> str:
    """Clip ``text`` to ``limit`` chars, appending an ellipsis when truncated."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if limit <= 0:
        return "..." if text else ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _trim_handoffs(handoffs: Any, keep: int = 6) -> list[dict]:
    """Keep only the most recent ``keep`` supervisor→specialist handoffs."""
    items = list(handoffs or [])
    return items[-keep:]


# --------------------------------------------------------------------------- #
# workspace-file access (durable layer on disk)
# --------------------------------------------------------------------------- #
def _read_workspace_file(runtime: RuntimeState, filename: str) -> dict[str, Any]:
    path = resolve_in_workspace(runtime.workspace, filename)
    if not path.exists():
        return {"exists": False, "content": ""}
    text = path.read_text(encoding="utf-8")
    return {"exists": bool(text.strip()), "content": text}


def read_notepad(runtime: RuntimeState) -> dict[str, Any]:
    """Return ``{"exists": bool, "content": str}`` for NOTEPAD.md."""
    return _read_workspace_file(runtime, NOTEPAD_FILE)


def read_history_summary(runtime: RuntimeState) -> dict[str, Any]:
    """Return ``{"exists": bool, "content": str}`` for HISTORY_SUMMARY.md."""
    return _read_workspace_file(runtime, HISTORY_SUMMARY_FILE)


def write_history_summary(runtime: RuntimeState, text: str) -> str:
    """Persist the compressed history to HISTORY_SUMMARY.md (overwrite)."""
    path = resolve_in_workspace(runtime.workspace, HISTORY_SUMMARY_FILE)
    path.write_text(text or "", encoding="utf-8")
    return HISTORY_SUMMARY_FILE


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def build_layered_memory(state: dict, *, node: str = "graph") -> dict[str, Any]:
    """Snapshot ``state`` into the three-layer memory structure.

    ``node`` tags which node the snapshot was assembled for (planner / codeAgent
    / verifier / context_monitor / ...) so a consumer can see the vantage point.
    """
    runtime: RuntimeState = state["runtime"]
    notepad = read_notepad(runtime)
    history = read_history_summary(runtime)
    # Prefer the in-state history_summary (freshest), fall back to disk.
    history_summary = state.get("history_summary", "") or history.get("content", "")

    working_memory = {
        "node": node,
        "task": state.get("task", ""),
        "session_id": state.get("session_id", ""),
        "session_turn": state.get("session_turn", state.get("attempts", 0)),
        "session_context": _short_text(state.get("session_context", ""), 2600),
        "plan_summary": state.get("plan_summary", ""),
        "todos": state.get("todos", []),
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "verification_commands": state.get("verification_commands", []),
        "research_notes": _short_text(state.get("research_notes", ""), 1600),
        "sources": [
            {"title": s.get("title", ""), "url": s.get("url", "")}
            for s in (state.get("sources", []) or [])
        ],
        "agent_handoffs": _trim_handoffs(state.get("agent_handoffs", [])),
        "code_agent_summary": _short_text(state.get("code_agent_summary", ""), 1000),
        "verifier_summary": _short_text(state.get("verifier_summary", ""), 1000),
        "last_error": _short_text(state.get("last_error", ""), 1400),
        "attempts": state.get("attempts", 0),
        "max_attempts": state.get("max_attempts", 3),
    }

    history_summary_store = {
        "history_path": HISTORY_SUMMARY_FILE,
        "history_exists": history.get("exists", False),
        "history_summary": _short_text(history_summary, 2200),
        "notepad_path": NOTEPAD_FILE,
        "notepad_exists": notepad.get("exists", False),
        "notepad": _short_text(notepad.get("content", ""), 1800),
        "context_summary": _short_text(state.get("context_summary", ""), 1600),
        "compression_events": list(state.get("compression_events", []) or [])[-3:],
    }

    return {
        "rules": dict(RULES_LAYER),
        "working_memory": working_memory,
        "history_summary_store": history_summary_store,
    }


def format_layered_memory_for_prompt(memory: dict) -> str:
    """Render a layered-memory snapshot as pretty JSON for a HumanMessage."""
    return json.dumps(memory, ensure_ascii=False, indent=2, default=str)


def memory_event(memory: dict, *, node: str) -> dict[str, Any]:
    """Build the ``custom`` stream event that surfaces a memory snapshot to the UI."""
    return {"type": "memory", "node": node, "memory": memory}
