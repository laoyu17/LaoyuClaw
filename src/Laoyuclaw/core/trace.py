"""Execution tracing: per-run event log + stats under the workspace.

``TraceRecorder`` consumes the same custom/graph events the workflow already
streams and writes, to ``<workspace>/.laoyuclaw/traces/<trace_id>/``:

- ``events.jsonl`` — one JSON object per event (full log).
- ``trace.json``   — a stats overview (node visits, tool/approval/handoff/
  compression/checkpoint counts, timings) plus a head/tail slice of the timeline.
- ``timeline.md``  — a human-readable timeline summary.

The timeline is sliced (first 20 + last 80, middle omitted) so a very long run
does not produce an unreadable file. Modes: ``on`` (default) / ``off``.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_TRACE_MODES = {"on", "off"}
DEFAULT_TRACE_MODE = "on"

TRACE_DIRNAME = ".laoyuclaw"
TIMELINE_HEAD = 20
TIMELINE_TAIL = 80


def normalize_trace_mode(mode: str | None) -> str:
    """Return a valid trace mode; unknown values fall back to ``on``."""
    if mode in VALID_TRACE_MODES:
        return mode  # type: ignore[return-value]
    return DEFAULT_TRACE_MODE


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timeline_line(event: dict) -> str:
    """One compact human-readable line for a streamed event."""
    t = event.get("type", "?")
    node = event.get("node", "")
    if t == "tool_call":
        return f"tool_call {node}:{event.get('name', '')}"
    if t == "tool_result":
        res = event.get("result") or {}
        tag = "error" if isinstance(res, dict) and "error" in res else "ok"
        return f"tool_result {node}:{event.get('name', '')} [{tag}]"
    if t == "approval":
        return f"approval {event.get('mode', '')} approved={event.get('approved')} ({event.get('risk_reason', '')})"
    if t == "handoff":
        return f"handoff {event.get('from_agent', '')}->{event.get('to_agent', '')}"
    if t == "plan":
        return f"plan revised={event.get('revised', False)} todos={len(event.get('todos', []) or [])}"
    if t == "verdict":
        return f"verdict passed={event.get('passed')} attempt={event.get('attempts')}"
    if t == "compression":
        return f"compression {event.get('before_tokens')}->{event.get('after_tokens')} tok"
    if t == "checkpoint_saved":
        return f"checkpoint_saved {event.get('status', '')}@{node} git={event.get('git_commit') or '-'}"
    if t == "context_monitor":
        return f"context_monitor tokens={event.get('token_count')} compress={event.get('should_compress')}"
    if t in ("graph_update",):
        return f"node {event.get('node', '')}"
    return f"{t} {node}".strip()


class TraceRecorder:
    """Records one workflow run's events and writes trace artifacts on ``end``."""

    def __init__(self, runtime, task: str = "") -> None:
        self.workspace: Path = runtime.workspace
        self.mode = normalize_trace_mode(getattr(runtime, "trace_mode", "on"))
        self.trace_id = getattr(runtime, "trace_id", None) or f"trace-{uuid.uuid4().hex[:8]}"
        self.task = task
        self.root = self.workspace / TRACE_DIRNAME / "traces" / self.trace_id

        self.node_visits: dict[str, int] = {}
        self.tool_calls = 0
        self.failed_tool_calls = 0
        self.approval_count = 0
        self.checkpoint_count = 0
        self.handoff_count = 0
        self.compression_count = 0

        self._events: list[dict] = []
        self._timeline: list[str] = []
        self._started_at: float | None = None
        self._started_iso = ""

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def _log(self, event: dict) -> None:
        self._events.append(event)
        self._timeline.append(_timeline_line(event))

    def start(self, inputs: dict, *, resumed: bool = False, resume_event: dict | None = None) -> None:
        if not self.enabled:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._started_at = time.time()
        self._started_iso = _now_iso()
        self._log(
            {
                "type": "run_start",
                "ts": self._started_iso,
                "trace_id": self.trace_id,
                "task": self.task,
                "resumed": resumed,
                "attempts": inputs.get("attempts", 0),
                "max_attempts": inputs.get("max_attempts", 3),
            }
        )
        if resume_event:
            self._log(resume_event)

    def record_custom_event(self, event: dict) -> None:
        if not self.enabled:
            return
        t = event.get("type")
        if t == "tool_call":
            self.tool_calls += 1
        elif t == "tool_result":
            res = event.get("result") or {}
            if isinstance(res, dict) and "error" in res:
                self.failed_tool_calls += 1
        elif t == "approval":
            if event.get("requires_approval"):
                self.approval_count += 1
        elif t == "handoff":
            self.handoff_count += 1
        elif t == "compression":
            self.compression_count += 1
        elif t == "checkpoint_saved":
            self.checkpoint_count += 1
        self._log(event)

    def record_graph_update(self, chunk: dict) -> None:
        if not self.enabled:
            return
        for node in chunk.keys():
            self.node_visits[node] = self.node_visits.get(node, 0) + 1
            self._log({"type": "graph_update", "node": node, "ts": _now_iso()})

    def end(self, *, status: str, latest_node: str | None, final_state: dict) -> dict | None:
        if not self.enabled:
            return None
        ended_at = time.time()
        duration_ms = int((ended_at - (self._started_at or ended_at)) * 1000)

        # events.jsonl
        with (self.root / "events.jsonl").open("w", encoding="utf-8") as fh:
            for ev in self._events:
                fh.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")

        total = len(self._timeline)
        head = self._timeline[:TIMELINE_HEAD]
        tail = self._timeline[-TIMELINE_TAIL:] if total > TIMELINE_HEAD else []
        omitted = max(0, total - TIMELINE_HEAD - len(tail))

        trace = {
            "trace_id": self.trace_id,
            "task": self.task,
            "status": status,
            "latest_node": latest_node,
            "started_at": self._started_iso,
            "ended_at": _now_iso(),
            "duration_ms": duration_ms,
            "passed": final_state.get("passed", False),
            "attempts": final_state.get("attempts", 0),
            "node_visits": self.node_visits,
            "tool_calls": self.tool_calls,
            "failed_tool_calls": self.failed_tool_calls,
            "approval_count": self.approval_count,
            "checkpoint_count": self.checkpoint_count,
            "handoff_count": self.handoff_count,
            "compression_count": self.compression_count,
            "event_count": total,
            "timeline_head": head,
            "timeline_tail": tail,
            "timeline_omitted": omitted,
        }
        (self.root / "trace.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        (self.root / "timeline.md").write_text(self._render_timeline(trace), encoding="utf-8")
        return {"type": "trace_saved", "trace_id": self.trace_id, "path": str(self.root / "trace.json")}

    def _render_timeline(self, trace: dict) -> str:
        lines = [
            f"# Trace {self.trace_id}",
            "",
            f"- task: {self.task}",
            f"- status: {trace['status']} (latest node: {trace['latest_node']})",
            f"- duration: {trace['duration_ms']} ms  ·  events: {trace['event_count']}",
            f"- node_visits: {trace['node_visits']}",
            f"- tool_calls: {trace['tool_calls']} (failed {trace['failed_tool_calls']})  ·  "
            f"approvals: {trace['approval_count']}  ·  handoffs: {trace['handoff_count']}  ·  "
            f"compressions: {trace['compression_count']}  ·  checkpoints: {trace['checkpoint_count']}",
            "",
            "## Timeline",
        ]
        lines += [f"{i + 1:>3}. {ln}" for i, ln in enumerate(trace["timeline_head"])]
        if trace["timeline_omitted"]:
            lines.append(f"    ... {trace['timeline_omitted']} events omitted ...")
        base = trace["event_count"] - len(trace["timeline_tail"])
        lines += [f"{base + i + 1:>3}. {ln}" for i, ln in enumerate(trace["timeline_tail"])]
        return "\n".join(lines) + "\n"
