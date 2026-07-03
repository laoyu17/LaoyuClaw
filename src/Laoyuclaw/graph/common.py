"""Shared helpers for LaoyuClaw graph nodes."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from langgraph.config import get_stream_writer

from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from .memory import format_layered_memory_for_prompt
from .state import LaoyuGraphState, TodoItem, VerificationResult

_CLIP = 4000


def _writer() -> Callable[[dict], Any]:
    """Return the stream writer, or a no-op when not streaming."""
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 - outside a streaming run
        return lambda *_a, **_k: None


def _model(state: LaoyuGraphState, **kwargs):
    return create_model(
        model=state.get("model", DEFAULT_MODEL),
        reasoning_effort=state.get("reasoning_effort", "high"),
        **kwargs,
    )


def _clip(text: str | None) -> str:
    text = text or ""
    return text if len(text) <= _CLIP else text[:_CLIP] + "\n... (truncated)"


def _msg_text(message: Any) -> str:
    """Best-effort plain text of a message's content (str or content-block list)."""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", part.get("content", ""))))
            else:
                parts.append(str(part))
        return " ".join(parts)
    return str(content or "")


def _memory_section(memory: dict) -> str:
    """Render the layered memory to splice into a node's HumanMessage."""
    return (
        "Layered memory (assembled by the runtime — fixed rules, live working "
        "memory, and the durable history/notepad store):\n"
        + format_layered_memory_for_prompt(memory)
    )


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "(none)"


def _todos_text(todos: list[TodoItem]) -> str:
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


def _sources_text(sources: list[dict]) -> str:
    if not sources:
        return "(none)"
    return "\n".join(f"- {s.get('title', '')}: {s.get('url', '')}" for s in sources)


def _results_text(results: list[VerificationResult]) -> str:
    if not results:
        return "(none run yet)"
    lines = []
    for r in results:
        tag = "ok" if r["ok"] else f"FAIL(exit={r['exit_code']})"
        lines.append(f"$ {r['command']} -> {tag}")
    return "\n".join(lines)


def _parse_json(text: str) -> dict:
    """Best-effort parse of a JSON object out of an LLM message."""
    if not text:
        return {}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return {}
