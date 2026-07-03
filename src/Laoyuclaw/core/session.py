"""Multi-turn session storage for LaoyuClaw.

The session layer is deliberately small and file-backed. It stores recent user /
assistant turns under ``<workspace>/.laoyuclaw/session/`` and builds a bounded
context string for the stage-6 intent router and chat responder. Workflow runs
also receive the same context through layered memory.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SESSION_ROOT = ".laoyuclaw/session"
SESSION_FILE = "session.json"
SESSION_SUMMARY_FILE = "SESSION_SUMMARY.md"
MAX_SESSION_CONTEXT = 7000
MAX_TURN_CONTENT = 4000
MAX_STORED_TURNS = 80

_EXCLUDED_DIRS = {".git", ".laoyuclaw", ".venv", "venv", "__pycache__"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session_dir(workspace: Path) -> Path:
    return Path(workspace).expanduser().resolve() / SESSION_ROOT


def _new_session() -> dict:
    now = _now_iso()
    return {
        "session_id": str(uuid.uuid4()),
        "turn_index": 0,
        "recent_turns": [],
        "created_at": now,
        "updated_at": now,
    }


def _clip(text: Any, limit: int) -> str:
    text = "" if text is None else str(text)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n... (truncated)"


def _normalise_session(data: dict | None) -> dict:
    if not isinstance(data, dict):
        return _new_session()
    fresh = _new_session()
    session = {
        "session_id": str(data.get("session_id") or fresh["session_id"]),
        "turn_index": int(data.get("turn_index") or 0),
        "recent_turns": list(data.get("recent_turns") or []),
        "created_at": str(data.get("created_at") or fresh["created_at"]),
        "updated_at": str(data.get("updated_at") or fresh["updated_at"]),
    }
    session["recent_turns"] = session["recent_turns"][-MAX_STORED_TURNS:]
    return session


def load_or_create_session(workspace: Path) -> dict:
    """Load ``session.json`` from ``workspace`` or return a fresh session dict."""
    path = _session_dir(workspace) / SESSION_FILE
    if not path.exists():
        return _new_session()
    try:
        return _normalise_session(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError):
        return _new_session()


def append_user_turn(session: dict, content: str) -> int:
    """Record user input and return its turn number."""
    turn = int(session.get("turn_index", 0) or 0) + 1
    session["turn_index"] = turn
    session.setdefault("recent_turns", []).append(
        {
            "turn": turn,
            "role": "user",
            "content": _clip(content, MAX_TURN_CONTENT),
            "timestamp": _now_iso(),
        }
    )
    session["updated_at"] = _now_iso()
    session["recent_turns"] = session["recent_turns"][-MAX_STORED_TURNS:]
    return turn


def append_assistant_turn(
    session: dict, *, turn: int, route: str, content: str, summary: str = ""
) -> None:
    """Record an assistant reply for ``turn`` using route ``chat`` or ``workflow``."""
    next_turn = int(session.get("turn_index", 0) or 0) + 1
    session["turn_index"] = next_turn
    session.setdefault("recent_turns", []).append(
        {
            "turn": next_turn,
            "role": "assistant",
            "route": route,
            "content": _clip(content, MAX_TURN_CONTENT),
            "summary": _clip(summary or content, 1200),
            "reply_to": turn,
            "timestamp": _now_iso(),
        }
    )
    session["updated_at"] = _now_iso()
    session["recent_turns"] = session["recent_turns"][-MAX_STORED_TURNS:]


def _workspace_files(workspace: Path, *, limit: int = 30) -> list[dict]:
    root = Path(workspace).expanduser().resolve()
    files: list[dict] = []
    if not root.exists():
        return files
    for path in root.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(root)
        if any(part in _EXCLUDED_DIRS for part in rel.parts):
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append({"path": str(rel), "size": stat.st_size, "mtime": stat.st_mtime})
    files.sort(key=lambda item: item["mtime"], reverse=True)
    return files[:limit]


def _render_summary(session: dict, workspace: Path) -> str:
    turns = session.get("recent_turns", [])[-10:]
    lines = [
        "# LaoyuClaw Session Summary",
        "",
        f"- session_id: {session.get('session_id', '')}",
        f"- turn_index: {session.get('turn_index', 0)}",
        f"- updated_at: {session.get('updated_at', '')}",
        "",
        "## Recent Turns",
    ]
    if not turns:
        lines.append("(none)")
    for item in turns:
        role = item.get("role", "")
        route = f" [{item.get('route')}]" if item.get("route") else ""
        summary = item.get("summary") or item.get("content", "")
        lines.append(f"- turn {item.get('turn')}: {role}{route}: {_clip(summary, 500)}")

    lines += ["", "## Recent Workspace Files"]
    files = _workspace_files(workspace)
    if not files:
        lines.append("(none)")
    for item in files:
        lines.append(f"- {item['path']} ({item['size']}B)")
    return "\n".join(lines) + "\n"


def save_session(workspace: Path, session: dict) -> dict:
    """Persist ``session.json`` and regenerate ``SESSION_SUMMARY.md``."""
    session = _normalise_session(session)
    session["updated_at"] = _now_iso()
    root = _session_dir(workspace)
    root.mkdir(parents=True, exist_ok=True)
    (root / SESSION_FILE).write_text(
        json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (root / SESSION_SUMMARY_FILE).write_text(
        _render_summary(session, Path(workspace)), encoding="utf-8"
    )
    return session


def build_session_context(workspace: Path, session: dict | None = None) -> str:
    """Build bounded context for intent routing, chat, and workflow memory."""
    session = _normalise_session(session or load_or_create_session(workspace))
    lines = [
        "Session:",
        f"- session_id: {session.get('session_id', '')}",
        f"- turn_index: {session.get('turn_index', 0)}",
        "",
        "Recent workspace files:",
    ]
    files = _workspace_files(workspace)
    if not files:
        lines.append("- (none)")
    for item in files:
        lines.append(f"- {item['path']} ({item['size']}B)")

    lines += ["", "Recent conversation:"]
    turns = session.get("recent_turns", [])[-10:]
    if not turns:
        lines.append("- (none)")
    for item in turns:
        role = item.get("role", "")
        route = f"/{item.get('route')}" if item.get("route") else ""
        summary = item.get("summary") or item.get("content", "")
        lines.append(
            f"- turn {item.get('turn')} {role}{route}: {_clip(summary, 900)}"
        )

    return _clip("\n".join(lines), MAX_SESSION_CONTEXT)
