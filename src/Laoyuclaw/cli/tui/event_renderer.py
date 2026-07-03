"""Event rendering helpers for the Textual TUI."""

from __future__ import annotations

import json
from typing import Any

from rich.markup import escape
from textual.widgets import RichLog, Static

MAX_EVENT_PREVIEW = 1200


def render_tui_event(app: Any, event: dict) -> None:
    """Render one agent event into the TUI widgets."""
    etype = event.get("type", "")
    log = app.query_one("#events", RichLog)

    if etype == "session":
        app.session_id = str(event.get("session_id", "-"))
        app.turn = int(event.get("turn", 0) or 0)
        short = app.session_id.split("-")[0] if app.session_id else "-"
        app.sub_title = f"session: {short}"
        app.query_one("#status", Static).update(
            f"session: {short}  turn: {app.turn}  workspace: {app.workspace}"
        )
        return

    if etype == "intent_route":
        log.write(
            "[bold cyan]Intent[/bold cyan] "
            f"{_markup(event.get('route'))} "
            f"({float(event.get('confidence', 0.0) or 0.0):.2f}) "
            f"[dim]{_markup(event.get('reason', ''))}[/dim]"
        )
        return

    if etype in {"plan", "plan_snapshot"}:
        render_plan(app, event)
        return

    if etype == "handoff":
        log.write(
            "[bold magenta]Handoff[/bold magenta] "
            f"{_markup(event.get('from_agent'))} -> {_markup(event.get('to_agent'))} "
            f"[dim]{_markup(_clip(event.get('instruction', ''), 240))}[/dim]"
        )
        return

    if etype == "tool_call":
        args = _clip(json.dumps(event.get("args", {}), ensure_ascii=False), 300)
        log.write(
            "[bold cyan]Tool[/bold cyan] "
            f"{_markup(event.get('node', ''))}.{_markup(event.get('name', ''))} "
            f"[dim]{_markup(args)}[/dim]"
        )
        return

    if etype == "tool_result":
        result = event.get("result", {})
        style = "red" if isinstance(result, dict) and "error" in result else "green"
        log.write(f"[{style}]Result[/{style}] {_markup(event.get('name', ''))}")
        preview = _tool_result_preview(result)
        if preview:
            log.write(f"[dim]{_markup(preview)}[/dim]")
        return

    if etype == "approval":
        mark = "approved" if event.get("approved") else "denied"
        style = "green" if event.get("approved") else "red"
        log.write(
            f"[{style}]Approval {mark}[/{style}] "
            f"{_markup(event.get('risk_reason', ''))}: "
            f"{_markup(_clip(event.get('command', ''), 160))}"
        )
        return

    if etype == "checkpoint_saved":
        log.write(
            "[dim]Checkpoint "
            f"{_markup(event.get('status'))}@{_markup(event.get('node'))} "
            f"git={_markup(event.get('git_commit') or '-')}[/dim]"
        )
        return

    if etype == "trace_saved":
        log.write(f"[dim]Trace saved: {_markup(event.get('path'))}[/dim]")
        return

    if etype == "verdict":
        style = "green" if event.get("passed") else "red"
        log.write(
            f"[{style}]Verifier passed={event.get('passed')}[/{style}] "
            f"[dim]{_markup(_clip(event.get('reason', ''), 300))}[/dim]"
        )
        return

    if etype == "final_answer":
        log.write("[bold green]Assistant[/bold green]")
        log.write(_markup(_clip(event.get("content", ""), MAX_EVENT_PREVIEW)))
        return

    if etype == "error":
        log.write(f"[bold red]Error:[/bold red] {_markup(event.get('content', ''))}")
        return

    if etype in {"code_summary", "supervisor_summary"} and event.get("content"):
        log.write(f"[dim]{_markup(etype)}: {_markup(_clip(event.get('content', ''), 500))}[/dim]")


def render_plan(app: Any, event: dict) -> None:
    todos = event.get("todos", []) or []
    parts = ["[Plan]"]
    if event.get("plan_summary"):
        parts.append(str(event.get("plan_summary")))
    if todos:
        status_icon = {
            "completed": "✅",
            "in_progress": "🔄",
            "blocked": "⛔",
            "pending": "⬜",
        }
        bits = []
        for todo in todos:
            icon = status_icon.get(todo.get("status", "pending"), "⬜")
            bits.append(f"{todo.get('id', '?')} {icon} {todo.get('content', '')}")
        parts.append("  ".join(bits))
    app.query_one("#plan", Static).update("\n".join(parts))


def _clip(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _markup(value: Any) -> str:
    return escape("" if value is None else str(value))


def _tool_result_preview(result: Any) -> str:
    if not isinstance(result, dict):
        return _clip(result, MAX_EVENT_PREVIEW)
    if "error" in result:
        return _clip(result["error"], MAX_EVENT_PREVIEW)
    output = result.get("output", "")
    if isinstance(output, (dict, list)):
        return _clip(json.dumps(output, ensure_ascii=False), MAX_EVENT_PREVIEW)
    return _clip(output, MAX_EVENT_PREVIEW)
