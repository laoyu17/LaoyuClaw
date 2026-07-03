"""Textual multi-turn TUI for LaoyuClaw."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.containers import Container
from textual.message import Message
from textual.widgets import Footer, Header, Input, RichLog, Static

from ...core.agent import stream_session_events
from ...core.approval import ApprovalDecision, ApprovalRequest
from ...providers.deepseek_provider import DEFAULT_MODEL
from .approval import ApprovalGate, ApprovalModal, ApprovalRequestedMessage
from .logo import render_logo

MAX_EVENT_PREVIEW = 1200


class AgentEventMessage(Message):
    """Message carrying one streamed agent event from a worker thread."""

    def __init__(self, event: dict) -> None:
        super().__init__()
        self.event = event


class LaoyuClawTuiApp(App[None]):
    """Textual app with plan, event stream, approval modal, and multi-turn input."""

    CSS = """
    LaoyuClawTuiApp {
        background: $surface;
    }

    #main {
        height: 1fr;
        padding: 0 1;
    }

    #logo {
        height: 8;
        content-align: center middle;
    }

    #status {
        height: 1;
        color: $text-muted;
    }

    #plan {
        height: 6;
        border: round $primary;
        padding: 0 1;
        margin: 1 0 0 0;
        overflow-y: auto;
    }

    #events {
        height: 1fr;
        border: round $panel;
        padding: 0 1;
        margin: 1 0;
    }

    #input {
        margin-bottom: 1;
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+l", "clear_events", "Clear"),
    ]

    def __init__(
        self,
        *,
        workspace: str | Path,
        initial_task: str | None = None,
        model: str = DEFAULT_MODEL,
        reasoning_effort: str = "high",
        max_attempts: int = 3,
        approval_mode: str = "inline",
        checkpoint_mode: str = "light",
        trace_mode: str = "on",
    ) -> None:
        super().__init__()
        self.workspace = Path(workspace).expanduser().resolve()
        self.initial_task = initial_task
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_attempts = max_attempts
        self.approval_mode = approval_mode
        self.checkpoint_mode = checkpoint_mode
        self.trace_mode = trace_mode
        self.session_id = "-"
        self.turn = 0
        self._active = False
        self._logo_frame = 0
        self.title = "LaoyuClaw"
        self.sub_title = "session: -"

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(id="main"):
            yield Static(render_logo(0), id="logo")
            yield Static("session: -  workspace: " + str(self.workspace), id="status")
            yield Static("[Plan] waiting for input", id="plan")
            yield RichLog(id="events", markup=True, wrap=True, highlight=True)
            yield Input(placeholder="Message LaoyuClaw", id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(Input).focus()
        self.set_interval(0.45, self._tick_logo)
        if self.initial_task:
            self.set_timer(0.1, lambda: self._submit_task(self.initial_task or ""))

    def _tick_logo(self) -> None:
        self._logo_frame += 1
        self.query_one("#logo", Static).update(render_logo(self._logo_frame))

    def action_clear_events(self) -> None:
        self.query_one("#events", RichLog).clear()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        content = event.value.strip()
        if not content:
            return
        event.input.clear()
        self._submit_task(content)

    def _submit_task(self, content: str) -> None:
        log = self.query_one("#events", RichLog)
        if self._active:
            log.write("[yellow]A run is already active; wait for it to finish.[/yellow]")
            return
        self._active = True
        log.write(f"[bold white]You:[/bold white] {content}")
        thread = threading.Thread(target=self._run_task_thread, args=(content,), daemon=True)
        thread.start()

    def _run_task_thread(self, content: str) -> None:
        try:
            for event in stream_session_events(
                content,
                session_workspace=self.workspace,
                max_attempts=self.max_attempts,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                approval_mode=self.approval_mode,
                approval_handler=self._approval_handler,
                checkpoint_mode=self.checkpoint_mode,
                trace_mode=self.trace_mode,
            ):
                self.call_from_thread(self.post_message, AgentEventMessage(event))
        except Exception as exc:  # noqa: BLE001 - surface worker errors in the UI
            self.call_from_thread(
                self.post_message,
                AgentEventMessage(
                    {"type": "error", "content": f"{type(exc).__name__}: {exc}"}
                ),
            )
        finally:
            self.call_from_thread(self._set_idle)

    def _set_idle(self) -> None:
        self._active = False
        self.query_one(Input).focus()

    def _approval_handler(self, request: ApprovalRequest) -> ApprovalDecision:
        gate = ApprovalGate(request, workspace=str(self.workspace))
        self.call_from_thread(self.post_message, ApprovalRequestedMessage(gate))
        approved = gate.wait()
        reason = "approved in TUI" if approved else "denied in TUI"
        return ApprovalDecision(approved=approved, reason=reason)

    async def on_approval_requested_message(self, message: ApprovalRequestedMessage) -> None:
        approved = await self.push_screen_wait(ApprovalModal(message.gate))
        message.gate.resolve(bool(approved))

    def on_agent_event_message(self, message: AgentEventMessage) -> None:
        self._render_event(message.event)

    def _render_event(self, event: dict) -> None:
        etype = event.get("type", "")
        log = self.query_one("#events", RichLog)

        if etype == "session":
            self.session_id = str(event.get("session_id", "-"))
            self.turn = int(event.get("turn", 0) or 0)
            short = self.session_id.split("-")[0] if self.session_id else "-"
            self.sub_title = f"session: {short}"
            self.query_one("#status", Static).update(
                f"session: {short}  turn: {self.turn}  workspace: {self.workspace}"
            )
            return

        if etype == "intent_route":
            log.write(
                "[bold cyan]Intent[/bold cyan] "
                f"{event.get('route')} "
                f"({float(event.get('confidence', 0.0) or 0.0):.2f}) "
                f"[dim]{event.get('reason', '')}[/dim]"
            )
            return

        if etype in {"plan", "plan_snapshot"}:
            self._render_plan(event)
            return

        if etype == "handoff":
            log.write(
                "[bold magenta]Handoff[/bold magenta] "
                f"{event.get('from_agent')} -> {event.get('to_agent')} "
                f"[dim]{_clip(event.get('instruction', ''), 240)}[/dim]"
            )
            return

        if etype == "tool_call":
            args = _clip(json.dumps(event.get("args", {}), ensure_ascii=False), 300)
            log.write(
                "[bold cyan]Tool[/bold cyan] "
                f"{event.get('node', '')}.{event.get('name', '')} [dim]{args}[/dim]"
            )
            return

        if etype == "tool_result":
            result = event.get("result", {})
            style = "red" if isinstance(result, dict) and "error" in result else "green"
            log.write(f"[{style}]Result[/{style}] {event.get('name', '')}")
            preview = _tool_result_preview(result)
            if preview:
                log.write(f"[dim]{preview}[/dim]")
            return

        if etype == "approval":
            mark = "approved" if event.get("approved") else "denied"
            style = "green" if event.get("approved") else "red"
            log.write(
                f"[{style}]Approval {mark}[/{style}] "
                f"{event.get('risk_reason', '')}: {_clip(event.get('command', ''), 160)}"
            )
            return

        if etype == "checkpoint_saved":
            log.write(
                "[dim]Checkpoint "
                f"{event.get('status')}@{event.get('node')} "
                f"git={event.get('git_commit') or '-'}[/dim]"
            )
            return

        if etype == "trace_saved":
            log.write(f"[dim]Trace saved: {event.get('path')}[/dim]")
            return

        if etype == "verdict":
            style = "green" if event.get("passed") else "red"
            log.write(
                f"[{style}]Verifier passed={event.get('passed')}[/{style}] "
                f"[dim]{_clip(event.get('reason', ''), 300)}[/dim]"
            )
            return

        if etype == "final_answer":
            log.write("[bold green]Assistant[/bold green]")
            log.write(_clip(event.get("content", ""), MAX_EVENT_PREVIEW))
            return

        if etype == "error":
            log.write(f"[bold red]Error:[/bold red] {event.get('content', '')}")
            return

        if etype in {"code_summary", "supervisor_summary"} and event.get("content"):
            log.write(f"[dim]{etype}: {_clip(event.get('content', ''), 500)}[/dim]")

    def _render_plan(self, event: dict) -> None:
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
        self.query_one("#plan", Static).update("\n".join(parts))


def _clip(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _tool_result_preview(result: Any) -> str:
    if not isinstance(result, dict):
        return _clip(result, MAX_EVENT_PREVIEW)
    if "error" in result:
        return _clip(result["error"], MAX_EVENT_PREVIEW)
    output = result.get("output", "")
    if isinstance(output, (dict, list)):
        return _clip(json.dumps(output, ensure_ascii=False), MAX_EVENT_PREVIEW)
    return _clip(output, MAX_EVENT_PREVIEW)
