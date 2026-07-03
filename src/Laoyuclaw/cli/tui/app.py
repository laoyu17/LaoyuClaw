"""Textual multi-turn TUI for LaoyuClaw."""

from __future__ import annotations

import threading
from pathlib import Path

from rich.markup import escape
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.message import Message
from textual.widgets import Footer, Header, Input, RichLog, Static

from ...core.agent import stream_session_events
from ...core.approval import ApprovalDecision, ApprovalRequest
from ...providers.deepseek_provider import DEFAULT_MODEL
from .approval import ApprovalGate, ApprovalModal, ApprovalRequestedMessage
from .event_renderer import render_tui_event
from .logo import render_logo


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
        log.write(f"[bold white]You:[/bold white] {escape(content)}")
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
        render_tui_event(self, message.event)
