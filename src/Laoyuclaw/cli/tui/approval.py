"""Textual approval modal and thread gate for risky BashTool commands."""

from __future__ import annotations

import threading

from textual.app import ComposeResult
from textual.containers import Container, Horizontal
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from ...core.approval import ApprovalRequest


class ApprovalGate:
    """Synchronise a BashTool worker thread with a TUI approval decision."""

    def __init__(self, request: ApprovalRequest, *, workspace: str) -> None:
        self.request = request
        self.workspace = workspace
        self._event = threading.Event()
        self._approved = False

    def resolve(self, approved: bool) -> None:
        self._approved = bool(approved)
        self._event.set()

    def wait(self) -> bool:
        self._event.wait()
        return self._approved


class ApprovalRequestedMessage(Message):
    """Message posted to the UI thread when a command needs approval."""

    def __init__(self, gate: ApprovalGate) -> None:
        super().__init__()
        self.gate = gate


class ApprovalModal(ModalScreen[bool]):
    """Modal showing one pending risky command approval."""

    BINDINGS = [
        ("y", "approve", "Approve"),
        ("enter", "approve", "Approve"),
        ("n", "deny", "Deny"),
        ("escape", "deny", "Deny"),
    ]

    CSS = """
    ApprovalModal {
        align: center middle;
    }

    #approval-dialog {
        width: 78;
        max-width: 90%;
        height: auto;
        border: thick $warning;
        background: $surface;
        padding: 1 2;
    }

    #approval-command {
        border: round $primary;
        padding: 1;
        margin: 1 0;
        max-height: 10;
        overflow-y: auto;
    }

    #approval-buttons {
        height: auto;
        align-horizontal: right;
    }

    #approval-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, gate: ApprovalGate) -> None:
        super().__init__()
        self.gate = gate

    def compose(self) -> ComposeResult:
        req = self.gate.request
        with Container(id="approval-dialog"):
            yield Static("[bold yellow]Approval required[/bold yellow]")
            yield Static(f"Tool: {req.tool_name}")
            yield Static(f"Risk: {req.risk_reason}")
            yield Static(f"Workspace: {self.gate.workspace}")
            yield Static(req.command, id="approval-command")
            with Horizontal(id="approval-buttons"):
                yield Button("Approve", variant="success", id="approve")
                yield Button("Deny", variant="error", id="deny")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)
