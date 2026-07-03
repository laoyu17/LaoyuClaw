"""Shell command tool, executed inside the workspace with a timeout.

Before executing, the command is screened by ``core/approval.classify_command_risk``.
A risky command is handled according to ``state.approval_mode``:

- ``auto``   — run, but emit an ``approval`` event flagging it required approval.
- ``deny``   — do not run; return an explanatory string.
- ``inline`` — call ``state.approval_handler`` and only run if the human approves.

The tool's return value stays a plain string (the model-facing contract, also
read by the verifier). Approval outcomes are surfaced as ``approval`` stream
events via ``get_stream_writer`` (the same mechanism the graph nodes use), so
the Trace/Checkpoint layers can observe them without changing the tool's type.
"""

from __future__ import annotations

import subprocess

from langgraph.config import get_stream_writer

from ..core.approval import (
    ApprovalDecision,
    classify_command_risk,
    new_approval_request,
    normalize_approval_mode,
)
from ..core.state import RuntimeState

DEFAULT_TIMEOUT = 30
MAX_OUTPUT_CHARS = 20_000


def _writer():
    """Return the graph stream writer, or a no-op when not streaming."""
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 - outside a streaming run (stage-1 / tests)
        return lambda *_a, **_k: None


def _execute(command: str, cwd: str, timeout_seconds: int) -> str:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout_seconds}s"
    except OSError as exc:
        return f"Error: could not run command: {exc}"

    output = (proc.stdout or "") + (proc.stderr or "")
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    return f"(exit code {proc.returncode})\n{output}".rstrip()


def bash(state: RuntimeState, command: str, timeout_seconds: int = DEFAULT_TIMEOUT) -> str:
    """Run ``command`` in the workspace, gated by the runtime's approval policy."""
    risk = classify_command_risk(command)
    if risk:
        mode = normalize_approval_mode(getattr(state, "approval_mode", "inline"))
        request = new_approval_request(command, risk)
        writer = _writer()

        def _emit(approved: bool, reason: str) -> None:
            writer(
                {
                    "type": "approval",
                    "node": "codeAgent",
                    "id": request.id,
                    "tool_name": request.tool_name,
                    "command": command,
                    "risk_reason": risk,
                    "mode": mode,
                    "approved": approved,
                    "reason": reason,
                    "requires_approval": True,
                }
            )

        if mode == "deny":
            _emit(False, "policy deny mode")
            return (
                f"(approval denied) not run under policy deny mode.\n"
                f"risk: {risk}\ncommand: {command}"
            )

        if mode == "inline":
            handler = getattr(state, "approval_handler", None)
            decision: ApprovalDecision = (
                handler(request)
                if callable(handler)
                else ApprovalDecision(False, "no approval handler configured; blocked")
            )
            _emit(bool(decision.approved), decision.reason)
            if not decision.approved:
                return (
                    f"(approval denied) {decision.reason or 'human declined'}.\n"
                    f"risk: {risk}\ncommand: {command}"
                )
        else:  # auto
            _emit(True, "auto-approved")

    # Safe command, or a risky one that was approved / auto-approved.
    return _execute(command, str(state.workspace), timeout_seconds)
