"""Human-in-the-loop approval for risky shell commands.

`classify_command_risk` flags shell commands whose side effects reach outside the
workspace or are otherwise worth a human's eyes (package installs, network
downloads, long-running dev servers). The BashTool (see ``tools/bash_tool.py``)
consults it before executing and, depending on the runtime's ``approval_mode``:

- ``auto``   — run anyway, but mark the run as having required approval.
- ``deny``   — refuse to run (policy).
- ``inline`` — call the runtime's ``approval_handler`` and wait for a human
               decision (the CLI wires in a terminal prompt).

The classifier is regex-based and matches the risky verb only at a command
boundary (start / ``&&`` / ``||`` / ``;``) so that e.g. ``echo pip install`` is
*not* flagged. Truth for the exact set of risky verbs lives in ``RISK_PATTERNS``.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Callable

# (regex, human-readable risk reason). The `(?:^|&&|\|\||;)` prefix pins the
# risky verb to a command boundary so it is not matched mid-argument.
RISK_PATTERNS: list[tuple[str, str]] = [
    (r"(?:^|&&|\|\||;)\s*(?:python\s+-m\s+)?pip\s+install\b", "Python package installation"),
    (r"(?:^|&&|\|\||;)\s*uv\s+add\b", "Project dependency change with uv add"),
    (r"(?:^|&&|\|\||;)\s*uv\s+sync\b", "Dependency synchronization with uv sync"),
    (r"(?:^|&&|\|\||;)\s*uv\s+pip\s+install\b", "Python package installation with uv pip"),
    (r"(?:^|&&|\|\||;)\s*npm\s+install\b", "Node package installation"),
    (r"(?:^|&&|\|\||;)\s*pnpm\s+install\b", "Node package installation"),
    (r"(?:^|&&|\|\||;)\s*yarn\s+(?:install\b|add\b)", "Node package installation"),
    (r"(?:^|&&|\|\||;)\s*(?:curl|wget)\b", "Network download command"),
    (r"(?:^|&&|\|\||;)\s*uvicorn\b", "Long-running development server"),
    (r"(?:^|&&|\|\||;)\s*python\s+-m\s+http\.server\b", "Long-running development server"),
]

_COMPILED: list[tuple[re.Pattern[str], str]] = [
    (re.compile(pat), reason) for pat, reason in RISK_PATTERNS
]

VALID_APPROVAL_MODES = {"inline", "auto", "deny"}
DEFAULT_APPROVAL_MODE = "inline"


def classify_command_risk(command: str) -> str | None:
    """Return a risk reason if ``command`` matches a risky pattern, else ``None``."""
    if not command:
        return None
    for pattern, reason in _COMPILED:
        if pattern.search(command):
            return reason
    return None


def normalize_approval_mode(mode: str | None) -> str:
    """Return a valid approval mode; anything unknown falls back to ``inline``."""
    if mode in VALID_APPROVAL_MODES:
        return mode  # type: ignore[return-value]
    return DEFAULT_APPROVAL_MODE


@dataclass(frozen=True)
class ApprovalRequest:
    """A pending human-approval request for one risky command."""

    id: str
    command: str
    risk_reason: str
    tool_name: str = "BashTool"


@dataclass(frozen=True)
class ApprovalDecision:
    """The outcome of an approval request."""

    approved: bool
    reason: str = ""


def new_approval_request(
    command: str, risk_reason: str, *, tool_name: str = "BashTool"
) -> ApprovalRequest:
    """Build an ApprovalRequest with a fresh ``approval-<hex8>`` id."""
    return ApprovalRequest(
        id=f"approval-{uuid.uuid4().hex[:8]}",
        command=command,
        risk_reason=risk_reason,
        tool_name=tool_name,
    )


ApprovalHandler = Callable[[ApprovalRequest], ApprovalDecision]


def terminal_approval_handler(request: ApprovalRequest) -> ApprovalDecision:
    """Default ``inline`` handler: prompt on the terminal and read a y/N answer.

    Used by the CLI. Any non-``y`` answer (or EOF/interrupt) declines.
    """
    print(
        f"\n⚠️  Approval required [{request.id}] — {request.risk_reason}\n"
        f"    $ {request.command}"
    )
    try:
        answer = input("    Approve this command? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return ApprovalDecision(False, "declined (no interactive input)")
    if answer in {"y", "yes"}:
        return ApprovalDecision(True, "approved by human")
    return ApprovalDecision(False, "declined by human")
