"""Runtime state shared across tools.

``RuntimeState`` carries everything a single agent run needs that is *not* model
content: the sandbox ``workspace`` plus the operational knobs added in stage-5 —
human-approval policy for risky shell commands (see ``core/approval.py``) and the
checkpoint / trace modes (see ``core/checkpoint.py`` / ``core/trace.py``). Tools
receive it via ``functools.partial`` so the model never controls these.

New fields all have defaults, so existing ``RuntimeState(workspace=...)`` call
sites keep working; ``create_runtime`` is the configured factory used by the
workflow entry point and the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .paths import ensure_workspace


@dataclass
class RuntimeState:
    """Mutable state carried through a single agent run.

    Attributes:
        workspace: Absolute path that bounds every file/shell operation.
        approval_mode: "inline" | "auto" | "deny" (see core/approval.py).
        approval_handler: callable used in "inline" mode to get a human decision.
        checkpoint_mode: "light" | "strict" | "off" (see core/checkpoint.py).
        trace_mode: "on" | "off" (see core/trace.py).
        trace_id: reuse an existing trace id when resuming, else a new one.
        resume_from: workspace being resumed from, if any.
    """

    workspace: Path
    approval_mode: str = "inline"
    approval_handler: Optional[Callable[[Any], Any]] = None
    checkpoint_mode: str = "light"
    trace_mode: str = "on"
    trace_id: Optional[str] = None
    resume_from: Optional[Path] = None

    def __post_init__(self) -> None:
        # Normalise to an absolute path so downstream sandbox checks are reliable.
        self.workspace = Path(self.workspace).expanduser().resolve()
        if self.resume_from is not None:
            self.resume_from = Path(self.resume_from).expanduser().resolve()


def create_runtime(
    workspace: str | Path,
    *,
    approval_mode: str = "inline",
    approval_handler: Optional[Callable[[Any], Any]] = None,
    checkpoint_mode: str = "light",
    trace_mode: str = "on",
    trace_id: Optional[str] = None,
    resume_from: Optional[str | Path] = None,
) -> RuntimeState:
    """Ensure ``workspace`` exists, then build a configured ``RuntimeState``."""
    return RuntimeState(
        workspace=ensure_workspace(workspace),
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        checkpoint_mode=checkpoint_mode,
        trace_mode=trace_mode,
        trace_id=trace_id,
        resume_from=resume_from,
    )
