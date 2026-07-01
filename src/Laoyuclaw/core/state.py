"""Runtime state shared across tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RuntimeState:
    """Mutable state carried through a single agent run.

    Attributes:
        workspace: Absolute path that bounds every file/shell operation.
    """

    workspace: Path

    def __post_init__(self) -> None:
        # Normalise to an absolute path so downstream sandbox checks are reliable.
        self.workspace = Path(self.workspace).expanduser().resolve()
