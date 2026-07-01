"""Workspace path utilities and safety checks.

Every tool operation is confined to the workspace directory. The single source
of truth for "is this path allowed?" lives here in :func:`resolve_in_workspace`.
"""

from __future__ import annotations

from pathlib import Path


class PathSecurityError(Exception):
    """Raised when a requested path escapes the workspace sandbox."""


def ensure_workspace(workspace: str | Path) -> Path:
    """Resolve ``workspace`` to an absolute path, creating it if needed."""
    ws = Path(workspace).expanduser().resolve()
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def resolve_in_workspace(workspace: Path, file_path: str | Path) -> Path:
    """Resolve ``file_path`` against ``workspace`` and verify it stays inside.

    Relative paths are joined onto the workspace; absolute paths are accepted
    only if they already live within it. Symlinks are resolved before the check
    so they cannot be used to escape the sandbox.
    """
    ws = Path(workspace).resolve()
    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = ws / candidate

    # Resolve symlinks / .. without requiring the file to exist (strict=False).
    resolved = candidate.resolve()
    if resolved != ws and ws not in resolved.parents:
        raise PathSecurityError(
            f"Path {file_path!r} resolves outside the workspace ({ws})"
        )
    return resolved
