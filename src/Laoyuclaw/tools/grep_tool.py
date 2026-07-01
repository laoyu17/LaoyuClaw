"""Regex search tool over workspace files."""

from __future__ import annotations

import fnmatch
import re

from ..core.paths import PathSecurityError, resolve_in_workspace
from ..core.state import RuntimeState

DEFAULT_HEAD_LIMIT = 100


def grep(
    state: RuntimeState,
    pattern: str,
    path: str = ".",
    glob: str | None = None,
    head_limit: int = DEFAULT_HEAD_LIMIT,
    ignore_case: bool = False,
) -> str:
    """Search files for ``pattern`` (a Python regex).

    Args:
        pattern: Regular expression to search for.
        path: File or directory to search (relative to workspace). Directories
            are searched recursively.
        glob: Optional filename glob filter, e.g. ``*.py``.
        head_limit: Stop after this many matching lines.
        ignore_case: Case-insensitive matching when true.

    Returns matching lines as ``relpath:lineno:line``.
    """
    try:
        base = resolve_in_workspace(state.workspace, path)
    except PathSecurityError as exc:
        return f"Error: {exc}"

    if not base.exists():
        return f"Error: path not found: {path}"

    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        return f"Error: invalid regex {pattern!r}: {exc}"

    candidates = [base] if base.is_file() else sorted(base.rglob("*"))
    results: list[str] = []

    for f in candidates:
        if not f.is_file():
            continue
        if glob and not fnmatch.fnmatch(f.name, glob):
            continue
        try:
            content = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            if regex.search(line):
                rel = f.relative_to(state.workspace)
                results.append(f"{rel}:{lineno}:{line}")
                if len(results) >= head_limit:
                    results.append(f"... (truncated at {head_limit} matches)")
                    return "\n".join(results)

    return "\n".join(results) if results else "(no matches)"
