"""File tools: read, write, edit. All confined to the workspace sandbox."""

from __future__ import annotations

from ..core.paths import PathSecurityError, resolve_in_workspace
from ..core.state import RuntimeState

MAX_READ_LINES = 2000


def file_read(
    state: RuntimeState,
    file_path: str,
    offset: int = 0,
    limit: int = MAX_READ_LINES,
) -> str:
    """Read a text file, returning ``cat -n`` style numbered lines.

    ``offset`` is a 0-based line index; ``limit`` caps the number of lines.
    """
    try:
        path = resolve_in_workspace(state.workspace, file_path)
    except PathSecurityError as exc:
        return f"Error: {exc}"

    if not path.exists():
        return f"Error: file not found: {file_path}"
    if not path.is_file():
        return f"Error: not a regular file: {file_path}"

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"Error: could not read {file_path}: {exc}"

    lines = text.splitlines()
    if offset < 0:
        offset = 0
    selected = lines[offset : offset + limit] if limit else lines[offset:]
    if not selected:
        return "(no lines in requested range)"

    numbered = [f"{offset + i + 1:6d}\t{line}" for i, line in enumerate(selected)]
    return "\n".join(numbered)


def file_write(state: RuntimeState, file_path: str, content: str) -> str:
    """Create or overwrite a file with ``content``. Parent dirs are created."""
    try:
        path = resolve_in_workspace(state.workspace, file_path)
    except PathSecurityError as exc:
        return f"Error: {exc}"

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Error: could not write {file_path}: {exc}"

    rel = path.relative_to(state.workspace)
    return f"Wrote {len(content)} bytes to {rel}"


def file_edit(state: RuntimeState, file_path: str, old_text: str, new_text: str) -> str:
    """Replace a *unique* occurrence of ``old_text`` with ``new_text``.

    Fails if ``old_text`` is absent or appears more than once, so the edit is
    never ambiguous.
    """
    try:
        path = resolve_in_workspace(state.workspace, file_path)
    except PathSecurityError as exc:
        return f"Error: {exc}"

    if not path.is_file():
        return f"Error: file not found: {file_path}"

    text = path.read_text(encoding="utf-8", errors="replace")
    count = text.count(old_text)
    if count == 0:
        return "Error: old_text not found in file"
    if count > 1:
        return (
            f"Error: old_text matched {count} times; it must be unique. "
            "Include more surrounding context to disambiguate."
        )

    path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
    rel = path.relative_to(state.workspace)
    return f"Edited {rel} (1 replacement)"
