"""Durable scratchpad tools: append to / read a ``NOTEPAD.md`` in the workspace.

This is the first, minimal piece of the (still deferred) layered-memory design:
``NOTEPAD.md`` is a durable note file the codeAgent writes findings, decisions,
important files, and blockers into so they survive across sub-agent runs and
future context compression. The read-only ``NotepadReadTool`` is also given to
the verifier.

Both tools are bound to :class:`RuntimeState` via ``functools.partial`` — the
same closure pattern as ``tools/registry.py`` — so the model never controls the
workspace path, and writes go through ``resolve_in_workspace`` sandboxing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from functools import partial

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..core.paths import resolve_in_workspace
from ..core.state import RuntimeState

NOTEPAD_FILE = "NOTEPAD.md"


class NotepadAppendArgs(BaseModel):
    text: str = Field(
        description="A durable note to append (finding, decision, important file, "
        "blocker, or next-step context)."
    )


class NotepadReadArgs(BaseModel):
    """NotepadReadTool takes no arguments."""


def notepad_append(state: RuntimeState, text: str) -> str:
    """Append one timestamped note line to ``NOTEPAD.md`` in the workspace."""
    path = resolve_in_workspace(state.workspace, NOTEPAD_FILE)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = f"- [{stamp}] {text.strip()}\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(entry)
    return f"appended note to {NOTEPAD_FILE}"


def notepad_read(state: RuntimeState) -> str:
    """Return the full text of ``NOTEPAD.md`` (or a placeholder if empty)."""
    path = resolve_in_workspace(state.workspace, NOTEPAD_FILE)
    if not path.exists():
        return "(NOTEPAD.md is empty)"
    text = path.read_text(encoding="utf-8")
    return text if text.strip() else "(NOTEPAD.md is empty)"


def build_notepad_append_tool(state: RuntimeState) -> StructuredTool:
    """StructuredTool the codeAgent uses to record durable notes."""
    return StructuredTool.from_function(
        func=partial(notepad_append, state),
        name="NotepadAppendTool",
        description="Append a durable note to NOTEPAD.md so it survives compression.",
        args_schema=NotepadAppendArgs,
    )


def build_notepad_read_tool(state: RuntimeState) -> StructuredTool:
    """StructuredTool (read-only) to recover prior NOTEPAD.md notes."""
    return StructuredTool.from_function(
        func=partial(notepad_read, state),
        name="NotepadReadTool",
        description="Read the durable NOTEPAD.md notes recorded earlier.",
        args_schema=NotepadReadArgs,
    )
