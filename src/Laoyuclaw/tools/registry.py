"""Tool registry: wrap the raw tool functions as LangChain StructuredTools.

``build_tools(state)`` binds the per-run :class:`RuntimeState` into each tool via
a closure, so the model never sees (or controls) the workspace argument. The
returned list is ready for ``model.bind_tools(...)``.
"""

from __future__ import annotations

from functools import partial

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..core.state import RuntimeState
from . import bash_tool, file_tools, grep_tool


class FileReadArgs(BaseModel):
    file_path: str = Field(description="Path to the file, relative to the workspace.")
    offset: int = Field(0, description="0-based line index to start reading from.")
    limit: int = Field(
        file_tools.MAX_READ_LINES, description="Maximum number of lines to read."
    )


class FileWriteArgs(BaseModel):
    file_path: str = Field(description="Path to create/overwrite, relative to workspace.")
    content: str = Field(description="Full text content to write to the file.")


class FileEditArgs(BaseModel):
    file_path: str = Field(description="Path to the file to edit, relative to workspace.")
    old_text: str = Field(description="Exact text to replace; must be unique in the file.")
    new_text: str = Field(description="Replacement text.")


class GrepArgs(BaseModel):
    pattern: str = Field(description="Python regular expression to search for.")
    path: str = Field(".", description="File or directory to search (relative to workspace).")
    glob: str | None = Field(None, description="Optional filename glob filter, e.g. '*.py'.")
    head_limit: int = Field(
        grep_tool.DEFAULT_HEAD_LIMIT, description="Stop after this many matches."
    )
    ignore_case: bool = Field(False, description="Case-insensitive search when true.")


class BashArgs(BaseModel):
    command: str = Field(description="Shell command to run inside the workspace.")
    timeout_seconds: int = Field(
        bash_tool.DEFAULT_TIMEOUT, description="Kill the command after this many seconds."
    )


def build_tools(state: RuntimeState) -> list[StructuredTool]:
    """Return the StructuredTool list for this run, bound to ``state``."""
    return [
        StructuredTool.from_function(
            func=partial(file_tools.file_read, state),
            name="FileReadTool",
            description="Read a text file from the workspace as numbered lines.",
            args_schema=FileReadArgs,
        ),
        StructuredTool.from_function(
            func=partial(file_tools.file_write, state),
            name="FileWriteTool",
            description="Create or overwrite a file in the workspace.",
            args_schema=FileWriteArgs,
        ),
        StructuredTool.from_function(
            func=partial(file_tools.file_edit, state),
            name="FileEditTool",
            description="Replace a unique text fragment in a workspace file.",
            args_schema=FileEditArgs,
        ),
        StructuredTool.from_function(
            func=partial(grep_tool.grep, state),
            name="GrepTool",
            description="Regex-search workspace files; returns relpath:lineno:line.",
            args_schema=GrepArgs,
        ),
        StructuredTool.from_function(
            func=partial(bash_tool.bash, state),
            name="BashTool",
            description="Run a shell command inside the workspace with a timeout.",
            args_schema=BashArgs,
        ),
    ]
