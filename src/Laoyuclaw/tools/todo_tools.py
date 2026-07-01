"""Structured tools for the stage-2 workflow: planning and progress tracking.

- ``TodoWriteTool`` is used by the *planner* purely as a structured-output
  vehicle: the model emits one tool call whose args ARE the plan, and the
  planner reads those args off the AI message (the tool is never executed).
- ``TodoUpdateTool`` is used by the *actor* to mark todo progress mid-run. It
  records each update into a caller-supplied sink (list) via a closure, the
  same ``functools.partial`` pattern used for workspace tools in
  :mod:`Laoyuclaw.tools.registry`.
"""

from __future__ import annotations

from functools import partial

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

TODO_STATUSES = ("pending", "in_progress", "completed", "blocked")


class TodoSpec(BaseModel):
    """One planned step, as emitted by the planner."""

    id: str = Field(description="Short stable id for the step, e.g. 't1'.")
    content: str = Field(description="What this step accomplishes (imperative).")
    status: str = Field(
        "pending", description="One of: pending, in_progress, completed, blocked."
    )


class PlanArgs(BaseModel):
    """The full plan — this is the TodoWriteTool argument schema."""

    plan_summary: str = Field(description="One short paragraph describing the approach.")
    todos: list[TodoSpec] = Field(description="Ordered, concrete steps to execute.")
    acceptance_criteria: list[str] = Field(
        description="Observable conditions that mean the task is truly done."
    )
    verification_commands: list[str] = Field(
        description=(
            "Shell commands that OBJECTIVELY check success by their exit code, "
            "e.g. 'python test_calc.py' or 'python -c \"import app\"'. Include at "
            "least one. They ALREADY run with the workspace as the current "
            "directory: use workspace-relative paths only, never 'cd' and never "
            "absolute paths like /workspace (there is no such directory)."
        )
    )


class TodoUpdateArgs(BaseModel):
    """Argument schema for TodoUpdateTool."""

    id: str = Field(description="Id of the todo to update (must match a planned id).")
    status: str = Field(
        description="New status: pending, in_progress, completed, or blocked."
    )
    note: str = Field("", description="Optional short note, e.g. why it is blocked.")


def _plan_noop(**_kwargs) -> str:
    # Never actually executed: the planner reads args off the tool call.
    return "plan recorded"


def build_todo_write_tool() -> StructuredTool:
    """StructuredTool the planner binds to emit a plan as a tool call."""
    return StructuredTool.from_function(
        func=_plan_noop,
        name="TodoWriteTool",
        description=(
            "Record the execution plan: a summary, ordered todo steps, "
            "acceptance criteria, and objective verification commands."
        ),
        args_schema=PlanArgs,
    )


def _apply_update(sink: list[dict], id: str, status: str, note: str = "") -> str:
    sink.append({"id": id, "status": status, "note": note})
    return f"todo {id} -> {status}"


def build_todo_update_tool(sink: list[dict]) -> StructuredTool:
    """StructuredTool the actor uses to mark todo progress into ``sink``."""
    return StructuredTool.from_function(
        func=partial(_apply_update, sink),
        name="TodoUpdateTool",
        description="Update the status of one planned todo as you make progress.",
        args_schema=TodoUpdateArgs,
    )
