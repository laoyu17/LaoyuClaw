"""Shared state for the LaoyuClaw LangGraph workflow.

Stage-3 topology: planner(supervisor) → verifier → (final | planner). All nodes
read and write this single ``TypedDict``. Only ``messages`` uses a reducer
(``add_messages`` merges instead of overwriting); every other key is replaced by
whatever a node returns for it.

Behaviour truth lives in the nodes (``graph/nodes.py``) and the sub-agents
(``agents/``); this file only fixes the *shape* of the state that flows between
them.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from ..core.state import RuntimeState

# Allowed values for TodoItem.status.
TODO_STATUSES = ("pending", "in_progress", "completed", "blocked")


class TodoItem(TypedDict):
    """One concrete step in the plan."""

    id: str
    content: str
    status: str  # "pending" | "in_progress" | "completed" | "blocked"
    note: str


class SourceItem(TypedDict, total=False):
    """A research source produced by searchAgent."""

    title: str
    url: str
    score: float


class AgentHandoff(TypedDict, total=False):
    """One supervisor→specialist delegation and its result summary."""

    from_agent: str
    to_agent: str
    instruction: str
    result: str


class VerificationResult(TypedDict):
    """Objective result of running one ``verification_commands`` entry."""

    command: str
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str


class VerificationCheck(TypedDict):
    """One qualitative check the verifier LLM reports in its verdict JSON."""

    name: str
    passed: bool
    detail: str


class LaoyuGraphState(TypedDict, total=False):
    """State passed between graph nodes (all keys optional / partial-update)."""

    task: str
    runtime: RuntimeState
    # add_messages merges appended messages instead of overwriting the list.
    messages: Annotated[list[BaseMessage], add_messages]

    # Plan (produced/revised by the supervisor).
    plan_summary: str
    todos: list[TodoItem]
    acceptance_criteria: list[str]
    verification_commands: list[str]

    # Stage-3 multi-agent working state.
    research_notes: str
    sources: list[SourceItem]
    agent_handoffs: list[AgentHandoff]
    code_agent_summary: str

    # Verification (produced by the verifier).
    verification_results: list[VerificationResult]
    verification_checks: list[VerificationCheck]
    passed: bool
    last_error: str

    # Loop control.
    attempts: int
    max_attempts: int

    # Hand-offs / output.
    final_answer: str

    # Model config carried through so every node uses the caller's choice.
    model: str
    reasoning_effort: str
