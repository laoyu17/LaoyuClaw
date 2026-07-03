"""Legacy stage-1 single-loop ReAct agent entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from ..tools.registry import build_tools
from .paths import ensure_workspace
from .react import react_steps
from .state import RuntimeState

ACTOR_PROMPT = """You are the actor node in LaoyuClaw's ReAct workflow.

You implement the user's task using tools. Work inside the workspace only.

Rules:
- Use FileWriteTool for new files.
- Use FileReadTool before editing existing files.
- Use FileEditTool for focused edits.
- Use BashTool to run commands and test results.
- BashTool already runs inside the workspace. Use relative paths, never "cd /workspace".
- End with a concise summary of files changed and commands run.
"""


def stream_agent_events(
    task: str,
    *,
    workspace: str | Path,
    max_loops: int = 10,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
) -> Iterator[dict]:
    """Stage-1 single-loop ReAct agent: think/act until done, then summarise."""
    state = RuntimeState(workspace=ensure_workspace(workspace))
    tools = build_tools(state)
    tool_map = {t.name: t for t in tools}
    agent = create_model(model=model, reasoning_effort=reasoning_effort).bind_tools(tools)

    messages: list[BaseMessage] = [
        SystemMessage(content=ACTOR_PROMPT),
        HumanMessage(content=task),
    ]
    last_ai_content = ""
    for event in react_steps(agent, tool_map, messages, max_loops=max_loops):
        if event["type"] == "ai_message":
            last_ai_content = event["content"] or last_ai_content
        yield event

    yield {"type": "final_answer", "content": last_ai_content}
