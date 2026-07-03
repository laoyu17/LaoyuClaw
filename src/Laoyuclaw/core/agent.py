"""Compatibility exports for LaoyuClaw agent runners.

Focused implementations live in:
``react`` (ReAct loop), ``single_agent`` (stage-1), ``workflow_runner`` (stage-5),
and ``session_runner`` (stage-6). This module preserves the historical public
import path.
"""

from __future__ import annotations

from .react import execute_tool, react_steps
from .session_runner import stream_session_events
from .single_agent import ACTOR_PROMPT, stream_agent_events
from .workflow_runner import (
    _base_inputs,
    _custom_event_needs_checkpoint,
    _merge_resume,
    stream_workflow_events,
)

__all__ = [
    "ACTOR_PROMPT",
    "_base_inputs",
    "_custom_event_needs_checkpoint",
    "_merge_resume",
    "execute_tool",
    "react_steps",
    "stream_agent_events",
    "stream_session_events",
    "stream_workflow_events",
]
