"""Prompts for the stage-4 context management layer.

Stage-4 adds a context_monitor → context_compressor pair around the stage-3
supervisor loop. The monitor estimates the live token footprint (messages +
assembled layered-memory payload); when it crosses the limit the compressor asks
the model to distil everything needed to resume work into a compact JSON summary,
which then replaces the message window and is persisted to HISTORY_SUMMARY.md.

CONTEXT_COMPRESSION_PROMPT is sent verbatim (not ``.format``-ed).
"""

from __future__ import annotations

CONTEXT_COMPRESSION_PROMPT = """You are the context_compressor node in LaoyuClaw stage 4.

Your job is to compress the graph context so the task can continue with a much
smaller message window.

Keep everything needed to resume work:
- user task and active goal
- current plan, todos, acceptance criteria, verification commands
- completed work and current files/artifacts
- important tool findings and command results
- research notes and source URLs
- latest verifier failure and recommended next step
- risks, blockers, and assumptions

Remove redundant transcript detail:
- repeated tool calls
- long stdout/stderr
- duplicate search snippets
- stale intermediate reasoning

Return only JSON with these keys:
- summary
- active_goal
- completed_work
- open_todos
- important_files
- tool_findings
- sources
- next_steps
- risks
"""
