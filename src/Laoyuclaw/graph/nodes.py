"""The workflow nodes plus the routing functions (stage-4).

planner_node    -> SUPERVISOR: publishes/revises the plan (TodoWriteTool) and
                   delegates to specialist sub-agents via CallSearchAgentTool /
                   CallCodeAgentTool, in a ReAct loop.
context_monitor -> estimates the live token footprint (messages + assembled
                   layered memory) and flags whether compression is needed.
context_compressor -> distils the context into a compact summary, replaces the
                   message window, and persists it to HISTORY_SUMMARY.md.
verifier_node   -> judges the result (read-only inspection) AND runs the
                   objective verification_commands; passed = LLM verdict AND all
                   commands ok.
final_node      -> formats the outcome into final_answer.

Nodes emit per-step events through ``get_stream_writer()`` so the caller's
``graph.stream(stream_mode=["updates","custom"])`` can render live progress. The
specialist sub-agents (``agents/``) stream their own events through the same
writer, tagged with node="searchAgent"/"codeAgent". Every planner/verifier/
codeAgent node also emits a ``memory`` event carrying the layered-memory snapshot
it was given.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Any, Callable

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.tools import StructuredTool
from langgraph.config import get_stream_writer
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from pydantic import BaseModel, Field

from ..agents.code_agent import run_code_agent
from ..agents.search_agent import run_search_agent
from ..core.agent import react_steps
from ..core.state import RuntimeState
from ..prompts.stage3 import (
    FINAL_PROMPT,
    PLANNER_PROMPT,
    SUPERVISE_REVISE_TEMPLATE,
    SUPERVISE_TEMPLATE,
    VERIFIER_PROMPT,
    VERIFIER_TEMPLATE,
)
from ..prompts.stage4 import CONTEXT_COMPRESSION_PROMPT
from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from ..tools.registry import build_read_only_tools
from ..tools.todo_tools import TODO_STATUSES, build_todo_write_tool
from .memory import (
    _short_text,
    _trim_handoffs,
    build_layered_memory,
    format_layered_memory_for_prompt,
    memory_event,
    write_history_summary,
)
from .state import (
    AgentHandoff,
    CompressionEvent,
    LaoyuGraphState,
    TodoItem,
    VerificationCheck,
    VerificationResult,
)

SUPERVISOR_MAX_LOOPS = 8
VERIFIER_MAX_LOOPS = 6
VERIFY_CMD_TIMEOUT = 60
_CLIP = 4000

# Default graph context budget; overridable via state or $LAOYU_CONTEXT_TOKEN_LIMIT.
DEFAULT_CONTEXT_TOKEN_LIMIT = 400_000

INTENT_ROUTER_PROMPT = """You are the intent router for LaoyuClaw.

Classify the user's latest input into exactly one route:
- chat: greetings, thanks, identity/help questions, ordinary conceptual Q&A,
  or conversational messages that do not need workspace access.
- workflow: any request that needs creating/editing/reading files, running commands,
  installing packages, searching the web, checking the current project, verifying a
  result, or producing a concrete deliverable.

When session context is provided, use it only to understand whether the latest
input is a continuation of prior coding work. A short follow-up like "继续",
"修一下", or "运行测试" should be workflow if it refers to prior workspace work.

Return only JSON with this shape:
{"route":"chat"|"workflow","reason":"brief reason","confidence":0.0}

If uncertain, choose workflow.
"""

CHAT_RESPONDER_PROMPT = """You are LaoyuClaw's lightweight chat node.

Answer the user directly and concisely. Do not claim that you read files,
searched the web, ran commands, edited files, or inspected the workspace.
If the user asks for work requiring tools or project context, say that it
should be handled by the workflow route.

If session context is provided, you may use the recent conversation summary to
answer conversational follow-ups, but do not invent workspace facts.
"""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _writer() -> Callable[[dict], Any]:
    """Return the stream writer, or a no-op when not streaming."""
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 - outside a streaming run
        return lambda *_a, **_k: None


def _model(state: LaoyuGraphState, **kwargs):
    return create_model(
        model=state.get("model", DEFAULT_MODEL),
        reasoning_effort=state.get("reasoning_effort", "high"),
        **kwargs,
    )


def _clip(text: str | None) -> str:
    text = text or ""
    return text if len(text) <= _CLIP else text[:_CLIP] + "\n... (truncated)"


def _msg_text(message: Any) -> str:
    """Best-effort plain text of a message's content (str or content-block list)."""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", part.get("content", ""))))
            else:
                parts.append(str(part))
        return " ".join(parts)
    return str(content or "")


def _memory_section(memory: dict) -> str:
    """Render the layered memory to splice into a node's HumanMessage."""
    return (
        "Layered memory (assembled by the runtime — fixed rules, live working "
        "memory, and the durable history/notepad store):\n"
        + format_layered_memory_for_prompt(memory)
    )


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "(none)"


def _todos_text(todos: list[TodoItem]) -> str:
    if not todos:
        return "(none)"
    lines = []
    for t in todos:
        note = f" — {t['note']}" if t.get("note") else ""
        lines.append(
            f"[{t.get('status', 'pending')}] {t.get('id', '?')}: "
            f"{t.get('content', '')}{note}"
        )
    return "\n".join(lines)


def _sources_text(sources: list[dict]) -> str:
    if not sources:
        return "(none)"
    return "\n".join(f"- {s.get('title', '')}: {s.get('url', '')}" for s in sources)


def _results_text(results: list[VerificationResult]) -> str:
    if not results:
        return "(none run yet)"
    lines = []
    for r in results:
        tag = "ok" if r["ok"] else f"FAIL(exit={r['exit_code']})"
        lines.append(f"$ {r['command']} -> {tag}")
    return "\n".join(lines)


def _parse_json(text: str) -> dict:
    """Best-effort parse of a JSON object out of an LLM message."""
    if not text:
        return {}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return {}


# --------------------------------------------------------------------------- #
# stage-6 entry intent routing
# --------------------------------------------------------------------------- #
def _intent_human_payload(state: LaoyuGraphState) -> str:
    return (
        f"Latest user input:\n{state.get('task', '')}\n\n"
        f"Session context:\n{state.get('session_context', '') or '(none)'}"
    )


def intent_router_node(state: LaoyuGraphState) -> dict:
    """Classify the latest user input as lightweight chat or full workflow."""
    route = "workflow"
    reason = "defaulted to workflow"
    confidence = 0.0
    try:
        response = _model(state, thinking=False, temperature=0).invoke(
            [
                SystemMessage(content=INTENT_ROUTER_PROMPT),
                HumanMessage(content=_intent_human_payload(state)),
            ]
        )
        parsed = _parse_json(_msg_text(response))
        raw_route = str(parsed.get("route", "")).strip().lower()
        raw_confidence = float(parsed.get("confidence", 0.0))
        raw_reason = str(parsed.get("reason", "")).strip()
        if raw_route in {"chat", "workflow"}:
            route = raw_route
            confidence = max(0.0, min(1.0, raw_confidence))
            reason = raw_reason or f"classified as {route}"
    except Exception as exc:  # noqa: BLE001 - router must fail closed to workflow
        reason = f"router failed; defaulted to workflow: {type(exc).__name__}: {exc}"
        route = "workflow"
        confidence = 0.0

    if confidence < 0.55:
        route = "workflow"
        if not reason.startswith("low confidence"):
            reason = f"low confidence ({confidence:.2f}); defaulted to workflow. {reason}"

    return {
        "intent_route": route,
        "intent_reason": reason,
        "intent_confidence": confidence,
    }


def chat_responder_node(state: LaoyuGraphState) -> dict:
    """Answer lightweight conversational input without tools or workspace access."""
    text = ""
    try:
        response = _model(state, thinking=False).invoke(
            [
                SystemMessage(content=CHAT_RESPONDER_PROMPT),
                HumanMessage(content=_intent_human_payload(state)),
            ]
        )
        text = _msg_text(response).strip()
    except Exception as exc:  # noqa: BLE001 - keep chat branch deterministic on failure
        text = (
            "I could not complete the lightweight chat response. "
            f"This may need the workflow route. ({type(exc).__name__}: {exc})"
        )
    return {"chat_response": text, "final_answer": text}


def _normalize_todos(raw: list) -> list[TodoItem]:
    todos: list[TodoItem] = []
    for i, item in enumerate(raw or [], start=1):
        if not isinstance(item, dict):
            continue
        status = item.get("status", "pending")
        if status not in TODO_STATUSES:
            status = "pending"
        todos.append(
            TodoItem(
                id=str(item.get("id") or f"t{i}"),
                content=str(item.get("content", "")),
                status=status,
                note=str(item.get("note", "")),
            )
        )
    return todos


def _normalize_checks(raw: list) -> list[VerificationCheck]:
    checks: list[VerificationCheck] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        checks.append(
            VerificationCheck(
                name=str(item.get("name", "")),
                passed=bool(item.get("passed", False)),
                detail=str(item.get("detail", "")),
            )
        )
    return checks


# --------------------------------------------------------------------------- #
# supervisor (planner)
# --------------------------------------------------------------------------- #
class CallAgentArgs(BaseModel):
    """Argument schema for the CallSearchAgentTool / CallCodeAgentTool."""

    instruction: str = Field(
        description="A clear, self-contained instruction for the specialist agent."
    )


def _supervisor_delegation_tools(
    state: LaoyuGraphState, writer: Callable[[dict], Any], work: dict
) -> list[StructuredTool]:
    """Build the two delegation tools, closed over the shared ``work`` accumulator.

    ``work`` is mutated in place so a later CallCodeAgentTool sees the todos the
    supervisor just published via TodoWriteTool, and so the node can return the
    accumulated research/todos/handoffs after the ReAct loop ends.
    """

    def _call_search(instruction: str) -> str:
        writer(
            {
                "type": "handoff",
                "node": "planner",
                "from_agent": "planner",
                "to_agent": "searchAgent",
                "instruction": instruction,
            }
        )
        sub_state = {
            **state,
            "research_notes": work["research_notes"],
            "sources": work["sources"],
            "todos": work["todos"],
        }
        result = run_search_agent(sub_state, instruction, writer=writer)
        summary = result.get("summary", "")
        note = f"### Research: {instruction}\n{summary}".strip()
        work["research_notes"] = (
            (work["research_notes"] + "\n\n" + note).strip()
            if work["research_notes"]
            else note
        )
        for src in result.get("sources", []):
            if src not in work["sources"]:
                work["sources"].append(src)
        work["handoffs"].append(
            AgentHandoff(
                from_agent="planner",
                to_agent="searchAgent",
                instruction=instruction,
                result=summary[:500],
            )
        )
        srcs = _sources_text(result.get("sources", []))
        return (summary + (f"\n\nSources:\n{srcs}" if result.get("sources") else "")) or "(no findings)"

    def _call_code(instruction: str) -> str:
        writer(
            {
                "type": "handoff",
                "node": "planner",
                "from_agent": "planner",
                "to_agent": "codeAgent",
                "instruction": instruction,
            }
        )
        sub_state = {
            **state,
            "todos": work["todos"],
            "plan_summary": work["plan_summary"],
            "acceptance_criteria": work["acceptance_criteria"],
            "verification_commands": work["verification_commands"],
            "research_notes": work["research_notes"],
            "sources": work["sources"],
        }
        result = run_code_agent(sub_state, instruction, writer=writer)
        work["todos"] = result.get("todos", work["todos"])
        work["code_agent_summary"] = result.get("summary", "")
        work["handoffs"].append(
            AgentHandoff(
                from_agent="planner",
                to_agent="codeAgent",
                instruction=instruction,
                result=result.get("summary", "")[:500],
            )
        )
        return result.get("summary", "") or "(code agent produced no summary)"

    search_tool = StructuredTool.from_function(
        func=_call_search,
        name="CallSearchAgentTool",
        description="Delegate web/document research to searchAgent (pass a focused instruction).",
        args_schema=CallAgentArgs,
    )
    code_tool = StructuredTool.from_function(
        func=_call_code,
        name="CallCodeAgentTool",
        description="Delegate file/code implementation to codeAgent (pass a concrete instruction).",
        args_schema=CallAgentArgs,
    )
    return [search_tool, code_tool]


def planner_node(state: LaoyuGraphState) -> dict:
    writer = _writer()
    task = state["task"]
    last_error = state.get("last_error", "")
    revising = bool(state.get("todos")) and bool(last_error)

    # Shared accumulator mutated by TodoWriteTool interception + delegation tools.
    work: dict[str, Any] = {
        "plan_summary": state.get("plan_summary", "") or "",
        "todos": list(state.get("todos", []) or []),
        "acceptance_criteria": list(state.get("acceptance_criteria", []) or []),
        "verification_commands": list(state.get("verification_commands", []) or []),
        "research_notes": state.get("research_notes", "") or "",
        "sources": list(state.get("sources", []) or []),
        "handoffs": list(state.get("agent_handoffs", []) or []),
        "code_agent_summary": state.get("code_agent_summary", "") or "",
    }

    tools = [build_todo_write_tool(), *_supervisor_delegation_tools(state, writer, work)]
    tool_map = {t.name: t for t in tools}
    agent = _model(state).bind_tools(tools)

    if revising:
        human = SUPERVISE_REVISE_TEMPLATE.format(
            task=task,
            plan_summary=work["plan_summary"],
            todos=_todos_text(work["todos"]),
            last_error=last_error,
            research_notes=_clip(work["research_notes"]) or "(none)",
        )
    else:
        human = SUPERVISE_TEMPLATE.format(task=task)

    # Inject the layered memory the supervisor should reason over.
    memory = build_layered_memory(state, node="planner")
    writer(memory_event(memory, node="planner"))
    human = f"{human}\n\n{_memory_section(memory)}"
    messages = [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=human)]

    last_ai = ""
    for event in react_steps(agent, tool_map, messages, max_loops=SUPERVISOR_MAX_LOOPS):
        if event["type"] == "ai_message":
            last_ai = event["content"] or last_ai
        elif event["type"] == "tool_call" and event["name"] == "TodoWriteTool":
            # TodoWriteTool is a structured-output vehicle: read the plan off the
            # call args (raw dicts) rather than executing it for a value.
            plan = event.get("args", {}) or {}
            work["plan_summary"] = str(plan.get("plan_summary", work["plan_summary"]))
            new_todos = _normalize_todos(plan.get("todos", []))
            if new_todos:
                work["todos"] = new_todos
            new_ac = [str(x) for x in plan.get("acceptance_criteria", [])]
            if new_ac:
                work["acceptance_criteria"] = new_ac
            new_vc = [str(x) for x in plan.get("verification_commands", [])]
            if new_vc:
                work["verification_commands"] = new_vc
            writer(
                {
                    "type": "plan",
                    "node": "planner",
                    "revised": revising,
                    "plan_summary": work["plan_summary"],
                    "todos": work["todos"],
                    "acceptance_criteria": work["acceptance_criteria"],
                    "verification_commands": work["verification_commands"],
                }
            )
        writer({**event, "node": "planner"})

    writer({"type": "supervisor_summary", "node": "planner", "content": last_ai})
    return {
        "plan_summary": work["plan_summary"],
        "todos": work["todos"],
        "acceptance_criteria": work["acceptance_criteria"],
        "verification_commands": work["verification_commands"],
        "research_notes": work["research_notes"],
        "sources": work["sources"],
        "agent_handoffs": work["handoffs"],
        "code_agent_summary": work["code_agent_summary"],
        "last_error": "",  # consumed: cleared so a fresh attempt starts clean
        # After planning, the context_monitor should route on toward verification.
        "context_next_node": "verifier",
        # Lightweight record only (no tool/reasoning payload) — safe across attempts.
        "messages": [AIMessage(content=f"[planner] {last_ai}")],
    }


# --------------------------------------------------------------------------- #
# context management (stage-4)
# --------------------------------------------------------------------------- #
def context_monitor_node(state: LaoyuGraphState) -> dict:
    """Estimate the live token footprint and flag whether compression is needed.

    Counts ``messages + [layered-memory payload]`` — the two things actually spliced
    into node prompts — so the trigger tracks the real inference-time context, not
    the untruncated raw state. ``context_next_node`` is honoured verbatim (set by
    planner=verifier, by verifier=planner/final), which is how the stage-3
    ``max_attempts`` cap survives the extra hop.
    """
    writer = _writer()
    messages = list(state.get("messages", []) or [])
    memory = build_layered_memory(state, node="context_monitor")
    memory_msg = HumanMessage(content=format_layered_memory_for_prompt(memory))

    limit = int(
        state.get("context_token_limit")
        or os.environ.get("LAOYU_CONTEXT_TOKEN_LIMIT")
        or DEFAULT_CONTEXT_TOKEN_LIMIT
    )
    try:
        token_count = _model(state).get_num_tokens_from_messages(messages + [memory_msg])
    except Exception:  # noqa: BLE001 - token counting must never crash the graph
        text = "".join(_msg_text(m) for m in messages) + memory_msg.content
        token_count = len(text) // 4

    should_compress = token_count > limit
    next_node = state.get("context_next_node", "verifier")
    writer(
        {
            "type": "context_monitor",
            "node": "context_monitor",
            "token_count": token_count,
            "token_limit": limit,
            "should_compress": should_compress,
            "next_node": next_node,
        }
    )
    return {
        "context_token_count": token_count,
        "context_token_limit": limit,
        "context_should_compress": should_compress,
        "context_next_node": next_node,
        "memory_snapshot": memory,
    }


def _deterministic_compression_summary(state: LaoyuGraphState, memory: dict) -> str:
    """Fallback summary so compression always makes progress if the LLM/JSON fails."""
    wm = memory.get("working_memory", {})
    lines = [
        f"Task: {wm.get('task', '')}",
        f"Plan: {wm.get('plan_summary', '')}",
        "Todos:",
        _todos_text(state.get("todos", []) or []),
        f"Latest code summary: {wm.get('code_agent_summary', '')}",
        f"Latest verifier note: {wm.get('verifier_summary', '')}",
        f"Last error: {wm.get('last_error', '')}",
        f"Attempts: {wm.get('attempts', 0)}/{wm.get('max_attempts', 3)}",
    ]
    return "\n".join(lines)


def context_compressor_node(state: LaoyuGraphState) -> dict:
    """Compress the context into a compact summary, reset the window, persist it.

    Asks the model to distil messages + memory into resume-critical JSON, replaces
    the whole message window with one AIMessage(summary) (RemoveMessage +
    REMOVE_ALL_MESSAGES), writes the summary to HISTORY_SUMMARY.md, and shrinks the
    growing state fields now that they are captured in the summary.
    """
    writer = _writer()
    runtime: RuntimeState = state["runtime"]
    messages = list(state.get("messages", []) or [])
    memory = build_layered_memory(state, node="context_compressor")

    transcript = (
        "\n\n".join(f"[{type(m).__name__}] {_msg_text(m)}" for m in messages)
        or "(empty transcript)"
    )
    payload = (
        "Message transcript so far:\n"
        + transcript
        + "\n\nLayered memory snapshot:\n"
        + format_layered_memory_for_prompt(memory)
    )

    summary = ""
    try:
        response = _model(state).invoke(
            [
                SystemMessage(content=CONTEXT_COMPRESSION_PROMPT),
                HumanMessage(content=payload),
            ]
        )
        verdict = _parse_json(response.content or "")
        summary = str(verdict.get("summary", "")).strip()
    except Exception:  # noqa: BLE001 - deterministic fallback below
        summary = ""
    if not summary:
        summary = _deterministic_compression_summary(state, memory)

    write_history_summary(runtime, summary)

    # Shrink the growing state fields now that they live in the summary.
    research_notes = _short_text(state.get("research_notes", ""), 1600)
    handoffs = _trim_handoffs(state.get("agent_handoffs", []))
    code_agent_summary = _short_text(state.get("code_agent_summary", ""), 1000)

    new_messages = [RemoveMessage(id=REMOVE_ALL_MESSAGES), AIMessage(content=summary)]

    try:
        after_tokens = _model(state).get_num_tokens_from_messages(
            [
                AIMessage(content=summary),
                HumanMessage(content=format_layered_memory_for_prompt(memory)),
            ]
        )
    except Exception:  # noqa: BLE001
        after_tokens = len(summary) // 4

    event: CompressionEvent = {
        "node": "context_compressor",
        "before_tokens": int(state.get("context_token_count", 0) or 0),
        "after_tokens": int(after_tokens),
        "summary_chars": len(summary),
        "removed_messages": len(messages),
    }
    writer({"type": "compression", **event})

    return {
        "messages": new_messages,
        "context_summary": _short_text(summary, 1600),
        "context_token_count": after_tokens,
        "context_should_compress": False,
        "research_notes": research_notes,
        "agent_handoffs": handoffs,
        "code_agent_summary": code_agent_summary,
        "history_summary": summary,
        "compression_events": list(state.get("compression_events", []) or []) + [event],
    }


# --------------------------------------------------------------------------- #
# verifier
# --------------------------------------------------------------------------- #
# Strip a leading `cd <absolute-path> &&|;` that the supervisor sometimes prepends.
# Verification commands already run with cwd=workspace (see _run_verification), so
# an absolute cd (e.g. `cd /workspace &&`) is the model wrongly assuming a mount
# point that does not exist. Relative `cd` is left alone. We treat the command
# string as untrusted input and normalise it at the boundary.
_LEADING_ABS_CD = re.compile(r"""^\s*cd\s+(['"]?)/[^&;|]*\1\s*(?:&&|;|$)\s*""")


def _sanitize_command(cmd: str) -> str:
    """Drop leading absolute-path ``cd`` prefixes; commands run in the workspace."""
    prev = None
    out = cmd
    while prev != out:
        prev = out
        out = _LEADING_ABS_CD.sub("", out, count=1)
    return out.strip()


def _run_verification(
    runtime: RuntimeState, commands: list[str]
) -> list[VerificationResult]:
    results: list[VerificationResult] = []
    for raw in commands:
        cmd = _sanitize_command(raw)
        if not cmd:  # e.g. the command was only `cd /workspace` — nothing to run.
            continue
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(runtime.workspace),
                capture_output=True,
                text=True,
                timeout=VERIFY_CMD_TIMEOUT,
            )
            results.append(
                VerificationResult(
                    command=cmd,
                    ok=proc.returncode == 0,
                    exit_code=proc.returncode,
                    stdout=_clip(proc.stdout),
                    stderr=_clip(proc.stderr),
                )
            )
        except subprocess.TimeoutExpired:
            results.append(
                VerificationResult(
                    command=cmd,
                    ok=False,
                    exit_code=None,
                    stdout="",
                    stderr=f"timed out after {VERIFY_CMD_TIMEOUT}s",
                )
            )
        except OSError as exc:
            results.append(
                VerificationResult(
                    command=cmd, ok=False, exit_code=None, stdout="", stderr=str(exc)
                )
            )
    return results


def _apply_verdict_to_todos(
    todos: list[TodoItem], passed: bool, reason: str
) -> list[TodoItem]:
    out: list[TodoItem] = []
    for t in todos:
        nt = dict(t)
        if passed:
            nt["status"] = "completed"
        elif nt.get("status") != "completed":
            nt["status"] = "blocked"
            nt["note"] = reason[:200] or nt.get("note", "")
        out.append(nt)  # type: ignore[arg-type]
    return out


def verifier_node(state: LaoyuGraphState) -> dict:
    writer = _writer()
    runtime: RuntimeState = state["runtime"]

    ro_tools = build_read_only_tools(runtime)
    tool_map = {t.name: t for t in ro_tools}
    agent = _model(state).bind_tools(ro_tools)

    human = VERIFIER_TEMPLATE.format(
        task=state["task"],
        plan_summary=state.get("plan_summary", ""),
        acceptance=_bullets(state.get("acceptance_criteria", [])),
        commands=_bullets(state.get("verification_commands", [])),
        code_agent_summary=state.get("code_agent_summary", ""),
        sources=_sources_text(state.get("sources", [])),
    )

    memory = build_layered_memory(state, node="verifier")
    writer(memory_event(memory, node="verifier"))
    human = f"{human}\n\n{_memory_section(memory)}"
    messages = [SystemMessage(content=VERIFIER_PROMPT), HumanMessage(content=human)]

    last_ai = ""
    for event in react_steps(agent, tool_map, messages, max_loops=VERIFIER_MAX_LOOPS):
        if event["type"] == "ai_message":
            last_ai = event["content"] or last_ai
        writer({**event, "node": "verifier"})

    verdict = _parse_json(last_ai)
    llm_passed = bool(verdict.get("passed", False))
    reason = str(verdict.get("reason", ""))
    checks = _normalize_checks(verdict.get("checks", []))
    next_instr = str(verdict.get("recommended_next_instruction", ""))

    # Objective grounding: real exit codes decide alongside the LLM verdict.
    results = _run_verification(runtime, state.get("verification_commands", []))
    cmds_ok = all(r["ok"] for r in results) if results else True
    passed = llm_passed and cmds_ok

    attempts = state.get("attempts", 0) + 1
    exhausted = attempts >= state.get("max_attempts", 3)
    update: dict[str, Any] = {
        "passed": passed,
        "attempts": attempts,
        "verification_results": results,
        "verification_checks": checks,
        "verifier_summary": reason or last_ai,
        "todos": _apply_verdict_to_todos(state.get("todos", []), passed, reason),
        # Preserve the stage-3 cap through the extra context_monitor hop: encode
        # the next destination here so the monitor/compressor routers stay dumb.
        "context_next_node": "final" if (passed or exhausted) else "planner",
    }
    if not passed:
        err = reason or "verification failed"
        failed = [f"`{r['command']}` (exit={r['exit_code']})" for r in results if not r["ok"]]
        if failed:
            err += " | failing commands: " + "; ".join(failed)
        if next_instr:
            err += f" | next: {next_instr}"
        update["last_error"] = err

    writer(
        {
            "type": "verdict",
            "node": "verifier",
            "passed": passed,
            "llm_passed": llm_passed,
            "commands_ok": cmds_ok,
            "reason": reason,
            "checks": checks,
            "verification_results": results,
            "attempts": attempts,
            "recommended_next_instruction": next_instr,
        }
    )
    return update


# --------------------------------------------------------------------------- #
# final
# --------------------------------------------------------------------------- #
def _deterministic_report(state: LaoyuGraphState) -> str:
    passed = state.get("passed", False)
    lines = [
        f"STATUS: {'PASSED' if passed else 'FAILED'} "
        f"(after {state.get('attempts', 0)} attempt(s))",
        "",
        f"Task: {state.get('task', '')}",
        "",
        f"Plan: {state.get('plan_summary', '')}",
        "",
        "Todos:",
        _todos_text(state.get("todos", [])),
        "",
        "Verification results:",
        _results_text(state.get("verification_results", [])),
    ]
    sources = state.get("sources", [])
    if sources:
        lines += ["", "Sources:", _sources_text(sources)]
    if not passed and state.get("last_error"):
        lines += ["", f"Remaining issue: {state['last_error']}"]
    return "\n".join(lines)


def final_node(state: LaoyuGraphState) -> dict:
    writer = _writer()
    passed = state.get("passed", False)
    report = _deterministic_report(state)

    # Polish into prose with the LLM; fall back to the raw report on any failure.
    text = report
    try:
        response = _model(state).invoke(
            [SystemMessage(content=FINAL_PROMPT), HumanMessage(content=report)]
        )
        if response.content and response.content.strip():
            text = response.content.strip()
    except Exception:  # noqa: BLE001 - the deterministic report is a fine fallback
        pass

    writer({"type": "final", "node": "final", "passed": passed, "content": text})
    return {"final_answer": text, "passed": passed}


# --------------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------------- #
def intent_route_fn(state: LaoyuGraphState) -> str:
    """Entry graph route: chat stays local; workflow returns to the main graph."""
    return "chat_responder" if state.get("intent_route") == "chat" else "planner"


def context_monitor_route(state: LaoyuGraphState) -> str:
    """After monitoring: finish on success, compress if over budget, else continue.

    The ``max_attempts`` cap is *not* re-checked here — it is already encoded in
    ``context_next_node`` by the verifier (``final`` when exhausted).
    """
    if state.get("passed"):
        return "final"
    if state.get("context_should_compress"):
        return "context_compressor"
    return state.get("context_next_node", "verifier")


def context_compressor_route(state: LaoyuGraphState) -> str:
    """After compressing: go wherever the monitor was originally headed."""
    return state.get("context_next_node", "verifier")
