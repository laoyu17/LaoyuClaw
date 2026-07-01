"""The four workflow nodes plus the verifier routing function.

planner_node  -> produces/revises the plan (via TodoWriteTool structured output)
actor_node    -> executes the plan with the full toolset (ReAct sub-loop)
verifier_node -> judges the result (read-only inspection) AND runs the objective
                 verification_commands; passed = LLM verdict AND all commands ok
final_node    -> formats the outcome into final_answer

Nodes emit per-step events through ``get_stream_writer()`` so the caller's
``graph.stream(stream_mode=["updates","custom"])`` can render live progress.
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer

from ..core.agent import react_steps
from ..core.state import RuntimeState
from ..prompts.stage2 import (
    ACTOR_PROMPT,
    ACTOR_TEMPLATE,
    FINAL_PROMPT,
    PLAN_TEMPLATE,
    PLANNER_PROMPT,
    REVISE_TEMPLATE,
    VERIFIER_PROMPT,
    VERIFIER_TEMPLATE,
)
from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from ..tools.registry import build_read_only_tools, build_tools
from ..tools.todo_tools import (
    TODO_STATUSES,
    build_todo_update_tool,
    build_todo_write_tool,
)
from .state import (
    LaoyuGraphState,
    TodoItem,
    VerificationCheck,
    VerificationResult,
)

ACTOR_MAX_LOOPS = 10
VERIFIER_MAX_LOOPS = 6
VERIFY_CMD_TIMEOUT = 60
_CLIP = 4000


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


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "(none)"


def _todos_text(todos: list[TodoItem]) -> str:
    if not todos:
        return "(none)"
    lines = []
    for t in todos:
        note = f" — {t['note']}" if t.get("note") else ""
        lines.append(f"[{t.get('status', 'pending')}] {t.get('id', '?')}: {t.get('content', '')}{note}")
    return "\n".join(lines)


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
    # Fall back to the outermost {...} span.
    start, end = candidate.find("{"), candidate.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return {}
    return {}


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
# planner
# --------------------------------------------------------------------------- #
def _extract_plan(response: Any) -> dict:
    """Read the plan from a TodoWriteTool call, or fall back to JSON content."""
    for call in getattr(response, "tool_calls", None) or []:
        if call.get("name") == "TodoWriteTool":
            return call.get("args", {}) or {}
    return _parse_json(response.content or "")


def planner_node(state: LaoyuGraphState) -> dict:
    writer = _writer()
    task = state["task"]
    todos = state.get("todos") or []
    last_error = state.get("last_error", "")
    revising = bool(todos) and bool(last_error)

    model = _model(state).bind_tools([build_todo_write_tool()])

    if revising:
        human = REVISE_TEMPLATE.format(
            task=task,
            plan_summary=state.get("plan_summary", ""),
            todos=_todos_text(todos),
            last_error=last_error,
            results=_results_text(state.get("verification_results", [])),
        )
    else:
        human = PLAN_TEMPLATE.format(task=task)

    response = model.invoke(
        [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=human)]
    )
    plan = _extract_plan(response)

    update = {
        "plan_summary": str(plan.get("plan_summary", "")),
        "todos": _normalize_todos(plan.get("todos", [])),
        "acceptance_criteria": [str(x) for x in plan.get("acceptance_criteria", [])],
        "verification_commands": [str(x) for x in plan.get("verification_commands", [])],
        "last_error": "",  # consumed: clear so a fresh actor attempt starts clean
    }
    writer(
        {
            "type": "plan",
            "node": "planner",
            "revised": revising,
            "plan_summary": update["plan_summary"],
            "todos": update["todos"],
            "acceptance_criteria": update["acceptance_criteria"],
            "verification_commands": update["verification_commands"],
        }
    )
    return update


# --------------------------------------------------------------------------- #
# actor
# --------------------------------------------------------------------------- #
def _merge_todo_updates(todos: list[TodoItem], updates: list[dict]) -> list[TodoItem]:
    by_id = {t["id"]: dict(t) for t in todos}
    for upd in updates:
        tid = upd.get("id")
        if tid in by_id:
            status = upd.get("status", by_id[tid]["status"])
            if status in TODO_STATUSES:
                by_id[tid]["status"] = status
            if upd.get("note"):
                by_id[tid]["note"] = upd["note"]
    return [by_id[t["id"]] for t in todos]


def actor_node(state: LaoyuGraphState) -> dict:
    writer = _writer()
    runtime: RuntimeState = state["runtime"]

    updates_sink: list[dict] = []
    tools = build_tools(runtime) + [build_todo_update_tool(updates_sink)]
    tool_map = {t.name: t for t in tools}
    agent = _model(state).bind_tools(tools)

    human = ACTOR_TEMPLATE.format(
        task=state["task"],
        plan_summary=state.get("plan_summary", ""),
        todos=_todos_text(state.get("todos", [])),
        acceptance=_bullets(state.get("acceptance_criteria", [])),
        commands=_bullets(state.get("verification_commands", [])),
    )
    messages = [SystemMessage(content=ACTOR_PROMPT), HumanMessage(content=human)]

    last_ai = ""
    for event in react_steps(agent, tool_map, messages, max_loops=ACTOR_MAX_LOOPS):
        if event["type"] == "ai_message":
            last_ai = event["content"] or last_ai
        writer({**event, "node": "actor"})

    merged = _merge_todo_updates(state.get("todos", []), updates_sink)
    writer({"type": "actor_summary", "node": "actor", "content": last_ai})
    return {
        # A lightweight record only (no tool/reasoning payload) — safe to keep
        # across attempts without tripping DeepSeek's reasoning_content rule.
        "messages": [AIMessage(content=f"[actor] {last_ai}")],
        "last_actor_summary": last_ai,
        "todos": merged,
    }


# --------------------------------------------------------------------------- #
# verifier
# --------------------------------------------------------------------------- #
# Strip a leading `cd <absolute-path> &&|;` that the planner sometimes prepends.
# Verification commands already run with cwd=workspace (see _run_verification), so
# an absolute cd (e.g. `cd /workspace &&`) is the model wrongly assuming a mount
# point that does not exist. Relative `cd` is left alone — it works inside the
# workspace. We treat the planner's command string as untrusted input and
# normalise it at the boundary rather than relying on the prompt alone.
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
                    command=cmd, ok=False, exit_code=None, stdout="",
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
        actor_summary=state.get("last_actor_summary", ""),
    )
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
    update: dict[str, Any] = {
        "passed": passed,
        "attempts": attempts,
        "verification_results": results,
        "verification_checks": checks,
        "todos": _apply_verdict_to_todos(state.get("todos", []), passed, reason),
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
def verifier_route(state: LaoyuGraphState) -> str:
    """After verifying: finish on success or exhausted attempts, else replan."""
    if state.get("passed"):
        return "final"
    if state.get("attempts", 0) >= state.get("max_attempts", 3):
        return "final"
    return "planner"
