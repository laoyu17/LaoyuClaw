"""Verifier node and objective command-check helpers."""

from __future__ import annotations

import re
import subprocess
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..core.react import react_steps
from ..core.state import RuntimeState
from ..prompts.stage3 import VERIFIER_PROMPT, VERIFIER_TEMPLATE
from ..tools.registry import build_read_only_tools
from .common import (
    _bullets,
    _clip,
    _memory_section,
    _model,
    _parse_json,
    _sources_text,
    _writer,
)
from .memory import build_layered_memory, memory_event
from .state import LaoyuGraphState, TodoItem, VerificationCheck, VerificationResult

VERIFIER_MAX_LOOPS = 6
VERIFY_CMD_TIMEOUT = 60

_LEADING_ABS_CD = re.compile(r"""^\s*cd\s+(['"]?)/[^&;|]*\1\s*(?:&&|;|$)\s*""")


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


def _sanitize_command(cmd: str) -> str:
    """Drop leading absolute-path ``cd`` prefixes; commands run in the workspace."""
    prev = None
    out = cmd
    while prev != out:
        prev = out
        out = _LEADING_ABS_CD.sub("", out, count=1)
    return out.strip()


def _run_verification(runtime: RuntimeState, commands: list[str]) -> list[VerificationResult]:
    results: list[VerificationResult] = []
    for raw in commands:
        cmd = _sanitize_command(raw)
        if not cmd:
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
