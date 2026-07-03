"""Final report node for the workflow graph."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from ..prompts.stage3 import FINAL_PROMPT
from .common import _model, _results_text, _sources_text, _todos_text, _writer
from .state import LaoyuGraphState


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
