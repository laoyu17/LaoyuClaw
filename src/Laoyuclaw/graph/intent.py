"""Stage-6 intent routing and lightweight chat nodes."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from ..prompts.stage6 import CHAT_RESPONDER_PROMPT, INTENT_ROUTER_PROMPT
from .common import _model, _msg_text, _parse_json
from .state import LaoyuGraphState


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


def intent_route_fn(state: LaoyuGraphState) -> str:
    """Entry graph route: chat stays local; workflow returns to the main graph."""
    return "chat_responder" if state.get("intent_route") == "chat" else "planner"
