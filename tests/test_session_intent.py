"""Tests for stage-6 session storage and intent routing (no API)."""

from __future__ import annotations

import json

from Laoyuclaw.core.agent import stream_session_events
from Laoyuclaw.core.session import (
    SESSION_FILE,
    SESSION_ROOT,
    append_assistant_turn,
    append_user_turn,
    build_session_context,
    load_or_create_session,
    save_session,
)
from Laoyuclaw.graph import intent
from Laoyuclaw.graph.workflow import build_entry_workflow


class _Resp:
    def __init__(self, content: str) -> None:
        self.content = content


class _QueueModel:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses

    def invoke(self, _messages):
        return _Resp(self.responses.pop(0))


def test_session_roundtrip_and_context(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    session = load_or_create_session(tmp_path)
    turn = append_user_turn(session, "hello")
    append_assistant_turn(session, turn=turn, route="chat", content="hi", summary="said hi")
    save_session(tmp_path, session)

    data = json.loads((tmp_path / SESSION_ROOT / SESSION_FILE).read_text(encoding="utf-8"))
    assert data["session_id"]
    assert data["turn_index"] == 2
    assert data["recent_turns"][0]["role"] == "user"
    assert data["recent_turns"][1]["route"] == "chat"
    assert data["recent_turns"][1]["reply_to"] == turn

    context = build_session_context(tmp_path, data)
    assert "session_id" in context
    assert "app.py" in context
    assert "said hi" in context


def test_intent_router_low_confidence_defaults_workflow(monkeypatch, tmp_path):
    responses = ['{"route":"chat","reason":"maybe small talk","confidence":0.2}']
    monkeypatch.setattr(intent, "_model", lambda state, **kwargs: _QueueModel(responses))

    out = intent.intent_router_node({"task": "继续", "runtime": object()})
    assert out["intent_route"] == "workflow"
    assert out["intent_confidence"] == 0.2


def test_intent_router_invalid_json_defaults_workflow(monkeypatch):
    responses = ["not json"]
    monkeypatch.setattr(intent, "_model", lambda state, **kwargs: _QueueModel(responses))

    out = intent.intent_router_node({"task": "hello", "runtime": object()})
    assert out["intent_route"] == "workflow"
    assert out["intent_confidence"] == 0.0


def test_build_entry_workflow_topology():
    app = build_entry_workflow()
    names = set(app.get_graph().nodes)
    assert {"intent_router", "chat_responder"}.issubset(names)


def test_stream_session_events_chat_branch_saves_turns(monkeypatch, tmp_path):
    responses = [
        '{"route":"chat","reason":"greeting","confidence":0.99}',
        "Hi. I am LaoyuClaw.",
    ]
    monkeypatch.setattr(intent, "_model", lambda state, **kwargs: _QueueModel(responses))

    events = list(
        stream_session_events(
            "hello",
            session_workspace=tmp_path,
            checkpoint_mode="off",
            trace_mode="off",
        )
    )
    assert [e["type"] for e in events] == ["session", "intent_route", "final_answer"]
    assert events[-1]["route"] == "chat"
    assert events[-1]["content"] == "Hi. I am LaoyuClaw."

    data = json.loads((tmp_path / SESSION_ROOT / SESSION_FILE).read_text(encoding="utf-8"))
    assert data["turn_index"] == 2
    assert [t["role"] for t in data["recent_turns"]] == ["user", "assistant"]


def test_tui_imports():
    from Laoyuclaw.cli.tui import LaoyuClawTuiApp

    assert LaoyuClawTuiApp.__name__ == "LaoyuClawTuiApp"
