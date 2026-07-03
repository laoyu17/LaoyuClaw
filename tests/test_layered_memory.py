"""Deterministic (no-API) tests for the stage-4 layered memory + context mgmt.

Anti-demoware stance: inputs here are freshly constructed in the test (not
fixtures the implementation was tuned on), and assertions check *properties*
(truncation length, ordering, that model output is routed through, that files
are actually written) rather than echoing a constant the code returns.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from Laoyuclaw.core.state import RuntimeState
from Laoyuclaw.graph import context, memory, nodes
from Laoyuclaw.graph.workflow import build_workflow


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def test_short_text_truncates_and_marks():
    long = "Z" * 5000  # fresh, not a fixture
    out = memory._short_text(long, 1600)
    assert out.endswith(" ...")
    assert len(out) <= 1600 + 4
    assert out.startswith("Z" * 100)
    # short text is returned untouched
    assert memory._short_text("hello", 1600) == "hello"
    assert memory._short_text("", 10) == ""
    assert memory._short_text(None, 10) == ""


def test_trim_handoffs_keeps_last_six_in_order():
    handoffs = [{"instruction": f"step-{i}"} for i in range(9)]
    trimmed = memory._trim_handoffs(handoffs)
    assert [h["instruction"] for h in trimmed] == [f"step-{i}" for i in range(3, 9)]
    assert memory._trim_handoffs([]) == []


def test_read_notepad_and_history(tmp_path):
    rt = RuntimeState(workspace=tmp_path)
    assert memory.read_notepad(rt) == {"exists": False, "content": ""}
    assert memory.read_history_summary(rt) == {"exists": False, "content": ""}
    (tmp_path / memory.NOTEPAD_FILE).write_text("- durable note\n", encoding="utf-8")
    memory.write_history_summary(rt, "compressed history here")
    assert memory.read_notepad(rt)["exists"] is True
    hs = memory.read_history_summary(rt)
    assert hs["exists"] is True and "compressed history here" in hs["content"]


def test_build_layered_memory_shape(tmp_path):
    rt = RuntimeState(workspace=tmp_path)
    (tmp_path / memory.NOTEPAD_FILE).write_text("- a durable note\n", encoding="utf-8")
    state = {
        "runtime": rt,
        "task": "do a thing",
        "session_id": "sess123",
        "attempts": 2,
        "research_notes": "R" * 4000,
        "sources": [{"title": "T", "url": "http://x", "score": 0.9}],
        "agent_handoffs": [{"instruction": f"h{i}"} for i in range(8)],
    }
    mem = memory.build_layered_memory(state, node="planner")
    assert set(mem) == {"rules", "working_memory", "history_summary_store"}
    wm = mem["working_memory"]
    assert wm["node"] == "planner"
    assert wm["session_id"] == "sess123"
    assert wm["session_turn"] == 2  # falls back to attempts
    # research notes truncated
    assert wm["research_notes"].endswith(" ...")
    # sources reduced to title/url only (score dropped)
    assert wm["sources"] == [{"title": "T", "url": "http://x"}]
    # handoffs trimmed to 6
    assert len(wm["agent_handoffs"]) == 6
    hs = mem["history_summary_store"]
    assert hs["notepad_exists"] is True
    assert "a durable note" in hs["notepad"]
    # JSON serialisable
    assert isinstance(memory.format_layered_memory_for_prompt(mem), str)
    json.loads(memory.format_layered_memory_for_prompt(mem))


# --------------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------------- #
def test_context_monitor_route():
    assert nodes.context_monitor_route({"passed": True}) == "final"
    assert (
        nodes.context_monitor_route({"context_should_compress": True})
        == "context_compressor"
    )
    assert (
        nodes.context_monitor_route({"context_next_node": "planner"}) == "planner"
    )
    assert nodes.context_monitor_route({}) == "verifier"
    # passed beats should_compress
    assert (
        nodes.context_monitor_route({"passed": True, "context_should_compress": True})
        == "final"
    )


def test_context_compressor_route_follows_next_node():
    assert nodes.context_compressor_route({"context_next_node": "final"}) == "final"
    assert nodes.context_compressor_route({}) == "verifier"


# --------------------------------------------------------------------------- #
# monitor / compressor nodes (stub model → hermetic)
# --------------------------------------------------------------------------- #
class _StubModel:
    def __init__(self, content="", tokens=1000):
        self._content = content
        self._tokens = tokens

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return SimpleNamespace(content=self._content)

    def get_num_tokens_from_messages(self, messages):
        return self._tokens


def test_context_monitor_flags_compression(tmp_path, monkeypatch):
    monkeypatch.setattr(context, "_model", lambda state, **k: _StubModel(tokens=1000))
    rt = RuntimeState(workspace=tmp_path)
    base = {"runtime": rt, "task": "t", "messages": [], "context_next_node": "verifier"}

    over = context.context_monitor_node({**base, "context_token_limit": 10})
    assert over["context_should_compress"] is True
    assert over["context_token_count"] == 1000
    assert over["context_next_node"] == "verifier"

    under = context.context_monitor_node({**base, "context_token_limit": 10_000_000})
    assert under["context_should_compress"] is False


def test_context_compressor_writes_history_and_resets_window(tmp_path, monkeypatch):
    payload = json.dumps(
        {
            "summary": "COMPRESSED-XYZ marker",
            "active_goal": "g",
            "open_todos": [],
        }
    )
    monkeypatch.setattr(
        context, "_model", lambda state, **k: _StubModel(content=payload, tokens=7)
    )
    rt = RuntimeState(workspace=tmp_path)
    state = {
        "runtime": rt,
        "task": "t",
        "messages": [HumanMessage(content="old 1"), AIMessage(content="old 2")],
        "research_notes": "R" * 4000,
        "agent_handoffs": [{"instruction": f"h{i}"} for i in range(9)],
        "code_agent_summary": "C" * 4000,
        "context_token_count": 999,
        "compression_events": [],
    }
    out = context.context_compressor_node(state)

    # model summary routed through to disk + state (not a hardcoded constant)
    hist = (tmp_path / memory.HISTORY_SUMMARY_FILE).read_text(encoding="utf-8")
    assert "COMPRESSED-XYZ marker" in hist
    assert out["history_summary"] == "COMPRESSED-XYZ marker"

    # message window is reset: RemoveMessage(ALL) + single AIMessage(summary)
    msgs = out["messages"]
    assert isinstance(msgs[0], RemoveMessage) and msgs[0].id == REMOVE_ALL_MESSAGES
    assert isinstance(msgs[1], AIMessage) and "COMPRESSED-XYZ" in msgs[1].content

    assert out["context_should_compress"] is False
    assert out["context_token_count"] == 7
    # growing fields shrunk
    assert out["research_notes"].endswith(" ...")
    assert len(out["agent_handoffs"]) == 6
    # compression event recorded with before/after
    ev = out["compression_events"][-1]
    assert ev["before_tokens"] == 999 and ev["after_tokens"] == 7
    assert ev["removed_messages"] == 2


def test_compressor_falls_back_when_model_returns_no_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(
        context, "_model", lambda state, **k: _StubModel(content="not json", tokens=3)
    )
    rt = RuntimeState(workspace=tmp_path)
    state = {
        "runtime": rt,
        "task": "build fizzbuzz",
        "plan_summary": "plan-A",
        "messages": [],
        "todos": [{"id": "t1", "content": "write code", "status": "pending", "note": ""}],
    }
    out = context.context_compressor_node(state)
    # deterministic fallback still captures the task so work can resume
    assert "build fizzbuzz" in out["history_summary"]
    assert "plan-A" in out["history_summary"]


# --------------------------------------------------------------------------- #
# topology
# --------------------------------------------------------------------------- #
def test_build_workflow_topology():
    app = build_workflow()
    names = set(app.get_graph().nodes)
    for n in ("planner", "context_monitor", "context_compressor", "verifier", "final"):
        assert n in names
