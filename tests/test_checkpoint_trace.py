"""Tests for CheckpointManager + TraceRecorder (no API).

Anti-demoware: assertions check real on-disk artifacts and recomputed stats
(manifest excludes .laoyuclaw, resume payload round-trips, event counts match
the events fed in), not constants the code echoes back.
"""

from __future__ import annotations

import json
import shutil

import pytest

from Laoyuclaw.core.state import RuntimeState
from Laoyuclaw.core import checkpoint as cp
from Laoyuclaw.core import trace as tr


def _state(**over):
    base = {
        "task": "build a thing",
        "plan_summary": "the plan",
        "todos": [{"id": "t1", "content": "do it", "status": "pending", "note": ""}],
        "acceptance_criteria": ["works"],
        "verification_commands": ["pytest -q"],
        "attempts": 1,
        "max_attempts": 3,
        "history_summary": "hs",
        "messages": [],
    }
    base.update(over)
    return base


# --------------------------------------------------------------------------- #
# helpers / modes
# --------------------------------------------------------------------------- #
def test_normalize_modes():
    assert cp.normalize_checkpoint_mode("strict") == "strict"
    assert cp.normalize_checkpoint_mode("bogus") == "light"
    assert cp.normalize_checkpoint_mode(None) == "light"
    assert tr.normalize_trace_mode("off") == "off"
    assert tr.normalize_trace_mode("bogus") == "on"


def test_resume_command(tmp_path):
    assert cp.resume_command(tmp_path) == f"laoyuclaw --resume {tmp_path}"


def test_workspace_manifest_excludes_internal(tmp_path):
    (tmp_path / "app.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / ".laoyuclaw" / "checkpoints").mkdir(parents=True)
    (tmp_path / ".laoyuclaw" / "checkpoints" / "junk").write_text("x", encoding="utf-8")
    paths = [f["path"] for f in cp.workspace_manifest(tmp_path)]
    assert "app.py" in paths
    assert not any(p.startswith(".laoyuclaw") for p in paths)


# --------------------------------------------------------------------------- #
# CheckpointManager
# --------------------------------------------------------------------------- #
def test_off_mode_writes_nothing(tmp_path):
    rt = RuntimeState(workspace=tmp_path, checkpoint_mode="off")
    mgr = cp.CheckpointManager(rt, task="t")
    assert mgr.enabled is False
    assert mgr.save(_state(), status="running") is None
    assert not (tmp_path / ".laoyuclaw" / "checkpoints").exists()


def test_light_save_writes_checkpoint_and_recovery(tmp_path):
    (tmp_path / "app.py").write_text("x=1\n", encoding="utf-8")
    rt = RuntimeState(workspace=tmp_path, checkpoint_mode="light")
    mgr = cp.CheckpointManager(rt, task="build a thing")
    ev = mgr.save(_state(), status="running", latest_node="planner")

    assert ev["type"] == "checkpoint_saved"
    root = tmp_path / ".laoyuclaw" / "checkpoints"
    data = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))
    assert data["task"] == "build a thing"
    assert data["todos"][0]["id"] == "t1"
    assert "app.py" in [f["path"] for f in data["manifest"]]
    rec = (root / "RECOVERY.md").read_text(encoding="utf-8")
    assert "build a thing" in rec
    assert "laoyuclaw --resume" in rec
    # light mode does NOT write strict artifacts
    assert not (root / "state.json").exists()
    assert not (root / "events.jsonl").exists()


def test_strict_save_writes_state_and_events(tmp_path):
    rt = RuntimeState(workspace=tmp_path, checkpoint_mode="strict")
    mgr = cp.CheckpointManager(rt, task="t")
    mgr.save(_state(), status="running", latest_node="planner", event={"type": "plan", "todos": []})
    root = tmp_path / ".laoyuclaw" / "checkpoints"
    assert (root / "state.json").exists()
    lines = (root / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[0])["type"] == "plan"


def test_load_roundtrip_and_missing(tmp_path):
    rt = RuntimeState(workspace=tmp_path, checkpoint_mode="light")
    with pytest.raises(FileNotFoundError):
        cp.CheckpointManager.load(rt)
    cp.CheckpointManager(rt, task="build a thing").save(
        _state(attempts=2), status="running", latest_node="verifier"
    )
    data = cp.CheckpointManager.load(rt)
    assert data["task"] == "build a thing"
    assert data["attempts"] == 2


def test_git_snapshot_records_commit(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    (tmp_path / "app.py").write_text("x=1\n", encoding="utf-8")
    rt = RuntimeState(workspace=tmp_path, checkpoint_mode="light")
    cp.CheckpointManager(rt, task="t").save(_state(), status="running", latest_node="planner")
    root = tmp_path / ".laoyuclaw" / "checkpoints"
    assert (root / "workspace_git").exists()  # dedicated git dir, no .git in workspace
    assert not (tmp_path / ".git").exists()
    data = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))
    assert data["git_commit"] and len(data["git_commit"]) >= 7


# --------------------------------------------------------------------------- #
# TraceRecorder
# --------------------------------------------------------------------------- #
def test_trace_off_writes_nothing(tmp_path):
    rt = RuntimeState(workspace=tmp_path, trace_mode="off")
    rec = tr.TraceRecorder(rt, task="t")
    rec.start({"attempts": 0})
    assert rec.end(status="finished", latest_node="final", final_state={}) is None
    assert not (tmp_path / ".laoyuclaw" / "traces").exists()


def test_trace_counts_and_files(tmp_path):
    rt = RuntimeState(workspace=tmp_path, trace_mode="on", trace_id="trace-fixed01")
    rec = tr.TraceRecorder(rt, task="t")
    rec.start({"attempts": 0, "max_attempts": 3})
    rec.record_custom_event({"type": "tool_call", "node": "codeAgent", "name": "BashTool"})
    rec.record_custom_event({"type": "tool_result", "node": "codeAgent", "name": "BashTool", "result": {"error": "boom"}})
    rec.record_custom_event({"type": "tool_result", "node": "codeAgent", "name": "FileWriteTool", "result": {"output": "ok"}})
    rec.record_custom_event({"type": "approval", "mode": "auto", "approved": True, "requires_approval": True, "risk_reason": "pkg"})
    rec.record_custom_event({"type": "handoff", "from_agent": "planner", "to_agent": "codeAgent"})
    rec.record_custom_event({"type": "compression", "before_tokens": 100, "after_tokens": 5})
    rec.record_custom_event({"type": "checkpoint_saved", "status": "running", "node": "planner"})
    rec.record_graph_update({"planner": {}})
    rec.record_graph_update({"verifier": {}})
    rec.record_graph_update({"planner": {}})

    out = rec.end(status="finished", latest_node="final", final_state={"passed": True, "attempts": 1})
    assert out["type"] == "trace_saved"

    root = tmp_path / ".laoyuclaw" / "traces" / "trace-fixed01"
    data = json.loads((root / "trace.json").read_text(encoding="utf-8"))
    assert data["tool_calls"] == 1
    assert data["failed_tool_calls"] == 1
    assert data["approval_count"] == 1
    assert data["handoff_count"] == 1
    assert data["compression_count"] == 1
    assert data["checkpoint_count"] == 1
    assert data["node_visits"] == {"planner": 2, "verifier": 1}
    assert (root / "events.jsonl").exists()
    assert "Timeline" in (root / "timeline.md").read_text(encoding="utf-8")
