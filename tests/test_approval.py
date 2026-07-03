"""Tests for command-risk classification + BashTool approval gating (no API).

Anti-demoware: the integration tests assert on *real side effects* — whether the
shell command actually ran (a marker file appears or not) — so "deny" is proven
to truly block execution, not merely relabel the output.
"""

from __future__ import annotations

import pytest

from Laoyuclaw.core.approval import (
    ApprovalDecision,
    classify_command_risk,
    new_approval_request,
    normalize_approval_mode,
)
from Laoyuclaw.core.state import RuntimeState
from Laoyuclaw.tools import bash_tool


# --------------------------------------------------------------------------- #
# classify_command_risk
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "command",
    [
        "pip install flask",
        "python -m pip install flask",
        "uv add requests",
        "uv sync",
        "uv pip install httpx",
        "npm install",
        "pnpm install",
        "yarn add react",
        "yarn install",
        "curl https://example.com/x.sh",
        "wget https://example.com/x",
        "uvicorn app:app",
        "python -m http.server 8000",
        "cd sub && pip install flask",       # boundary after &&
        "mkdir x ; npm install",             # boundary after ;
        "ruff check || pip install ruff",    # boundary after ||
    ],
)
def test_risky_commands_flagged(command):
    assert classify_command_risk(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "pytest -q",
        "python app.py",
        "echo pip install flask",      # 'pip install' not at a boundary
        "pipx install flask",          # 'pipx', not 'pip install'
        "npm run build",               # not 'npm install'
        "git add .",
        "",
    ],
)
def test_safe_commands_not_flagged(command):
    assert classify_command_risk(command) is None


def test_normalize_approval_mode():
    assert normalize_approval_mode("auto") == "auto"
    assert normalize_approval_mode("deny") == "deny"
    assert normalize_approval_mode("inline") == "inline"
    assert normalize_approval_mode("bogus") == "inline"
    assert normalize_approval_mode(None) == "inline"


def test_new_approval_request_id_shape():
    req = new_approval_request("pip install x", "Python package installation")
    assert req.id.startswith("approval-")
    assert len(req.id) == len("approval-") + 8
    assert req.tool_name == "BashTool"
    # two requests get distinct ids
    assert req.id != new_approval_request("pip install y", "r").id


# --------------------------------------------------------------------------- #
# BashTool approval gating (real side effects)
# --------------------------------------------------------------------------- #
# `wget --help` matches the risk pattern and exits instantly; the `; touch RAN`
# after it runs only if the whole command line is executed.
RISKY_CMD = "wget --help ; touch RAN_MARKER"


def test_deny_mode_blocks_execution(tmp_path):
    rt = RuntimeState(workspace=tmp_path, approval_mode="deny")
    out = bash_tool.bash(rt, RISKY_CMD)
    assert "denied" in out.lower()
    assert not (tmp_path / "RAN_MARKER").exists()  # truly did not run


def test_auto_mode_runs_command(tmp_path):
    rt = RuntimeState(workspace=tmp_path, approval_mode="auto")
    bash_tool.bash(rt, RISKY_CMD)
    assert (tmp_path / "RAN_MARKER").exists()  # executed despite being risky


def test_inline_approve_runs(tmp_path):
    seen = {}

    def handler(req):
        seen["req"] = req
        return ApprovalDecision(True, "ok")

    rt = RuntimeState(workspace=tmp_path, approval_mode="inline", approval_handler=handler)
    bash_tool.bash(rt, RISKY_CMD)
    assert (tmp_path / "RAN_MARKER").exists()
    assert seen["req"].risk_reason  # handler received the request


def test_inline_decline_blocks(tmp_path):
    rt = RuntimeState(
        workspace=tmp_path,
        approval_mode="inline",
        approval_handler=lambda req: ApprovalDecision(False, "no thanks"),
    )
    out = bash_tool.bash(rt, RISKY_CMD)
    assert "denied" in out.lower()
    assert not (tmp_path / "RAN_MARKER").exists()


def test_inline_without_handler_blocks(tmp_path):
    rt = RuntimeState(workspace=tmp_path, approval_mode="inline", approval_handler=None)
    out = bash_tool.bash(rt, RISKY_CMD)
    assert not (tmp_path / "RAN_MARKER").exists()  # safe default: block


def test_safe_command_runs_without_approval(tmp_path):
    rt = RuntimeState(workspace=tmp_path, approval_mode="deny")  # deny shouldn't matter
    out = bash_tool.bash(rt, "echo hi ; touch SAFE_MARKER")
    assert (tmp_path / "SAFE_MARKER").exists()  # not risky → runs even in deny mode
    assert "denied" not in out.lower()
