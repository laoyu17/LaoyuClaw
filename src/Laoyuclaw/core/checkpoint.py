"""Checkpointing: durable, human-readable run snapshots under the workspace.

Every meaningful step the workflow takes, ``CheckpointManager.save`` writes a
snapshot to ``<workspace>/.laoyuclaw/checkpoints/`` so a run can be inspected or
resumed later:

- ``checkpoint.json`` — resume-critical status summary (task, plan, todos,
  attempts, verification commands, git commit, file manifest).
- ``RECOVERY.md``     — the same, human-readable, with the resume command.
- ``workspace_git/``  — a *separate* git dir (git-dir outside the work-tree's
  ``.git`` slot) that snapshots the workspace files without dropping a ``.git``
  into the project the agent is building. ``.laoyuclaw/`` is excluded.
- strict mode also writes ``state.json`` (full serialisable state) and appends
  every custom event to ``events.jsonl``.

Resume is **coarse** (see design.md §stage-5): the workspace files are already on
disk, so ``load`` just returns the saved status summary; the workflow re-enters
from ``planner`` carrying the prior plan/todos/history. Modes: ``light`` (default),
``strict``, ``off``.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

VALID_CHECKPOINT_MODES = {"light", "strict", "off"}
DEFAULT_CHECKPOINT_MODE = "light"

CHECKPOINT_DIRNAME = ".laoyuclaw"


def normalize_checkpoint_mode(mode: str | None) -> str:
    """Return a valid checkpoint mode; unknown values fall back to ``light``."""
    if mode in VALID_CHECKPOINT_MODES:
        return mode  # type: ignore[return-value]
    return DEFAULT_CHECKPOINT_MODE


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resume_command(workspace: Path) -> str:
    """Return the CLI command that resumes this workspace."""
    return f"laoyuclaw --resume {workspace}"


def workspace_manifest(workspace: Path, *, limit: int = 500) -> list[dict]:
    """List workspace files (relative path + size), excluding ``.laoyuclaw/``."""
    files: list[dict] = []
    for path in sorted(workspace.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(workspace)
        if rel.parts and rel.parts[0] == CHECKPOINT_DIRNAME:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        files.append({"path": str(rel), "size": size})
        if len(files) >= limit:
            break
    return files


def snapshot_workspace_git(workspace: Path, git_dir: Path, message: str) -> Optional[str]:
    """Commit the workspace to a dedicated git dir; return the commit hash or None.

    Uses ``--git-dir``/``--work-tree`` so the project the agent builds never gets a
    stray ``.git``. Excludes ``.laoyuclaw/`` so the snapshot repo does not try to
    track itself. Any failure (git missing, etc.) degrades gracefully to None.
    """
    base = ["git", "--git-dir", str(git_dir), "--work-tree", str(workspace)]
    try:
        if not (git_dir / "HEAD").exists():
            git_dir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(base + ["init", "-q"], check=True, capture_output=True, text=True)
            (git_dir / "info").mkdir(exist_ok=True)
            (git_dir / "info" / "exclude").write_text(f"/{CHECKPOINT_DIRNAME}/\n", encoding="utf-8")
            subprocess.run(base + ["config", "user.email", "laoyuclaw@local"], check=True, capture_output=True, text=True)
            subprocess.run(base + ["config", "user.name", "LaoyuClaw"], check=True, capture_output=True, text=True)
        subprocess.run(base + ["add", "-A"], check=True, capture_output=True, text=True)
        subprocess.run(
            base + ["commit", "-q", "--allow-empty", "-m", message],
            check=True, capture_output=True, text=True,
        )
        rev = subprocess.run(base + ["rev-parse", "HEAD"], capture_output=True, text=True)
        return rev.stdout.strip() or None
    except Exception:  # noqa: BLE001 - git is best-effort; checkpoint works without it
        return None


def _serializable_state(state: dict) -> dict:
    """A JSON-friendly view of the graph state (drops runtime, flattens messages)."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if key == "runtime":
            continue
        if key == "messages":
            out["messages"] = [
                {"type": type(m).__name__, "content": getattr(m, "content", "")}
                for m in (value or [])
            ]
            continue
        out[key] = value
    return out


def build_recovery_markdown(payload: dict) -> str:
    """Render RECOVERY.md from a checkpoint payload."""
    todos = payload.get("todos", []) or []
    todo_lines = "\n".join(
        f"  - [{t.get('status', '?')}] {t.get('id', '?')}: {t.get('content', '')}"
        for t in todos
    ) or "  (none)"
    manifest = payload.get("manifest", []) or []
    file_lines = "\n".join(f"  - {f['path']} ({f['size']}B)" for f in manifest) or "  (none)"
    commands = payload.get("verification_commands", []) or []
    cmd_lines = "\n".join(f"  $ {c}" for c in commands) or "  (none)"
    return (
        f"# LaoyuClaw Recovery\n\n"
        f"- **Task**: {payload.get('task', '')}\n"
        f"- **Status**: {payload.get('status', '')} (latest node: {payload.get('latest_node', '')})\n"
        f"- **Attempts**: {payload.get('attempts', 0)}/{payload.get('max_attempts', 3)}"
        f"  ·  passed={payload.get('passed', False)}\n"
        f"- **Saved at**: {payload.get('saved_at', '')}\n"
        f"- **Checkpoint mode**: {payload.get('mode', '')}\n"
        f"- **Git snapshot**: {payload.get('git_commit') or '(none)'}\n\n"
        f"## Plan\n{payload.get('plan_summary', '') or '(none)'}\n\n"
        f"## Todos\n{todo_lines}\n\n"
        f"## Verification commands\n{cmd_lines}\n\n"
        f"## Workspace files\n{file_lines}\n\n"
        f"## Resume\n```\n{payload.get('resume_command', '')}\n```\n"
    )


def checkpoint_saved_event(payload: dict) -> dict:
    """The custom stream event announcing a saved checkpoint."""
    return {
        "type": "checkpoint_saved",
        "node": payload.get("latest_node", ""),
        "status": payload.get("status", ""),
        "path": payload.get("path", ""),
        "git_commit": payload.get("git_commit"),
        "mode": payload.get("mode", ""),
    }


class CheckpointManager:
    """Writes/loads workspace checkpoints for one workflow run."""

    def __init__(self, runtime, task: str = "") -> None:
        self.runtime = runtime
        self.workspace: Path = runtime.workspace
        self.task = task
        self.mode = normalize_checkpoint_mode(getattr(runtime, "checkpoint_mode", "light"))
        self.root = self.workspace / CHECKPOINT_DIRNAME / "checkpoints"
        self.git_dir = self.root / "workspace_git"

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def save(
        self,
        state: dict,
        *,
        status: str = "running",
        latest_node: str | None = None,
        event: dict | None = None,
    ) -> dict | None:
        """Snapshot the run. Returns a ``checkpoint_saved`` event, or None if off."""
        if not self.enabled:
            return None
        self.root.mkdir(parents=True, exist_ok=True)

        if self.mode == "strict":
            if event is not None:
                with (self.root / "events.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            (self.root / "state.json").write_text(
                json.dumps(_serializable_state(state), ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

        manifest = workspace_manifest(self.workspace)
        commit = snapshot_workspace_git(
            self.workspace, self.git_dir, f"checkpoint {status} @ {latest_node} {_now_iso()}"
        )

        payload = {
            "task": self.task or state.get("task", ""),
            "status": status,
            "latest_node": latest_node,
            "saved_at": _now_iso(),
            "mode": self.mode,
            "attempts": state.get("attempts", 0),
            "max_attempts": state.get("max_attempts", 3),
            "passed": state.get("passed", False),
            "plan_summary": state.get("plan_summary", ""),
            "todos": state.get("todos", []),
            "acceptance_criteria": state.get("acceptance_criteria", []),
            "verification_commands": state.get("verification_commands", []),
            "research_notes": state.get("research_notes", ""),
            "sources": state.get("sources", []),
            "code_agent_summary": state.get("code_agent_summary", ""),
            "history_summary": state.get("history_summary", ""),
            "git_commit": commit,
            "manifest": manifest,
            "resume_command": resume_command(self.workspace),
            "path": str(self.root / "checkpoint.json"),
        }
        (self.root / "checkpoint.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        (self.root / "RECOVERY.md").write_text(build_recovery_markdown(payload), encoding="utf-8")
        return checkpoint_saved_event(payload)

    @classmethod
    def load(cls, runtime) -> dict:
        """Load the saved checkpoint payload for coarse resume (raises if absent)."""
        cp = runtime.workspace / CHECKPOINT_DIRNAME / "checkpoints" / "checkpoint.json"
        if not cp.exists():
            raise FileNotFoundError(f"no checkpoint to resume at {cp}")
        return json.loads(cp.read_text(encoding="utf-8"))
