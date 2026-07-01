"""Shell command tool, executed inside the workspace with a timeout."""

from __future__ import annotations

import subprocess

from ..core.state import RuntimeState

DEFAULT_TIMEOUT = 30
MAX_OUTPUT_CHARS = 20_000


def bash(state: RuntimeState, command: str, timeout_seconds: int = DEFAULT_TIMEOUT) -> str:
    """Run ``command`` via the shell with ``cwd`` set to the workspace.

    Captures stdout+stderr and the exit code. Enforces ``timeout_seconds`` so a
    hung command cannot block the agent.
    """
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(state.workspace),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout_seconds}s"
    except OSError as exc:
        return f"Error: could not run command: {exc}"

    output = (proc.stdout or "") + (proc.stderr or "")
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    return f"(exit code {proc.returncode})\n{output}".rstrip()
