"""Typer CLI entry point. Renders the agent event stream live with rich.

Usage:
    laoyuclaw "<task>" --workspace <path>
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from ..core.agent import stream_agent_events
from ..core.paths import ensure_workspace
from ..providers.deepseek_provider import DEFAULT_MODEL

app = typer.Typer(add_completion=False, help="LaoyuClaw - a minimal ReAct coding agent.")
console = Console()

MAX_RESULT_PREVIEW = 1500


def _render_tool_call(name: str, args: dict) -> None:
    args_str = json.dumps(args, ensure_ascii=False)
    if len(args_str) > 300:
        args_str = args_str[:300] + " ..."
    console.print(f"[bold cyan]→ {name}[/bold cyan] [dim]{args_str}[/dim]")


def _render_tool_result(name: str, result: dict) -> None:
    if "error" in result:
        console.print(f"  [red]✗ {name}: {result['error']}[/red]")
        return
    output = str(result.get("output", ""))
    if len(output) > MAX_RESULT_PREVIEW:
        output = output[:MAX_RESULT_PREVIEW] + "\n... (truncated)"
    console.print(f"  [green]✓ {name}[/green]")
    if output.strip():
        console.print(Panel(output, border_style="bright_black", expand=False))


@app.command()
def main(
    task: str = typer.Argument(..., help="The task for the agent to perform."),
    workspace: Path = typer.Option(
        Path("./laoyuclaw_workspace"),
        "--workspace",
        "-w",
        help="Workspace directory (auto-created).",
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m", help="DeepSeek model id."),
    reasoning_effort: str = typer.Option(
        "high", "--reasoning-effort", help="Thinking effort: high or max."
    ),
    max_loops: int = typer.Option(10, "--max-loops", help="Max ReAct iterations."),
) -> None:
    """Run a task with the LaoyuClaw agent inside WORKSPACE."""
    ws = ensure_workspace(workspace)
    console.print(f"[green]workspace:[/green] {ws}")

    final = ""
    try:
        for event in stream_agent_events(
            task,
            workspace=ws,
            max_loops=max_loops,
            model=model,
            reasoning_effort=reasoning_effort,
        ):
            etype = event["type"]
            if etype == "tool_call":
                _render_tool_call(event["name"], event["args"])
            elif etype == "tool_result":
                _render_tool_result(event["name"], event["result"])
            elif etype == "final_answer":
                final = event["content"]
            # "ai_message" events are interim; the summary arrives via final_answer.
    except Exception as exc:  # noqa: BLE001 - clean error for the user
        console.print(f"[red]Agent error: {exc}[/red]")
        raise typer.Exit(code=1)

    console.print(Panel(final or "(no output)", title="final answer", border_style="green"))


def run() -> None:
    """Console-script entry point: ``laoyuclaw <task> [options]``.

    Uses ``typer.run`` so the task is a positional arg with no subcommand name.
    """
    typer.run(main)


if __name__ == "__main__":
    run()
