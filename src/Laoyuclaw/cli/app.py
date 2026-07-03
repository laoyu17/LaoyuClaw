"""Typer CLI entry point. Renders the workflow event stream with rich.

Usage:
    laoyuclaw "<task>" -w <path> [--approval-mode inline|auto|deny]
             [--checkpoint-mode light|strict|off] [--trace-mode on|off]
    laoyuclaw --resume <workspace>       # coarse-resume a prior run
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..core.agent import stream_workflow_events
from ..core.approval import terminal_approval_handler
from ..core.paths import ensure_workspace
from ..providers.deepseek_provider import DEFAULT_MODEL
from .rich_renderer import render_final, render_interim_event

app = typer.Typer(add_completion=False, help="LaoyuClaw - a plan/act/verify coding agent.")
console = Console()


@app.command()
def main(
    task: Optional[str] = typer.Argument(None, help="The task for the agent to perform."),
    workspace: Path = typer.Option(
        Path("./laoyuclaw_workspace"), "--workspace", "-w", help="Workspace directory (auto-created)."
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m", help="DeepSeek model id."),
    reasoning_effort: str = typer.Option(
        "high", "--reasoning-effort", help="Thinking effort: high or max."
    ),
    max_attempts: int = typer.Option(
        3, "--max-attempts", help="Max plan/act/verify attempts before giving up."
    ),
    approval_mode: str = typer.Option(
        "inline", "--approval-mode", help="Risky-command policy: inline | auto | deny."
    ),
    checkpoint_mode: str = typer.Option(
        "light", "--checkpoint-mode", help="Checkpointing: light | strict | off."
    ),
    trace_mode: str = typer.Option("on", "--trace-mode", help="Execution tracing: on | off."),
    resume: Optional[Path] = typer.Option(
        None, "--resume", help="Coarse-resume a prior run from its workspace directory."
    ),
    tui: bool = typer.Option(False, "--tui", help="Launch the multi-turn Textual TUI."),
) -> None:
    """Run a task through the LaoyuClaw workflow (approval + checkpoint + trace)."""
    resuming = resume is not None
    if tui:
        if resuming:
            console.print("[red]--tui does not support --resume; run resume in the Rich CLI.[/red]")
            raise typer.Exit(code=2)
        from .tui import LaoyuClawTuiApp

        ws = ensure_workspace(workspace)
        LaoyuClawTuiApp(
            workspace=ws,
            initial_task=task,
            model=model,
            reasoning_effort=reasoning_effort,
            max_attempts=max_attempts,
            approval_mode=approval_mode,
            checkpoint_mode=checkpoint_mode,
            trace_mode=trace_mode,
        ).run()
        return

    if not resuming and not task:
        console.print("[red]Provide a task, or use --resume <workspace>.[/red]")
        raise typer.Exit(code=2)

    ws = ensure_workspace(resume if resuming else workspace)
    console.print(
        f"[green]workspace:[/green] {ws}  "
        f"[dim](approval={approval_mode}, checkpoint={checkpoint_mode}, trace={trace_mode}"
        f"{', RESUME' if resuming else ''})[/dim]"
    )

    handler = terminal_approval_handler if approval_mode == "inline" else None

    final = ""
    passed = False
    try:
        for event in stream_workflow_events(
            task,
            workspace=None if resuming else ws,
            resume_workspace=ws if resuming else None,
            max_attempts=max_attempts,
            model=model,
            reasoning_effort=reasoning_effort,
            approval_mode=approval_mode,
            approval_handler=handler,
            checkpoint_mode=checkpoint_mode,
            trace_mode=trace_mode,
        ):
            etype = event["type"]
            if etype == "final_answer":
                final = event["content"]
                passed = event.get("passed", False)
            else:
                render_interim_event(console, event)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted — a checkpoint was saved. Resume with:[/yellow]")
        console.print(f"  laoyuclaw --resume {ws}")
        raise typer.Exit(code=130)
    except Exception as exc:  # noqa: BLE001 - clean error for the user
        console.print(f"[red]Agent error: {exc}[/red]")
        raise typer.Exit(code=1)

    render_final(console, final, passed)


def run() -> None:
    """Console-script entry point: ``laoyuclaw <task> [options]``."""
    typer.run(main)


if __name__ == "__main__":
    run()
