"""Typer CLI entry point. Renders the workflow event stream with rich.

Usage:
    laoyuclaw "<task>" -w <path> [--approval-mode inline|auto|deny]
             [--checkpoint-mode light|strict|off] [--trace-mode on|off]
    laoyuclaw --resume <workspace>       # coarse-resume a prior run
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from ..core.agent import stream_workflow_events
from ..core.approval import terminal_approval_handler
from ..core.paths import ensure_workspace
from ..providers.deepseek_provider import DEFAULT_MODEL

app = typer.Typer(add_completion=False, help="LaoyuClaw - a plan/act/verify coding agent.")
console = Console()

MAX_RESULT_PREVIEW = 1500


def _render_plan(event: dict) -> None:
    tag = "revised plan" if event.get("revised") else "plan"
    lines = [event.get("plan_summary", "")]
    todos = event.get("todos", [])
    if todos:
        lines.append("")
        for t in todos:
            lines.append(f"  • [{t.get('status')}] {t.get('id')}: {t.get('content')}")
    ac = event.get("acceptance_criteria", [])
    if ac:
        lines.append("\nAcceptance criteria:")
        lines += [f"  - {c}" for c in ac]
    vc = event.get("verification_commands", [])
    if vc:
        lines.append("\nVerification commands:")
        lines += [f"  $ {c}" for c in vc]
    console.print(
        Panel("\n".join(lines), title=f"📋 Supervisor ({tag})", border_style="blue", expand=False)
    )


def _render_handoff(event: dict) -> None:
    console.print(
        f"🤝 [bold magenta]{event.get('from_agent')} → {event.get('to_agent')}[/bold magenta] "
        f"[dim]{event.get('instruction', '')[:200]}[/dim]"
    )


def _render_tool_call(node: str, name: str, args: dict) -> None:
    args_str = json.dumps(args, ensure_ascii=False)
    if len(args_str) > 300:
        args_str = args_str[:300] + " ..."
    icon = "🔧" if node in ("actor", "codeAgent") else "🔎"
    console.print(f"{icon} [bold cyan]{node} → {name}[/bold cyan] [dim]{args_str}[/dim]")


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


def _render_approval(event: dict) -> None:
    approved = event.get("approved")
    icon = "✅" if approved else "⛔"
    style = "green" if approved else "red"
    console.print(
        f"{icon} [bold {style}]approval[/bold {style}] "
        f"[dim]({event.get('mode')}) {event.get('risk_reason', '')}: {event.get('command', '')[:120]}[/dim]"
    )


def _render_verdict(event: dict) -> None:
    passed = event.get("passed", False)
    icon = "✅" if passed else "❌"
    style = "green" if passed else "red"
    lines = [
        f"passed={passed} (llm={event.get('llm_passed')}, commands_ok={event.get('commands_ok')})",
        f"reason: {event.get('reason', '')}",
    ]
    checks = event.get("checks", [])
    if checks:
        lines.append("")
        for c in checks:
            mark = "✓" if c.get("passed") else "✗"
            lines.append(f"  {mark} {c.get('name')}: {c.get('detail')}")
    results = event.get("verification_results", [])
    if results:
        lines.append("\ncommands:")
        for r in results:
            state = "ok" if r["ok"] else f"FAIL(exit={r['exit_code']})"
            lines.append(f"  $ {r['command']} -> {state}")
            if not r["ok"] and r.get("stderr"):
                lines.append(f"      {r['stderr'].strip()[:200]}")
    nxt = event.get("recommended_next_instruction")
    if not passed and nxt:
        lines.append(f"\nnext: {nxt}")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"{icon} Verifier (attempt {event.get('attempts')})",
            border_style=style,
            expand=False,
        )
    )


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
            if etype == "plan":
                _render_plan(event)
            elif etype == "handoff":
                _render_handoff(event)
            elif etype == "tool_call":
                _render_tool_call(event.get("node", ""), event["name"], event["args"])
            elif etype == "tool_result":
                _render_tool_result(event["name"], event["result"])
            elif etype == "approval":
                _render_approval(event)
            elif etype == "code_summary":
                if event.get("content", "").strip():
                    console.print(
                        Panel(event["content"], title="🔧 codeAgent", border_style="cyan", expand=False)
                    )
            elif etype == "supervisor_summary":
                if event.get("content", "").strip():
                    console.print(
                        Panel(event["content"], title="🧭 Supervisor", border_style="blue", expand=False)
                    )
            elif etype == "verdict":
                _render_verdict(event)
            elif etype == "resume":
                console.print(
                    f"↩️  [bold]resumed[/bold] [dim]attempts={event.get('attempts')} "
                    f"git={event.get('git_commit') or '-'}[/dim]"
                )
            elif etype == "checkpoint_saved":
                console.print(
                    f"[dim]💾 checkpoint {event.get('status')}@{event.get('node')} "
                    f"git={event.get('git_commit') or '-'}[/dim]"
                )
            elif etype == "trace_saved":
                console.print(f"[dim]📊 trace: {event.get('path')}[/dim]")
            elif etype == "final_answer":
                final = event["content"]
                passed = event.get("passed", False)
            # "ai_message" / "search_results" / "context_monitor" / "compression" are interim.
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted — a checkpoint was saved. Resume with:[/yellow]")
        console.print(f"  laoyuclaw --resume {ws}")
        raise typer.Exit(code=130)
    except Exception as exc:  # noqa: BLE001 - clean error for the user
        console.print(f"[red]Agent error: {exc}[/red]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            final or "(no output)",
            title="📝 Final",
            border_style="green" if passed else "red",
        )
    )


def run() -> None:
    """Console-script entry point: ``laoyuclaw <task> [options]``."""
    typer.run(main)


if __name__ == "__main__":
    run()
