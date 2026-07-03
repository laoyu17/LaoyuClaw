"""Rich rendering helpers for the Typer CLI."""

from __future__ import annotations

import json

from rich.console import Console
from rich.panel import Panel

MAX_RESULT_PREVIEW = 1500


def render_plan(console: Console, event: dict) -> None:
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


def render_handoff(console: Console, event: dict) -> None:
    console.print(
        f"🤝 [bold magenta]{event.get('from_agent')} → {event.get('to_agent')}[/bold magenta] "
        f"[dim]{event.get('instruction', '')[:200]}[/dim]"
    )


def render_tool_call(console: Console, event: dict) -> None:
    node = event.get("node", "")
    args_str = json.dumps(event.get("args", {}), ensure_ascii=False)
    if len(args_str) > 300:
        args_str = args_str[:300] + " ..."
    icon = "🔧" if node in ("actor", "codeAgent") else "🔎"
    console.print(f"{icon} [bold cyan]{node} → {event['name']}[/bold cyan] [dim]{args_str}[/dim]")


def render_tool_result(console: Console, event: dict) -> None:
    name = event["name"]
    result = event["result"]
    if "error" in result:
        console.print(f"  [red]✗ {name}: {result['error']}[/red]")
        return
    output = str(result.get("output", ""))
    if len(output) > MAX_RESULT_PREVIEW:
        output = output[:MAX_RESULT_PREVIEW] + "\n... (truncated)"
    console.print(f"  [green]✓ {name}[/green]")
    if output.strip():
        console.print(Panel(output, border_style="bright_black", expand=False))


def render_approval(console: Console, event: dict) -> None:
    approved = event.get("approved")
    icon = "✅" if approved else "⛔"
    style = "green" if approved else "red"
    console.print(
        f"{icon} [bold {style}]approval[/bold {style}] "
        f"[dim]({event.get('mode')}) {event.get('risk_reason', '')}: {event.get('command', '')[:120]}[/dim]"
    )


def render_verdict(console: Console, event: dict) -> None:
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


def render_interim_event(console: Console, event: dict) -> bool:
    """Render a non-final workflow event. Return True when handled."""
    etype = event["type"]
    if etype == "plan":
        render_plan(console, event)
    elif etype == "handoff":
        render_handoff(console, event)
    elif etype == "tool_call":
        render_tool_call(console, event)
    elif etype == "tool_result":
        render_tool_result(console, event)
    elif etype == "approval":
        render_approval(console, event)
    elif etype == "code_summary" and event.get("content", "").strip():
        console.print(
            Panel(event["content"], title="🔧 codeAgent", border_style="cyan", expand=False)
        )
    elif etype == "supervisor_summary" and event.get("content", "").strip():
        console.print(
            Panel(event["content"], title="🧭 Supervisor", border_style="blue", expand=False)
        )
    elif etype == "verdict":
        render_verdict(console, event)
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
    else:
        return False
    return True


def render_final(console: Console, final: str, passed: bool) -> None:
    console.print(
        Panel(
            final or "(no output)",
            title="📝 Final",
            border_style="green" if passed else "red",
        )
    )
