"""Rich-rendered LaoyuClaw ASCII logo for the Textual TUI."""

from __future__ import annotations

from rich.text import Text

LOGO = r"""
        ╭─────────────────────╮
        │  >·)   LaoyuClaw    │
        │  /╯                │
        ╰─────────────────────╯
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Stage 6 · MultiAgent + Context/Harness
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""".strip("\n")

_FRAME_STYLES = ("bold cyan", "bold bright_cyan", "bold green", "bold yellow")


def render_logo(frame: int = 0) -> Text:
    """Return the logo as a Rich Text renderable with a small color animation."""
    style = _FRAME_STYLES[frame % len(_FRAME_STYLES)]
    text = Text()
    for line in LOGO.splitlines():
        if "LaoyuClaw" in line:
            text.append(line + "\n", style=style)
        elif "Stage 6" in line:
            text.append(line + "\n", style="bold white")
        else:
            text.append(line + "\n", style="bright_black")
    return text
