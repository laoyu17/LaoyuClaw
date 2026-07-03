"""Regression tests for TUI rendering of user/tool text that looks like markup."""

from __future__ import annotations

import asyncio

import pytest

from Laoyuclaw.cli.tui import LaoyuClawTuiApp
from Laoyuclaw.cli.tui.event_renderer import render_tui_event

MARKUP_LIKE_TEXT = '{"ok": true, "pronunciation": "[/vɔɪt/ *VOYT*]"}'


def test_tui_event_renderer_escapes_markup_like_tool_output(tmp_path):
    async def main():
        app = LaoyuClawTuiApp(workspace=tmp_path)
        async with app.run_test() as pilot:
            render_tui_event(
                pilot.app,
                {
                    "type": "tool_result",
                    "name": "WebSearchTool",
                    "result": {"output": MARKUP_LIKE_TEXT},
                },
            )
            render_tui_event(
                pilot.app,
                {"type": "final_answer", "content": MARKUP_LIKE_TEXT},
            )

    asyncio.run(main())


def test_tui_user_input_escapes_markup_like_text(tmp_path, monkeypatch):
    async def main():
        app = LaoyuClawTuiApp(workspace=tmp_path)
        async with app.run_test() as pilot:
            monkeypatch.setattr(pilot.app, "_run_task_thread", lambda _content: None)
            pilot.app._submit_task(MARKUP_LIKE_TEXT)

    asyncio.run(main())
