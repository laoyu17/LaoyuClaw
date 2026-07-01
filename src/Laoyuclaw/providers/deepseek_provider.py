"""DeepSeek model factory (OpenAI-compatible endpoint).

The API key is taken from ``$DEEPSEEK_API_KEY`` first, otherwise parsed from the
nearest ``deepseekAPI.md`` walking up from the cwd / this file. The key itself is
never hard-coded here.

Thinking mode is ON by default (``reasoning_effort="high"``) — see
``DeepSeekAPI使用.md``. Note the API rule: once a round contains tool calls, every
later round must echo back ``reasoning_content`` or the API returns 400; the agent
loop is responsible for preserving it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_openai import ChatOpenAI

BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
API_KEY_FILE = "deepseekAPI.md"
_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]+")


def _search_key_file() -> str | None:
    seen: set[Path] = set()
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if directory in seen:
                continue
            seen.add(directory)
            candidate = directory / API_KEY_FILE
            if candidate.is_file():
                match = _KEY_RE.search(candidate.read_text(encoding="utf-8", errors="ignore"))
                if match:
                    return match.group(0)
    return None


def load_api_key() -> str:
    """Return the DeepSeek API key from env or a nearby ``deepseekAPI.md``."""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key and key.strip():
        return key.strip()
    found = _search_key_file()
    if found:
        return found
    raise RuntimeError(
        "No DeepSeek API key found. Set $DEEPSEEK_API_KEY or place "
        f"{API_KEY_FILE} (containing an sk-... key) in a parent directory."
    )


def create_model(
    model: str = DEFAULT_MODEL,
    reasoning_effort: str = "high",
    thinking: bool = True,
    **kwargs,
) -> ChatOpenAI:
    """Build a ChatOpenAI client pointed at DeepSeek.

    Args:
        model: DeepSeek model id (default ``deepseek-v4-flash``).
        reasoning_effort: ``high`` or ``max`` (only meaningful when thinking on).
        thinking: Enable DeepSeek thinking mode (chain-of-thought) when true.
    """
    extra_body = {"thinking": {"type": "enabled" if thinking else "disabled"}}
    if thinking:
        kwargs.setdefault("reasoning_effort", reasoning_effort)

    return ChatOpenAI(
        model=model,
        api_key=load_api_key(),
        base_url=BASE_URL,
        extra_body=extra_body,
        **kwargs,
    )
