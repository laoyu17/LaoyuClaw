"""WebSearchTool: Tavily-backed web search for searchAgent.

The tool has no workspace side effects, so (unlike the file/shell tools in
``tools/registry.py``) it needs no :class:`RuntimeState` and is built with a
plain ``build_web_search_tool()``.

It returns ``{ok, query, answer, results:[{title,url,content,score}]}``. The API
key is read from ``$TAVILY_API_KEY``; without it the tool returns
``{ok: False, error: "missing TAVILY_API_KEY"}`` so the agent degrades
gracefully instead of raising.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

DEFAULT_MAX_RESULTS = 5


class WebSearchArgs(BaseModel):
    query: str = Field(description="The search query.")
    max_results: int = Field(
        DEFAULT_MAX_RESULTS, description="How many results to return (1-10)."
    )


def web_search(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> dict[str, Any]:
    """Search the web via Tavily and return a normalised result dict."""
    key = os.environ.get("TAVILY_API_KEY")
    if not key or not key.strip():
        return {"ok": False, "error": "missing TAVILY_API_KEY", "query": query}
    try:
        from tavily import TavilyClient
    except ImportError:
        return {"ok": False, "error": "tavily-python not installed", "query": query}

    try:
        client = TavilyClient(api_key=key.strip())
        resp = client.search(
            query=query,
            max_results=max(1, min(int(max_results), 10)),
            include_answer=True,
        )
    except Exception as exc:  # noqa: BLE001 - surface the failure to the agent
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "query": query}

    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
            "score": r.get("score"),
        }
        for r in (resp.get("results") or [])
    ]
    return {
        "ok": True,
        "query": query,
        "answer": resp.get("answer") or "",
        "results": results,
    }


def build_web_search_tool() -> StructuredTool:
    """StructuredTool searchAgent binds to run web research."""
    return StructuredTool.from_function(
        func=web_search,
        name="WebSearchTool",
        description="Search the web via Tavily; returns an answer and source results.",
        args_schema=WebSearchArgs,
    )
