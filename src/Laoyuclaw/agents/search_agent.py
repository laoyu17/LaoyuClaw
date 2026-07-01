"""searchAgent: a focused research specialist (WebSearchTool only).

``run_search_agent`` runs a small ReAct loop bound to WebSearchTool, collects the
queries / sources / answers it produced, and returns a concise research summary
plus the useful source URLs for the supervisor and codeAgent to reuse. It never
writes files or application code.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

from ..core.agent import react_steps
from ..prompts.stage3 import SEARCH_AGENT_PROMPT, SEARCH_AGENT_TEMPLATE
from ..providers.deepseek_provider import DEFAULT_MODEL, create_model
from ..tools.web_search_tool import build_web_search_tool


def _noop_writer(*_a: Any, **_k: Any) -> None:
    return None


def _model(state: dict):
    return create_model(
        model=state.get("model", DEFAULT_MODEL),
        reasoning_effort=state.get("reasoning_effort", "high"),
    )


def run_search_agent(
    state: dict,
    instruction: str,
    *,
    writer: Callable[[dict], Any] | None = None,
    max_loops: int = 4,
) -> dict:
    """Run the research sub-agent for one supervisor instruction.

    Returns ``{ok, summary, queries, sources, messages, tool_events}``. ``sources``
    is a list of ``{title, url, score}`` dicts extracted from successful searches.
    """
    writer = writer or _noop_writer
    tools = [build_web_search_tool()]
    tool_map = {t.name: t for t in tools}
    agent = _model(state).bind_tools(tools)

    human = SEARCH_AGENT_TEMPLATE.format(
        task=state.get("task", ""),
        instruction=instruction,
        research_notes=(state.get("research_notes") or "(none yet)"),
    )
    messages = [SystemMessage(content=SEARCH_AGENT_PROMPT), HumanMessage(content=human)]

    queries: list[str] = []
    sources: list[dict] = []
    answers: list[str] = []
    tool_events: list[dict] = []
    last_ai = ""

    for event in react_steps(agent, tool_map, messages, max_loops=max_loops):
        if event["type"] == "ai_message":
            last_ai = event["content"] or last_ai
        elif event["type"] == "tool_call" and event["name"] == "WebSearchTool":
            q = (event.get("args") or {}).get("query")
            if q:
                queries.append(q)
        elif event["type"] == "tool_result" and event["name"] == "WebSearchTool":
            out = (event.get("result") or {}).get("output") or {}
            if isinstance(out, dict) and out.get("ok"):
                if out.get("answer"):
                    answers.append(out["answer"])
                for r in out.get("results", []):
                    src = {
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "score": r.get("score"),
                    }
                    if src["url"] and src not in sources:
                        sources.append(src)
            tool_events.append(out if isinstance(out, dict) else {"raw": out})
        writer({**event, "node": "searchAgent"})

    summary = last_ai or "\n".join(answers)
    writer(
        {
            "type": "search_results",
            "node": "searchAgent",
            "queries": queries,
            "sources": sources,
        }
    )
    return {
        "ok": True,
        "summary": summary,
        "queries": queries,
        "sources": sources,
        "messages": messages,
        "tool_events": tool_events,
    }
