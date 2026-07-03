"""Build and compile the stage-4 supervisor + context-management graph.

    START -> planner -> context_monitor --(ok)------------> verifier
                            |   ^                               |
              (over limit)  v   |                               |
                    context_compressor                          |
                            |                                    |
                            +----> verifier / planner / final <--+  (via monitor)

The stage-3 supervisor→verifier→final loop is unchanged in spirit; stage-4 just
routes every planner/verifier hop through ``context_monitor`` first. The monitor
estimates the live token footprint (messages + assembled layered memory) and
diverts to ``context_compressor`` when it crosses ``context_token_limit`` before
continuing to whatever node ``context_next_node`` names (set by planner=verifier,
by verifier=planner on failure / final when attempts are exhausted or passed).

``context_monitor_route`` / ``context_compressor_route`` therefore *preserve* the
stage-3 ``max_attempts`` cap: the cap is encoded upstream in ``context_next_node``
rather than re-checked in the router.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    chat_responder_node,
    context_compressor_node,
    context_compressor_route,
    context_monitor_node,
    context_monitor_route,
    final_node,
    intent_route_fn,
    intent_router_node,
    planner_node,
    verifier_node,
)
from .state import LaoyuGraphState


def build_entry_workflow():
    """Intent-router entry graph: classify the latest input as chat or workflow."""
    graph = StateGraph(LaoyuGraphState)
    graph.add_node("intent_router", intent_router_node)
    graph.add_node("chat_responder", chat_responder_node)

    graph.add_edge(START, "intent_router")
    graph.add_conditional_edges(
        "intent_router",
        intent_route_fn,
        {
            "chat_responder": "chat_responder",
            "planner": END,
        },
    )
    graph.add_edge("chat_responder", END)
    return graph.compile()


def build_workflow():
    """Compile the planner → context_monitor → (compressor) → verifier → final graph."""
    graph = StateGraph(LaoyuGraphState)
    graph.add_node("planner", planner_node)
    graph.add_node("context_monitor", context_monitor_node)
    graph.add_node("context_compressor", context_compressor_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("final", final_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "context_monitor")
    graph.add_conditional_edges(
        "context_monitor",
        context_monitor_route,
        {
            "context_compressor": "context_compressor",
            "verifier": "verifier",
            "planner": "planner",
            "final": "final",
        },
    )
    graph.add_conditional_edges(
        "context_compressor",
        context_compressor_route,
        {
            "verifier": "verifier",
            "planner": "planner",
            "final": "final",
        },
    )
    graph.add_edge("verifier", "context_monitor")
    graph.add_edge("final", END)
    return graph.compile()
