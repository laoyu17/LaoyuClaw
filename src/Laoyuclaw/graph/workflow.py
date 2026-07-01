"""Build and compile the stage-2 workflow graph.

    START -> planner -> actor -> verifier --(passed | attempts exhausted)--> final -> END
                          ^                          |
                          +------- (failed) ---------+

The verifier loops back to the planner on failure so the plan can be revised
using ``last_error``; ``verifier_route`` enforces the ``max_attempts`` cap.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    actor_node,
    final_node,
    planner_node,
    verifier_node,
    verifier_route,
)
from .state import LaoyuGraphState


def build_workflow():
    """Compile the planner→actor→verifier→final graph."""
    graph = StateGraph(LaoyuGraphState)
    graph.add_node("planner", planner_node)
    graph.add_node("actor", actor_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("final", final_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "actor")
    graph.add_edge("actor", "verifier")
    graph.add_conditional_edges(
        "verifier",
        verifier_route,
        {"final": "final", "planner": "planner"},
    )
    graph.add_edge("final", END)
    return graph.compile()
