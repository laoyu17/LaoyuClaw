"""Compatibility tests for refactored module boundaries."""

from __future__ import annotations


def test_core_agent_facade_exports_public_entrypoints():
    from Laoyuclaw.core import stream_workflow_events as package_workflow
    from Laoyuclaw.core.agent import (
        ACTOR_PROMPT,
        execute_tool,
        react_steps,
        stream_agent_events,
        stream_session_events,
        stream_workflow_events,
    )
    from Laoyuclaw.core.react import react_steps as split_react_steps
    from Laoyuclaw.core.workflow_runner import stream_workflow_events as split_workflow

    assert ACTOR_PROMPT.startswith("You are the actor node")
    assert react_steps is split_react_steps
    assert stream_workflow_events is split_workflow
    assert package_workflow is split_workflow
    assert callable(execute_tool)
    assert callable(stream_agent_events)
    assert callable(stream_session_events)


def test_graph_nodes_facade_exports_workflow_nodes():
    from Laoyuclaw.graph import nodes
    from Laoyuclaw.graph.context import context_monitor_node
    from Laoyuclaw.graph.intent import intent_router_node
    from Laoyuclaw.graph.supervisor import planner_node

    assert nodes.planner_node is planner_node
    assert nodes.context_monitor_node is context_monitor_node
    assert nodes.intent_router_node is intent_router_node
    assert callable(nodes.verifier_node)
    assert callable(nodes.final_node)
