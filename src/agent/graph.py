"""
Graph wiring for the Week 1 travel-booking agent.

    planner -> tool_executor -> verifier --(passed)--> responder -> END
                                     |
                                     +--(failed, retries left)--> increment_retry -> planner
                                     |
                                     +--(failed, no retries left)--> failed -> END
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.agent.nodes import (
    failed_node,
    increment_retry_node,
    planner_node,
    responder_node,
    route_after_verification,
    tool_executor_node,
    verifier_node,
)
from src.agent.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("responder", responder_node)
    graph.add_node("increment_retry", increment_retry_node)
    graph.add_node("failed", failed_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "tool_executor")
    graph.add_edge("tool_executor", "verifier")

    graph.add_conditional_edges(
        "verifier",
        route_after_verification,
        {"responder": "responder", "retry": "increment_retry", "failed": "failed"},
    )

    graph.add_edge("increment_retry", "planner")
    graph.add_edge("responder", END)
    graph.add_edge("failed", END)

    return graph.compile()
