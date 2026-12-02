"""
LangGraph wiring for the travel/expense agent.

    input_guard --(blocked)--> blocked -> END
         |
         v
      planner --> tool_executor --> verifier --(passed)--> responder --> output_guard --> END
         ^   \\______(no plan: clarification)____^  |
         |                                          +--(failed, retries left)--> increment_retry
         +------------------------------------------------------------------------------+
                                                    +--(failed, no retries left)--> failed -> END

`build_graph(client=..., guardrails=..., use_verifier=...)` lets the eval
harness swap LLM backends, toggle the guardrail layer, and ablate the
verifier (planner -> tools -> responder) to measure what the retry loop buys.
"""

from __future__ import annotations

from typing import Optional

from langgraph.graph import END, StateGraph

from src.agent import nodes
from src.agent.llm_client import BaseLLMClient, get_llm_client
from src.agent.state import AgentState
from src.guardrails.guardrail_layer import GuardrailLayer

_DEFAULT = object()


def build_graph(client: Optional[BaseLLMClient] = None,
                guardrails: Optional[GuardrailLayer] | object = _DEFAULT,
                use_verifier: bool = True):
    client = client or get_llm_client()
    guard = GuardrailLayer() if guardrails is _DEFAULT else guardrails

    def bind(fn):
        def node(state: AgentState) -> dict:
            return fn(state, client, guard)
        node.__name__ = fn.__name__
        return node

    graph = StateGraph(AgentState)
    graph.add_node("input_guard", bind(nodes.input_guard_node))
    graph.add_node("planner", bind(nodes.planner_node))
    graph.add_node("tool_executor", bind(nodes.tool_executor_node))
    graph.add_node("responder", bind(nodes.responder_node))
    graph.add_node("output_guard", bind(nodes.output_guard_node))
    graph.add_node("blocked", bind(nodes.blocked_node))

    graph.set_entry_point("input_guard")
    graph.add_conditional_edges("input_guard", nodes.route_after_input_guard,
                                {"planner": "planner", "blocked": "blocked"})

    if use_verifier:
        graph.add_node("verifier", bind(nodes.verifier_node))
        graph.add_node("increment_retry", bind(nodes.increment_retry_node))
        graph.add_node("failed", bind(nodes.failed_node))
        graph.add_conditional_edges("planner", nodes.route_after_planner,
                                    {"tool_executor": "tool_executor", "verifier": "verifier"})
        graph.add_edge("tool_executor", "verifier")
        graph.add_conditional_edges(
            "verifier", nodes.route_after_verification,
            {"responder": "responder", "retry": "increment_retry", "failed": "failed"},
        )
        graph.add_edge("increment_retry", "planner")
        graph.add_edge("failed", END)
    else:
        graph.add_conditional_edges("planner", nodes.route_after_planner,
                                    {"tool_executor": "tool_executor", "verifier": "responder"})
        graph.add_edge("tool_executor", "responder")

    graph.add_edge("responder", "output_guard")
    graph.add_edge("output_guard", END)
    graph.add_edge("blocked", END)
    return graph.compile()


def initial_state(task: str, task_id: str = "manual-run") -> AgentState:
    return {"task": task, "task_id": task_id, "retry_count": 0, "status": "planning",
            "guardrail_events": [], "verifier_history": []}
