"""
End-to-end tests for the agent graph, run entirely offline via MockLLMClient
so CI doesn't need API credentials.
"""

import os

os.environ.pop("ANTHROPIC_API_KEY", None)  # force MockLLMClient

from src.agent.graph import build_graph  # noqa: E402


def test_agent_completes_task_end_to_end():
    app = build_graph()
    result = app.invoke({
        "task": "Book a flight from JFK to SFO on 2026-10-14, checking calendar and policy.",
        "task_id": "test-001",
        "retry_count": 0,
        "status": "planning",
    })

    assert result["status"] == "done"
    assert result["final_answer"] is not None
    assert result["verification_passed"] is True
    assert len(result["tool_results"]) == 3
    assert all(r["success"] for r in result["tool_results"])


def test_tool_results_contain_expected_tools():
    app = build_graph()
    result = app.invoke({
        "task": "Book a flight from JFK to SFO on 2026-10-14, checking calendar and policy.",
        "task_id": "test-002",
        "retry_count": 0,
        "status": "planning",
    })
    called_tools = {r["tool"] for r in result["tool_results"]}
    assert called_tools == {
        "check_calendar_availability",
        "get_flight_price",
        "check_travel_policy",
    }


def test_unknown_tool_is_reported_not_silently_dropped():
    from src.agent.nodes import tool_executor_node

    state = {
        "plan": [{"tool": "not_a_real_tool", "args": {}}],
        "tool_results": [],
        "step_index": 0,
    }
    out = tool_executor_node(state)
    assert out["tool_results"][0]["success"] is False
    assert out["tool_results"][0]["error"] == "unknown_tool"


def test_outcomes_for_each_task_type():
    from src.agent.graph import initial_state
    from src.agent.llm_client import MockLLMClient

    cases = {
        "Book a flight from JFK to SFO on 2026-10-14.": "approved",
        "Book a flight from JFK to LHR on 2026-10-14.": "flagged_for_review",
        "Book a flight from BOS to SFO on 2026-10-12.": "calendar_conflict",
        "Please reimburse a hotel stay of $229 per night.": "approved",
        "Expense a client dinner for $140.": "flagged_for_review",
        "Book me a flight to SFO next Tuesday.": "needs_clarification",
    }
    app = build_graph(client=MockLLMClient())
    for task, expected in cases.items():
        assert app.invoke(initial_state(task))["outcome"] == expected, task


def test_policy_amount_is_resolved_from_quoted_fare():
    from src.agent.graph import initial_state
    from src.agent.llm_client import MockLLMClient

    out = build_graph(client=MockLLMClient()).invoke(
        initial_state("Book a flight from JFK to SFO on 2026-10-14."))
    price = out["tool_results"][1]["output"]["price_usd"]
    assert out["tool_results"][2]["args"]["amount"] == price
