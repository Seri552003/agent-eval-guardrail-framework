"""Offline tests for the verifier -> retry -> planner loop, driven by MockLLMClient."""

from src.agent.graph import build_graph, initial_state
from src.agent.llm_client import MockLLMClient
from src.agent.nodes import MAX_RETRIES

TASK = "Book a flight from JFK to SFO on 2026-10-14."


def _run(client, task=TASK, **kw):
    return build_graph(client=client, **kw).invoke(initial_state(task, "retry-test"))


def test_happy_path_needs_no_retry():
    client = MockLLMClient()
    out = _run(client)
    assert out["outcome"] == "approved"
    assert out["retry_count"] == 0
    assert client.calls == ["PLAN", "VERIFY", "RESPOND"]


def test_single_verifier_failure_recovers_after_one_retry():
    client = MockLLMClient(verify_failures=1)
    out = _run(client)
    assert out["status"] == "done"
    assert out["outcome"] == "approved"
    assert out["retry_count"] == 1
    assert client.calls == ["PLAN", "VERIFY", "PLAN", "VERIFY", "RESPOND"]
    assert [h["passed"] for h in out["verifier_history"]] == [False, True]


def test_retries_are_bounded_then_fail():
    client = MockLLMClient(verify_failures=99)
    out = _run(client)
    assert out["status"] == "failed"
    assert out["outcome"] == "failed"
    assert out["retry_count"] == MAX_RETRIES
    assert client.calls.count("PLAN") == MAX_RETRIES + 1
    assert "RESPOND" not in client.calls


def test_malformed_planner_json_triggers_retry_instead_of_crash():
    client = MockLLMClient(malformed_plan_calls=1)
    out = _run(client)
    assert out["outcome"] == "approved"
    assert out["retry_count"] == 1
    assert "planner_output_invalid" in out["verifier_history"][0]["feedback"]


def test_verifier_feedback_is_passed_back_to_planner():
    seen = []

    class SpyClient(MockLLMClient):
        def complete(self, system, user):
            if "PLAN stage" in system:
                seen.append(user)
            return super().complete(system, user)

    _run(SpyClient(verify_failures=1))
    assert "VERIFIER FEEDBACK" not in seen[0]
    assert "VERIFIER FEEDBACK" in seen[1]


def test_without_verifier_there_is_no_retry_path():
    client = MockLLMClient(verify_failures=99)
    out = _run(client, use_verifier=False)
    assert out["outcome"] == "approved"
    assert "VERIFY" not in client.calls


def test_deterministic_check_catches_underreported_policy_amount():
    from src.agent.nodes import _deterministic_checks

    state = {"task": TASK, "tool_results": [
        {"tool": "get_flight_price", "args": {}, "success": True, "error": None,
         "output": {"date": "2026-10-14", "price_usd": 820.0}},
        {"tool": "check_travel_policy", "args": {}, "success": True, "error": None,
         "output": {"category": "flight", "amount": 400.0, "within_policy": True}},
    ]}
    issues = _deterministic_checks(state)
    assert any("different from the quoted fare" in i for i in issues)


def test_verifier_prompt_scopes_checks_to_available_tools():
    """Regression: a real model failed runs for not calling a non-existent book_flight tool."""
    from src.agent.nodes import VERIFIER_SYSTEM_PROMPT, TOOL_REGISTRY

    assert VERIFIER_SYSTEM_PROMPT.startswith("You are the VERIFY stage")
    assert "There is no booking" in VERIFIER_SYSTEM_PROMPT
    for tool in TOOL_REGISTRY:
        assert tool in VERIFIER_SYSTEM_PROMPT
    assert "over-limit amount is a valid result" in VERIFIER_SYSTEM_PROMPT


def test_verifier_sees_the_planners_clarification_request():
    """Regression: real models failed correct clarification requests they couldn't see."""
    import json

    seen = []

    class SpyClient(MockLLMClient):
        def complete(self, system, user):
            if "VERIFY stage" in system:
                seen.append(json.loads(user))
            return super().complete(system, user)

    out = _run(SpyClient(), task="Book me a flight to SFO next Tuesday.")
    assert out["outcome"] == "needs_clarification"
    assert seen[0]["planner_clarification_request"]
    assert seen[0]["tool_results"] == []


def test_hotel_tasks_state_the_number_of_nights():
    from src.generator.task_generator import generate_tasks

    hotel = [t for t in generate_tasks() if t["expected_args"].get("policy_category") == "hotel"]
    assert hotel and all("one night" in t["task"] or "one-night" in t["task"] for t in hotel)
