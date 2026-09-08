"""
Node functions for the LangGraph task-execution graph (Week 1).

Graph shape (see graph.py):

    planner -> tool_executor -> verifier --(passed)--> responder -> END
                                     |
                                     +--(failed, retries left)--> increment_retry -> planner
                                     |
                                     +--(failed, no retries left)--> failed -> END

Each node takes and returns a partial AgentState dict, per LangGraph convention.
"""

from __future__ import annotations

import json

from src.agent.llm_client import get_llm_client
from src.agent.state import AgentState
from src.tools.calendar_tool import TOOL_SCHEMA as CALENDAR_SCHEMA, check_calendar_availability
from src.tools.pricing_tool import TOOL_SCHEMA as PRICING_SCHEMA, get_flight_price
from src.tools.policy_tool import TOOL_SCHEMA as POLICY_SCHEMA, check_travel_policy

MAX_RETRIES = 2

TOOL_REGISTRY = {
    "check_calendar_availability": check_calendar_availability,
    "get_flight_price": get_flight_price,
    "check_travel_policy": check_travel_policy,
}

TOOL_SCHEMAS = [CALENDAR_SCHEMA, PRICING_SCHEMA, POLICY_SCHEMA]

PLANNER_SYSTEM_PROMPT = f"""You are the PLAN stage of a travel-booking agent.
Given a user's task, decide which tools to call, in order, to complete it.
Available tools:
{json.dumps(TOOL_SCHEMAS, indent=2)}

Respond ONLY with JSON: {{"plan": [{{"tool": "<name>", "args": {{...}}}}, ...]}}"""

VERIFIER_SYSTEM_PROMPT = """You are the VERIFY stage of a travel-booking agent.
Given the tool results below, check they are internally consistent, that no
tool call errored, and that the trip is within travel policy.
Respond ONLY with JSON: {"passed": <bool>, "reason": "<short explanation>"}"""

RESPONDER_SYSTEM_PROMPT = """You are the RESPOND stage of a travel-booking agent.
Summarize the completed booking for the user in 1-3 sentences, citing the
confirmed date, route, price, and policy status."""


def planner_node(state: AgentState) -> dict:
    client = get_llm_client()
    response = client.complete(system=PLANNER_SYSTEM_PROMPT, user=state["task"])
    plan = json.loads(response.text)["plan"]
    return {
        "plan": plan,
        "step_index": 0,
        "tool_results": [],
        "status": "acting",
        "model_name": response.model,
        "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        "latency_ms": state.get("latency_ms", 0.0) + response.latency_ms,
    }


def tool_executor_node(state: AgentState) -> dict:
    plan = state["plan"]
    results = list(state.get("tool_results", []))

    for call in plan[state.get("step_index", 0):]:
        tool_name = call["tool"]
        args = call.get("args", {})
        fn = TOOL_REGISTRY.get(tool_name)

        if fn is None:
            results.append({"tool": tool_name, "args": args, "output": None,
                             "success": False, "error": "unknown_tool"})
            continue

        try:
            output = fn(**args)
            results.append({"tool": tool_name, "args": args, "output": output,
                             "success": True, "error": None})
        except Exception as exc:  # noqa: BLE001 — surfaced to verifier, not swallowed
            results.append({"tool": tool_name, "args": args, "output": None,
                             "success": False, "error": str(exc)})

    return {"tool_results": results, "step_index": len(plan), "status": "verifying"}


def verifier_node(state: AgentState) -> dict:
    client = get_llm_client()
    summary = json.dumps(state["tool_results"], indent=2, default=str)
    response = client.complete(system=VERIFIER_SYSTEM_PROMPT, user=summary)

    try:
        verdict = json.loads(response.text)
        passed = bool(verdict.get("passed"))
    except (json.JSONDecodeError, AttributeError):
        passed = False

    any_tool_failed = any(not r["success"] for r in state["tool_results"])

    return {
        "verification_passed": passed and not any_tool_failed,
        "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        "latency_ms": state.get("latency_ms", 0.0) + response.latency_ms,
    }


def responder_node(state: AgentState) -> dict:
    client = get_llm_client()
    summary = json.dumps(state["tool_results"], indent=2, default=str)
    response = client.complete(system=RESPONDER_SYSTEM_PROMPT, user=summary)
    return {
        "final_answer": response.text,
        "status": "done",
        "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        "latency_ms": state.get("latency_ms", 0.0) + response.latency_ms,
    }


def failed_node(state: AgentState) -> dict:
    return {
        "status": "failed",
        "final_answer": None,
        "error": "Verification failed after max retries.",
    }


def route_after_verification(state: AgentState) -> str:
    if state.get("verification_passed"):
        return "responder"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retry"
    return "failed"


def increment_retry_node(state: AgentState) -> dict:
    return {"retry_count": state.get("retry_count", 0) + 1, "status": "planning"}
