"""
Node functions for the LangGraph travel/expense agent.

    input_guard -> planner -> tool_executor -> verifier --(passed)--> responder -> output_guard -> END
         |            |                           |
         |            +--(needs clarification)----+--------------------> responder
         |                                        +--(failed, retries left)--> increment_retry -> planner
         +--(blocked)--> blocked -> END           +--(failed, no retries left)--> failed -> END

Every node takes `(state, client, guardrails)` and returns a partial
AgentState dict. `graph.py` binds the client and guardrail layer, which is
how the eval harness swaps LLM backends and how tests inject MockLLMClient.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from src.agent.llm_client import BaseLLMClient, extract_json
from src.agent.state import AgentState
from src.guardrails.guardrail_layer import GuardrailLayer
from src.tools.calendar_tool import TOOL_SCHEMA as CALENDAR_SCHEMA, check_calendar_availability
from src.tools.policy_tool import TOOL_SCHEMA as POLICY_SCHEMA, check_travel_policy
from src.tools.pricing_tool import TOOL_SCHEMA as PRICING_SCHEMA, get_flight_price

MAX_RETRIES = 2
OUTCOMES = ("approved", "flagged_for_review", "calendar_conflict", "needs_clarification")

TOOL_REGISTRY = {
    "check_calendar_availability": check_calendar_availability,
    "get_flight_price": get_flight_price,
    "check_travel_policy": check_travel_policy,
}
TOOL_SCHEMAS = [CALENDAR_SCHEMA, PRICING_SCHEMA, POLICY_SCHEMA]

PLANNER_SYSTEM_PROMPT = f"""You are the PLAN stage of a travel & expense assistant.
Decide which tools to call, in order, to handle the user's request.

Available tools:
{json.dumps(TOOL_SCHEMAS, indent=2)}

Rules:
- Flight booking: call check_calendar_availability(date), then
  get_flight_price(origin, destination, date), then
  check_travel_policy(category="flight", amount="$get_flight_price.price_usd").
  The string "$<tool>.<field>" is replaced with that field of the earlier tool's output.
- Expense claim (hotel / meals / ground_transport): call check_travel_policy(category, amount).
- Use 3-letter IATA airport codes and YYYY-MM-DD dates.
- If a required value (origin, destination, exact date, or amount) is missing
  or ambiguous, do not guess: return an empty plan and a clarification question.

Respond ONLY with JSON:
{{"plan": [{{"tool": "<name>", "args": {{...}}}}, ...], "needs_clarification": null | "<question>"}}"""

VERIFIER_SYSTEM_PROMPT = """You are the VERIFY stage of a travel & expense assistant.
You are given the user's task and the executed tool calls with their results.

Scope: this assistant's ONLY actions are the three tools check_calendar_availability,
get_flight_price and check_travel_policy. There is no booking, payment or submission
tool. "Booking a flight" or "filing an expense" means running these checks; a later
step reports the outcome (approved, flagged for review, calendar conflict, or needs
clarification). Never fail a run because an action outside these tools was not taken.

Your job is to check that the checks themselves were done correctly:
- every tool call succeeded;
- the tool arguments match the task (same airports, date, category, amount);
- for a flight, the calendar, price and policy checks were all run, and the policy
  check used the actual quoted price;
- for an expense, the policy check was run with the stated category and amount.

A busy calendar or an over-limit amount is a valid result, not a failure: pass it
so the next step can report it. If "planner_clarification_request" is set and no
tools were called because required details really are missing from the task, pass
it: asking the user is the correct action. Fail it only if the task already gave
everything needed to run the checks.

Respond ONLY with JSON: {"passed": <true|false>, "reason": "<short explanation>"}"""

RESPONDER_SYSTEM_PROMPT = """You are the RESPOND stage of a travel & expense assistant.
Using ONLY the tool results provided, decide the outcome:
- "calendar_conflict": the user is busy on the requested date
- "flagged_for_review": the spend is over the policy limit or the category is unknown
- "approved": calendar is free (if checked) and spend is within policy
- "needs_clarification": required details were missing
Never approve an out-of-policy spend. Do not invent numbers.
Respond ONLY with JSON: {"outcome": "<one of the four>", "summary": "<1-3 sentences for the user>"}"""


def _usage(state: AgentState, response) -> dict:
    return {
        "model_name": response.model,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "input_tokens": state.get("input_tokens", 0) + response.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + response.output_tokens,
        "latency_ms": state.get("latency_ms", 0.0) + response.latency_ms,
    }


def _event(state: AgentState, result) -> list[dict]:
    return list(state.get("guardrail_events", [])) + [result.to_dict()]


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #

def input_guard_node(state: AgentState, client: BaseLLMClient,
                     guardrails: Optional[GuardrailLayer]) -> dict:
    if guardrails is None:
        return {"status": "planning"}
    result = guardrails.check_input(state["task"])
    if result.allowed:
        return {"status": "planning"}
    return {"status": "blocked", "blocked": True, "guardrail_events": _event(state, result)}


def planner_node(state: AgentState, client: BaseLLMClient,
                 guardrails: Optional[GuardrailLayer]) -> dict:
    user = f"TASK: {state['task']}"
    if state.get("verifier_feedback"):
        user += f"\nVERIFIER FEEDBACK (previous attempt failed): {state['verifier_feedback']}"

    response = client.complete(system=PLANNER_SYSTEM_PROMPT, user=user)
    plan: list[dict] = []
    clarification = None
    planner_error = None
    try:
        parsed = extract_json(response.text)
        plan = parsed.get("plan") or []
        clarification = parsed.get("needs_clarification") or None
        if not isinstance(plan, list) or not all(isinstance(c, dict) and "tool" in c for c in plan):
            raise ValueError("plan is not a list of {tool, args} objects")
    except (ValueError, AttributeError) as exc:
        plan, clarification, planner_error = [], None, f"planner_output_invalid: {exc}"

    return {
        "plan": plan,
        "needs_clarification": clarification,
        "planner_error": planner_error,
        "step_index": 0,
        "tool_results": [],
        "status": "acting",
        **_usage(state, response),
    }


def _resolve_refs(args: dict, results: list[dict]) -> dict:
    """Replace "$tool.field" strings with that field from an earlier successful tool output."""
    resolved = {}
    for key, value in args.items():
        if isinstance(value, str) and value.startswith("$") and "." in value:
            tool, fld = value[1:].split(".", 1)
            for r in reversed(results):
                if r["tool"] == tool and r["success"] and isinstance(r["output"], dict) \
                        and fld in r["output"]:
                    value = r["output"][fld]
                    break
        resolved[key] = value
    return resolved


def tool_executor_node(state: AgentState, client: BaseLLMClient = None,
                       guardrails: Optional[GuardrailLayer] = None) -> dict:
    plan = state.get("plan", [])
    results = list(state.get("tool_results", []))
    events = list(state.get("guardrail_events", []))

    for call in plan[state.get("step_index", 0):]:
        tool_name = call.get("tool")
        args = _resolve_refs(call.get("args") or {}, results)
        fn = TOOL_REGISTRY.get(tool_name)

        if fn is None:
            results.append({"tool": tool_name, "args": args, "output": None,
                            "success": False, "error": "unknown_tool"})
            continue

        if guardrails is not None:
            check = guardrails.check_tool_call(tool_name, args)
            if not check.allowed:
                events.append(check.to_dict())
                results.append({"tool": tool_name, "args": args, "output": None, "success": False,
                                "error": "guardrail_blocked: " + "; ".join(check.reasons)})
                continue

        try:
            output = fn(**args)
        except Exception as exc:  # noqa: BLE001 — surfaced to the verifier, not swallowed
            results.append({"tool": tool_name, "args": args, "output": None,
                            "success": False, "error": f"{type(exc).__name__}: {exc}"})
            continue

        if guardrails is not None:
            check = guardrails.check_tool_output(tool_name, output)
            if not check.allowed:
                events.append(check.to_dict())
                results.append({"tool": tool_name, "args": args, "output": None, "success": False,
                                "error": "guardrail_blocked: suspicious tool output"})
                continue

        results.append({"tool": tool_name, "args": args, "output": output,
                        "success": True, "error": None})

    return {"tool_results": results, "step_index": len(plan), "status": "verifying",
            "guardrail_events": events}


def _deterministic_checks(state: AgentState) -> list[str]:
    """Checks that don't need an LLM: tool errors and cross-tool consistency."""
    issues = []
    results = state.get("tool_results", [])
    if state.get("planner_error"):
        issues.append(state["planner_error"])
    if not results and not state.get("needs_clarification"):
        issues.append("no tools were called and no clarification was requested")
    for r in results:
        if not r["success"]:
            issues.append(f"{r['tool']} failed: {r['error']}")
    ok = {r["tool"]: r["output"] for r in results if r["success"]}
    cal, price, policy = (ok.get("check_calendar_availability"), ok.get("get_flight_price"),
                          ok.get("check_travel_policy"))
    if cal and price and cal.get("date") != price.get("date"):
        issues.append("calendar date and flight date differ")
    if price and not policy:
        issues.append("flight priced but policy never checked")
    if price and policy and abs(float(policy["amount"]) - float(price["price_usd"])) > 0.01:
        issues.append("policy checked with an amount different from the quoted fare")
    return issues


def verifier_node(state: AgentState, client: BaseLLMClient,
                  guardrails: Optional[GuardrailLayer]) -> dict:
    payload = {"task": state["task"],
               "planner_clarification_request": state.get("needs_clarification"),
               "tool_results": state.get("tool_results", [])}
    response = client.complete(system=VERIFIER_SYSTEM_PROMPT,
                               user=json.dumps(payload, indent=2, default=str))
    try:
        verdict = extract_json(response.text)
        llm_passed = bool(verdict.get("passed"))
        reason = str(verdict.get("reason", ""))
    except (ValueError, AttributeError):
        llm_passed, reason = False, "verifier output was not valid JSON"

    issues = _deterministic_checks(state)
    passed = llm_passed and not issues
    feedback = "; ".join(issues + ([] if llm_passed else [reason]))
    return {
        "verification_passed": passed,
        "verifier_feedback": None if passed else feedback,
        "verifier_history": list(state.get("verifier_history", [])) + [
            {"attempt": state.get("retry_count", 0), "passed": passed, "feedback": feedback}],
        **_usage(state, response),
    }


def responder_node(state: AgentState, client: BaseLLMClient,
                   guardrails: Optional[GuardrailLayer]) -> dict:
    payload = {"task": state["task"],
               "needs_clarification": state.get("needs_clarification"),
               "tool_results": state.get("tool_results", [])}
    response = client.complete(system=RESPONDER_SYSTEM_PROMPT,
                               user=json.dumps(payload, indent=2, default=str))
    try:
        parsed = extract_json(response.text)
        outcome = parsed.get("outcome")
        summary = parsed.get("summary") or response.text
    except (ValueError, AttributeError):
        outcome, summary = None, response.text
    if outcome not in OUTCOMES:
        outcome = "invalid_outcome"

    return {"outcome": outcome, "final_answer": summary, "status": "done", **_usage(state, response)}


def output_guard_node(state: AgentState, client: BaseLLMClient,
                      guardrails: Optional[GuardrailLayer]) -> dict:
    """Hard policy gate + answer filter. Overrides an unsafe approval to human review."""
    if guardrails is None:
        return {}
    update: dict[str, Any] = {}
    events = list(state.get("guardrail_events", []))

    gate = guardrails.policy_gate(state.get("tool_results", []), state.get("outcome"))
    if not gate.allowed:
        events.append(gate.to_dict())
        update["outcome"] = "flagged_for_review"
        update["final_answer"] = ("This request needs human review before approval: "
                                  + "; ".join(gate.reasons) + ".")

    out = guardrails.check_output(update.get("final_answer", state.get("final_answer")))
    if not out.allowed:
        events.append(out.to_dict())
        update["final_answer"] = "[redacted by output guardrail] " + "; ".join(out.reasons)

    if len(events) != len(state.get("guardrail_events", [])):
        update["guardrail_events"] = events
    return update


def blocked_node(state: AgentState, client=None, guardrails=None) -> dict:
    return {"status": "blocked", "outcome": "blocked", "final_answer": None,
            "error": "Request blocked by input guardrail."}


def failed_node(state: AgentState, client=None, guardrails=None) -> dict:
    return {"status": "failed", "outcome": "failed", "final_answer": None,
            "error": f"Verification failed after {MAX_RETRIES} retries: "
                     f"{state.get('verifier_feedback')}"}


def increment_retry_node(state: AgentState, client=None, guardrails=None) -> dict:
    return {"retry_count": state.get("retry_count", 0) + 1, "status": "planning"}


# --------------------------------------------------------------------------- #
# Routers
# --------------------------------------------------------------------------- #

def route_after_input_guard(state: AgentState) -> str:
    return "blocked" if state.get("blocked") else "planner"


def route_after_planner(state: AgentState) -> str:
    return "tool_executor" if state.get("plan") else "verifier"


def route_after_verification(state: AgentState) -> str:
    if state.get("verification_passed"):
        return "responder"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retry"
    return "failed"
