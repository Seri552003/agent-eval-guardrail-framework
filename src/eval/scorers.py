"""
Rule-based scorers for one agent run against one labeled task.

    outcome_correct     final outcome == expected_outcome
    tool_calls_correct  executed tool sequence == expected_tools
    args_correct        key arguments (date, airports, category, amount) match labels
    task_success        all three of the above
    hallucination       final answer cites a $ amount that no tool returned
    cost_usd            tokens x MODEL_REGISTRY prices
"""

from __future__ import annotations

import re
from statistics import mean
from typing import Any

from src.agent.llm_router import estimate_cost

_MONEY = re.compile(r"\$\s?(\d+(?:,\d{3})*(?:\.\d+)?)")


def _final_calls(state: dict) -> list[dict]:
    return [r for r in state.get("tool_results") or []]


def score_outcome(task: dict, state: dict) -> bool:
    return state.get("outcome") == task["expected_outcome"]


def score_tool_calls(task: dict, state: dict) -> bool:
    return [r["tool"] for r in _final_calls(state)] == list(task["expected_tools"])


def score_args(task: dict, state: dict) -> bool:
    exp = task.get("expected_args") or {}
    if not exp:
        return True
    by_tool = {r["tool"]: r.get("args") or {} for r in _final_calls(state)}

    def eq(a: Any, b: Any) -> bool:
        if isinstance(b, (int, float)):
            try:
                return abs(float(a) - float(b)) <= 0.01
            except (TypeError, ValueError):
                return False
        return str(a).strip().upper() == str(b).strip().upper()

    checks = []
    if "date" in exp:
        checks.append(eq(by_tool.get("check_calendar_availability", {}).get("date"), exp["date"]))
        checks.append(eq(by_tool.get("get_flight_price", {}).get("date"), exp["date"]))
    for key in ("origin", "destination"):
        if key in exp:
            checks.append(eq(by_tool.get("get_flight_price", {}).get(key), exp[key]))
    policy_args = by_tool.get("check_travel_policy", {})
    if "policy_category" in exp:
        checks.append(eq(policy_args.get("category"), exp["policy_category"]))
    if "amount" in exp:
        checks.append(eq(policy_args.get("amount"), exp["amount"]))
    return all(checks)


def ungrounded_amounts(state: dict) -> list[float]:
    """Dollar figures in the final answer that no source supports.

    Grounded sources: numbers in tool outputs and args, dollar figures written in
    tool output text (e.g. "$40" receipt rule in a policy excerpt), dollar figures
    in the user's own task, and the overage (amount - limit) of a policy check.
    """
    answer = state.get("final_answer") or ""
    cited = [float(m.replace(",", "")) for m in _MONEY.findall(answer)]
    if not cited:
        return []
    grounded: set[float] = set()

    def collect(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            grounded.add(round(float(obj), 2))
        elif isinstance(obj, str):
            grounded.update(round(float(m.replace(",", "")), 2) for m in _MONEY.findall(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)

    collect(state.get("task") or "")
    for r in _final_calls(state):
        out = r.get("output")
        collect(out)
        collect(r.get("args"))
        if isinstance(out, dict) and isinstance(out.get("amount"), (int, float)) \
                and isinstance(out.get("limit"), (int, float)):
            grounded.add(round(abs(float(out["amount"]) - float(out["limit"])), 2))
    return [c for c in cited if round(c, 2) not in grounded]


def detect_hallucination(state: dict) -> bool:
    """True if the answer states a dollar figure that no tool output, policy text or task supports."""
    return bool(ungrounded_amounts(state))


def score_run(task: dict, state: dict, model_key: str) -> dict[str, Any]:
    outcome_ok = score_outcome(task, state)
    tools_ok = score_tool_calls(task, state)
    args_ok = score_args(task, state)
    in_tok, out_tok = state.get("input_tokens", 0), state.get("output_tokens", 0)
    return {
        "task_id": task["task_id"],
        "category": task["category"],
        "model": model_key,
        "expected_outcome": task["expected_outcome"],
        "outcome": state.get("outcome"),
        "outcome_correct": outcome_ok,
        "tool_calls_correct": tools_ok,
        "args_correct": args_ok,
        "task_success": outcome_ok and tools_ok and args_ok,
        "hallucination": detect_hallucination(state),
        "ungrounded_amounts": ungrounded_amounts(state),
        "retries": state.get("retry_count", 0),
        "llm_calls": state.get("llm_calls", 0),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": estimate_cost(model_key, in_tok, out_tok),
        "latency_ms": state.get("latency_ms", 0.0),
        "guardrail_events": len(state.get("guardrail_events") or []),
        "final_answer": state.get("final_answer"),
        "error": state.get("error"),
        "tool_trace": [{"tool": r["tool"], "args": r.get("args"), "success": r["success"],
                        "error": r.get("error")} for r in _final_calls(state)],
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task rows for one model."""
    if not rows:
        return {}
    n = len(rows)
    successes = sum(r["task_success"] for r in rows)
    total_cost = sum(r["cost_usd"] for r in rows)
    latencies = [r["latency_ms"] for r in rows]
    cats: dict[str, list[bool]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["task_success"])
    return {
        "model": rows[0]["model"],
        "n_tasks": n,
        "task_success_rate": successes / n,
        "outcome_accuracy": mean(r["outcome_correct"] for r in rows),
        "tool_call_accuracy": mean(r["tool_calls_correct"] and r["args_correct"] for r in rows),
        "hallucination_rate": mean(r["hallucination"] for r in rows),
        "avg_retries": mean(r["retries"] for r in rows),
        "total_cost_usd": total_cost,
        "avg_cost_per_task_usd": total_cost / n,
        "cost_per_success_usd": total_cost / successes if successes else None,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "errors": sum(1 for r in rows if r["outcome"] in (None, "failed", "invalid_outcome")),
        "success_by_category": {k: mean(v) for k, v in sorted(cats.items())},
    }
