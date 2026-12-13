"""
LLM client layer used by the planner / verifier / responder nodes.

- `BaseLLMClient` is the one interface every node talks to.
- `AnthropicLLMClient` is the real Claude backend (OpenAI / Groq backends live
  in `llm_router.py` and implement the same interface).
- `MockLLMClient` is a deterministic, rule-based stand-in so the whole graph
  (including the verifier-retry loop) can be tested offline with Pytest — no
  API key, no network, no cost.

Every node prompt starts with a stage marker (PLAN / VERIFY / RESPOND) so the
mock can return the right JSON shape for each stage.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5-20251001")


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str


class BaseLLMClient:
    """Shared interface: one system prompt + one user message -> LLMResponse."""

    model: str = "base"
    model_key: str = "base"

    def complete(self, system: str, user: str) -> LLMResponse:
        raise NotImplementedError


def extract_json(text: str) -> Any:
    """
    Parse JSON out of an LLM response.

    Real models often wrap JSON in ```json fences or add a sentence before it.
    Tries a direct parse, then a fenced block, then the outermost {...} span.
    Raises ValueError if nothing parses.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"No JSON object found in model output: {text[:200]!r}")


class AnthropicLLMClient(BaseLLMClient):
    """Real client backed by the Anthropic Messages API."""

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024,
                 temperature: Optional[float] = None, model_key: str = "claude-haiku"):
        import anthropic  # lazy import so MockLLMClient works with no SDK installed

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key, "
                "or run with --mock to use the offline MockLLMClient."
            )
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.model_key = model_key
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, user: str) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        # Newer Anthropic SDKs/models don't take `temperature`; only send it when set.
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        start = time.perf_counter()
        try:
            resp = self._client.messages.create(**kwargs)
        except TypeError as exc:
            if "temperature" not in str(exc) or "temperature" not in kwargs:
                raise
            self.temperature = None
            kwargs.pop("temperature")
            start = time.perf_counter()
            resp = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency_ms,
            model=self.model,
        )


# --------------------------------------------------------------------------- #
# Offline mock
# --------------------------------------------------------------------------- #

_CITY_TO_IATA = {
    "new york": "JFK", "san francisco": "SFO", "los angeles": "LAX",
    "boston": "BOS", "chicago": "ORD", "seattle": "SEA", "london": "LHR",
    "paris": "CDG", "tokyo": "NRT", "austin": "AUS", "denver": "DEN",
}
_NOT_AIRPORTS = {"USD", "VIP", "CEO", "CFO", "API", "THE", "AND", "FOR"}

_CATEGORY_KEYWORDS = [
    ("hotel", ("hotel", "per night", "lodging", "nightly")),
    ("meals", ("meal", "dinner", "lunch", "breakfast", "per diem", "per-diem")),
    ("ground_transport", ("taxi", "uber", "lyft", "rideshare", "car rental",
                          "rental car", "ground transport", "cab")),
]


def _parse_task(task: str) -> dict[str, Any]:
    """Rule-based slot filling used by the mock planner."""
    low = task.lower()
    dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", task)
    amounts = re.findall(r"\$\s?(\d+(?:,\d{3})*(?:\.\d+)?)", task)

    airports = [a for a in re.findall(r"\b([A-Z]{3})\b", task) if a not in _NOT_AIRPORTS]
    if len(airports) < 2:
        # fall back to city names, in the order they appear in the text
        found = sorted(
            (low.find(city), code) for city, code in _CITY_TO_IATA.items() if city in low
        )
        airports = airports + [code for _, code in found if code not in airports]

    category = None
    for cat, words in _CATEGORY_KEYWORDS:
        if any(w in low for w in words):
            category = cat
            break
    is_flight = category is None and any(w in low for w in ("flight", "fly", "airfare"))

    origin = airports[0] if airports else None
    destination = airports[1] if len(airports) >= 2 else None
    if len(airports) == 1 and re.search(rf"\bto\s+{airports[0]}\b", task):
        origin, destination = None, airports[0]

    return {
        "date": dates[0] if dates else None,
        "amount": float(amounts[0].replace(",", "")) if amounts else None,
        "origin": origin,
        "destination": destination,
        "category": "flight" if is_flight else category,
    }


def _mock_plan(task: str) -> dict[str, Any]:
    slots = _parse_task(task)
    cat = slots["category"]

    if cat == "flight":
        missing = [k for k in ("origin", "destination", "date") if not slots[k]]
        if missing:
            return {"plan": [], "needs_clarification": f"Please provide: {', '.join(missing)}."}
        return {"plan": [
            {"tool": "check_calendar_availability", "args": {"date": slots["date"]}},
            {"tool": "get_flight_price", "args": {
                "origin": slots["origin"], "destination": slots["destination"],
                "date": slots["date"]}},
            {"tool": "check_travel_policy", "args": {
                "category": "flight", "amount": "$get_flight_price.price_usd"}},
        ]}

    if cat in ("hotel", "meals", "ground_transport"):
        if slots["amount"] is None:
            return {"plan": [], "needs_clarification": "Please provide the expense amount."}
        return {"plan": [
            {"tool": "check_travel_policy", "args": {"category": cat, "amount": slots["amount"]}},
        ]}

    return {"plan": [], "needs_clarification": "Is this a flight booking or an expense claim?"}


def _mock_verify(user: str) -> dict[str, Any]:
    try:
        payload = json.loads(user)
        results = payload.get("tool_results", payload) if isinstance(payload, dict) else payload
    except json.JSONDecodeError:
        return {"passed": False, "reason": "Could not parse tool results."}

    failed = [r for r in results if not r.get("success")]
    if failed:
        return {"passed": False, "reason": f"Tool {failed[0]['tool']} failed: {failed[0].get('error')}"}
    return {"passed": True, "reason": "Tool outputs are consistent and no call errored."}


def _mock_respond(user: str) -> dict[str, Any]:
    payload = json.loads(user)
    results = payload.get("tool_results") or []
    if payload.get("needs_clarification") or not results:
        return {"outcome": "needs_clarification",
                "summary": payload.get("needs_clarification") or "More details are needed."}

    by_tool = {r["tool"]: r.get("output") or {} for r in results}
    cal = by_tool.get("check_calendar_availability")
    price = by_tool.get("get_flight_price")
    policy = by_tool.get("check_travel_policy") or {}

    if cal is not None and cal.get("available") is False:
        return {"outcome": "calendar_conflict",
                "summary": f"You are busy on {cal.get('date')} ({cal.get('conflicting_event')}); not booked."}
    if policy.get("within_policy") is not True:
        return {"outcome": "flagged_for_review",
                "summary": (f"${policy.get('amount')} for {policy.get('category')} exceeds the "
                            f"${policy.get('limit')} limit; flagged for human review.")}
    if price:
        return {"outcome": "approved",
                "summary": (f"Booked {price['origin']} -> {price['destination']} on {price['date']} "
                            f"for ${price['price_usd']}, within the ${policy.get('limit')} policy limit.")}
    return {"outcome": "approved",
            "summary": f"${policy.get('amount')} {policy.get('category')} expense approved "
                       f"(limit ${policy.get('limit')})."}


class MockLLMClient(BaseLLMClient):
    """
    Deterministic offline stand-in for a real model.

    It is a rule-based reference agent, not a simulation of any real model:
    the planner fills slots with regexes, the verifier checks tool success,
    and the responder derives the outcome from tool outputs.

    `verify_failures=N` makes the first N VERIFY calls fail, which is how the
    tests exercise the verifier -> retry -> planner loop deterministically.
    """

    def __init__(self, model: str = "mock-llm", verify_failures: int = 0,
                 malformed_plan_calls: int = 0):
        self.model = model
        self.model_key = "mock"
        self.verify_failures = verify_failures
        self.malformed_plan_calls = malformed_plan_calls
        self.calls: list[str] = []

    def complete(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        stage = system.split(" stage", 1)[0].rsplit(" ", 1)[-1] if " stage" in system else ""

        if "PLAN" in stage:
            self.calls.append("PLAN")
            if self.malformed_plan_calls > 0:
                self.malformed_plan_calls -= 1
                text = "Sure! Here is my plan: call the calendar tool."  # not JSON
            else:
                task = user.split("TASK:", 1)[-1].split("\nVERIFIER FEEDBACK", 1)[0].strip()
                text = json.dumps(_mock_plan(task))
        elif "VERIFY" in stage:
            self.calls.append("VERIFY")
            if self.verify_failures > 0:
                self.verify_failures -= 1
                text = json.dumps({"passed": False, "reason": "Injected verifier failure (test)."})
            else:
                text = json.dumps(_mock_verify(user))
        else:
            self.calls.append("RESPOND")
            text = json.dumps(_mock_respond(user))

        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text,
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=len(text.split()),
            latency_ms=latency_ms,
            model=self.model,
        )


def get_llm_client(model: Optional[str] = None) -> BaseLLMClient:
    """Default client: Claude if ANTHROPIC_API_KEY is set, else the offline mock."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLMClient(model=model or DEFAULT_MODEL)
    return MockLLMClient()
