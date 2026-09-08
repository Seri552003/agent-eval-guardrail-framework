"""
Thin LLM client used by the planner/verifier/responder nodes in Week 1.

Full multi-model routing (GPT-4o-mini / Llama-3.1 / Claude side-by-side) is
implemented in `llm_router.py` (Week 2 — stub in this build). This module
provides a single-model client plus a deterministic MockLLMClient so the
graph can be unit-tested and run end-to-end without hitting a real API or
spending a token.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "claude-haiku-4-5-20251001"


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str


class BaseLLMClient:
    def complete(self, system: str, user: str) -> LLMResponse:
        raise NotImplementedError


class AnthropicLLMClient(BaseLLMClient):
    """Real client backed by the Anthropic Messages API."""

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024):
        import anthropic  # imported lazily so MockLLMClient works with no SDK installed

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key, "
                "or run with --mock to use the offline MockLLMClient."
            )
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = "".join(block.text for block in resp.content if block.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency_ms,
            model=self.model,
        )


class MockLLMClient(BaseLLMClient):
    """
    Deterministic offline stand-in for the real API.

    Used by tests/test_agent_e2e.py and `run_agent.py --mock` so the graph,
    tool routing, and verification logic can be exercised without API
    credentials, network access, or cost. Branches on a marker word in the
    system prompt (PLAN / VERIFY) to return the right shape of JSON for each
    node — this is a stand-in for a real model, not a simulation of one.
    """

    def __init__(self, model: str = "mock-llm"):
        self.model = model

    def complete(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()

        if "PLAN" in system:
            text = json.dumps(
                {
                    "plan": [
                        {"tool": "check_calendar_availability",
                         "args": {"date": "2026-10-14"}},
                        {"tool": "get_flight_price",
                         "args": {"origin": "JFK", "destination": "SFO", "date": "2026-10-14"}},
                        {"tool": "check_travel_policy",
                         "args": {"category": "flight", "amount": 410.00}},
                    ]
                }
            )
        elif "VERIFY" in system:
            text = json.dumps({"passed": True, "reason": "Tool outputs are consistent and within policy."})
        else:
            text = "Booking confirmed for 2026-10-14: JFK -> SFO, $410.00, within travel policy."

        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text,
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=len(text.split()),
            latency_ms=latency_ms,
            model=self.model,
        )


def get_llm_client(model: Optional[str] = None) -> BaseLLMClient:
    """Factory used by nodes.py. Falls back to MockLLMClient with no API key."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLMClient(model=model or DEFAULT_MODEL)
    return MockLLMClient()
