"""
Multi-model router: one `get_client(model_key)` factory for every backend.

All backends implement `BaseLLMClient.complete(system, user) -> LLMResponse`,
so `nodes.py` runs unmodified against Claude, GPT, or Llama. Token counts come
from each provider's usage field, so cost is computed from real usage x the
per-token prices in MODEL_REGISTRY.

PRICES CHANGE. The numbers below are USD per 1M tokens and are the values this
project was benchmarked with; check each provider's pricing page and update
them before reporting cost numbers.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from src.agent.llm_client import (
    AnthropicLLMClient,
    BaseLLMClient,
    LLMResponse,
    MockLLMClient,
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    provider: str            # "anthropic" | "openai" | "groq" | "mock"
    model_id: str
    env_var: str | None      # API key env var (None for mock)
    input_price_per_m: float
    output_price_per_m: float


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "claude-haiku": ModelSpec(
        "claude-haiku", "anthropic",
        os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        "ANTHROPIC_API_KEY", 1.00, 5.00),
    "gpt-4o-mini": ModelSpec(
        "gpt-4o-mini", "openai",
        os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "OPENAI_API_KEY", 0.15, 0.60),
    "llama-3.1-8b": ModelSpec(
        "llama-3.1-8b", "groq",
        os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        "GROQ_API_KEY", 0.05, 0.08),
    "mock": ModelSpec("mock", "mock", "mock-llm", None, 0.0, 0.0),
}

REAL_BACKENDS = ("claude-haiku", "gpt-4o-mini", "llama-3.1-8b")


class _OpenAICompatibleClient(BaseLLMClient):
    """Chat Completions client; OpenAI and Groq share this API shape."""

    def __init__(self, sdk_client, model: str, model_key: str,
                 max_tokens: int = 1024, temperature: float = 0.0):
        self._client = sdk_client
        self.model = model
        self.model_key = model_key
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=latency_ms,
            model=self.model,
        )


class OpenAILLMClient(_OpenAICompatibleClient):
    def __init__(self, model: str = "gpt-4o-mini", **kw):
        from openai import OpenAI
        super().__init__(OpenAI(api_key=_require_key("OPENAI_API_KEY")), model, "gpt-4o-mini", **kw)


class GroqLLMClient(_OpenAICompatibleClient):
    def __init__(self, model: str = "llama-3.1-8b-instant", **kw):
        from groq import Groq
        super().__init__(Groq(api_key=_require_key("GROQ_API_KEY")), model, "llama-3.1-8b", **kw)


class RetryingClient(BaseLLMClient):
    """Retries transient API errors (rate limits, timeouts) with exponential backoff."""

    def __init__(self, inner: BaseLLMClient, attempts: int = 4, base_delay: float = 1.0):
        self.inner = inner
        self.model = inner.model
        self.model_key = inner.model_key
        self.attempts = attempts
        self.base_delay = base_delay

    def complete(self, system: str, user: str) -> LLMResponse:
        for attempt in range(self.attempts):
            try:
                return self.inner.complete(system, user)
            except Exception:  # noqa: BLE001 — provider SDKs raise different types
                if attempt == self.attempts - 1:
                    raise
                time.sleep(self.base_delay * (2 ** attempt))
        raise RuntimeError("unreachable")


def _require_key(env_var: str) -> str:
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(f"{env_var} is not set. Add it to .env (see .env.example).")
    return key


def is_available(model_key: str) -> bool:
    spec = MODEL_REGISTRY[model_key]
    return spec.env_var is None or bool(os.environ.get(spec.env_var))


def get_client(model_key: str, retry: bool = True) -> BaseLLMClient:
    """Return a BaseLLMClient for `model_key` (see MODEL_REGISTRY)."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {model_key!r}. Choose from: {sorted(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[model_key]

    if spec.provider == "mock":
        return MockLLMClient(model=spec.model_id)
    if spec.provider == "anthropic":
        client: BaseLLMClient = AnthropicLLMClient(model=spec.model_id, model_key=spec.key)
    elif spec.provider == "openai":
        client = OpenAILLMClient(model=spec.model_id)
    elif spec.provider == "groq":
        client = GroqLLMClient(model=spec.model_id)
    else:
        raise ValueError(f"Unsupported provider {spec.provider!r}")

    return RetryingClient(client) if retry else client


def estimate_cost(model_key: str, input_tokens: int, output_tokens: int) -> float:
    """USD cost of a run from token counts and MODEL_REGISTRY prices."""
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        return 0.0
    return (input_tokens * spec.input_price_per_m + output_tokens * spec.output_price_per_m) / 1_000_000
