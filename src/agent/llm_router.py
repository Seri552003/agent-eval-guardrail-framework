"""
Multi-model router: one `get_client(model_key)` factory for every backend.

All backends implement `BaseLLMClient.complete(system, user) -> LLMResponse`,
so `nodes.py` runs unmodified against Claude, GPT, or Llama. Token counts come
from each provider's usage field, so cost is computed from real usage x the
per-token prices in MODEL_REGISTRY.

PRICES CHANGE. The numbers below are USD per 1M tokens; check each provider's
pricing page and update them before reporting cost numbers.

GPT without an OpenAI billing account (both need no credit card):
  gpt-oss-20b         OpenAI's open-weight GPT model, served by Groq (same GROQ_API_KEY as Llama)
  llama-3.1-8b        with LLAMA_PROVIDER=github in .env, runs Llama on GitHub Models
                      (Groq no longer serves Llama chat models)
  gpt-4o-mini-github  GPT-4o-mini through GitHub Models (free tier, rate-limited,
                      GITHUB_MODELS_TOKEN = a GitHub token with the "Models" read permission).
                      Its cost column uses OpenAI's list price so it stays comparable;
                      the free tier itself is not billed.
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
    provider: str            # "anthropic" | "openai" | "groq" | "github" | "custom" | "mock"
    model_id: str
    env_var: str | None      # API key env var (None for mock)
    input_price_per_m: float
    output_price_per_m: float


def is_local_url(url: str) -> bool:
    """True for a model server on this machine, e.g. Ollama at http://localhost:11434/v1."""
    return any(h in (url or "").lower() for h in ("://localhost", "://127.0.0.1", "://[::1]"))


def _llama_spec() -> ModelSpec:
    provider = os.environ.get("LLAMA_PROVIDER", "groq").strip().lower() or "groq"
    if provider == "github":
        return ModelSpec("llama-3.1-8b", "github",
                         os.environ.get("LLAMA_MODEL", "meta/Meta-Llama-3.1-8B-Instruct"),
                         "GITHUB_MODELS_TOKEN", 0.05, 0.08)
    if provider == "custom":
        if is_local_url(os.environ.get("LLAMA_BASE_URL", "")):
            # running on this machine (e.g. Ollama): no key needed, no per-token cost
            return ModelSpec("llama-3.1-8b", "custom",
                             os.environ.get("LLAMA_MODEL", "llama3.1:8b"), None, 0.0, 0.0)
        return ModelSpec("llama-3.1-8b", "custom",
                         os.environ.get("LLAMA_MODEL", "llama3.1-8b"),
                         "LLAMA_API_KEY", 0.05, 0.08)
    return ModelSpec("llama-3.1-8b", "groq",
                     os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),  # retired on Groq
                     "GROQ_API_KEY", 0.05, 0.08)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "claude-haiku": ModelSpec(
        "claude-haiku", "anthropic",
        os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        "ANTHROPIC_API_KEY", 1.00, 5.00),
    "gpt-4o-mini": ModelSpec(
        "gpt-4o-mini", "openai",
        os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "OPENAI_API_KEY", 0.15, 0.60),
    # Llama: Groq retired its Llama chat models. LLAMA_PROVIDER picks where to run it:
    #   github -> GitHub Models (GITHUB_MODELS_TOKEN, model id in LLAMA_MODEL)
    #   custom -> any OpenAI-compatible API, e.g. Cerebras or Hugging Face
    #             (LLAMA_BASE_URL, LLAMA_API_KEY, LLAMA_MODEL)
    "llama-3.1-8b": _llama_spec(),
    "gpt-oss-20b": ModelSpec(
        "gpt-oss-20b", "groq",
        os.environ.get("GROQ_GPT_MODEL", "openai/gpt-oss-20b"),
        "GROQ_API_KEY", 0.10, 0.50),
    "gpt-4o-mini-github": ModelSpec(
        "gpt-4o-mini-github", "github",
        os.environ.get("GITHUB_MODELS_MODEL", "openai/gpt-4o-mini"),
        "GITHUB_MODELS_TOKEN", 0.15, 0.60),
    "mock": ModelSpec("mock", "mock", "mock-llm", None, 0.0, 0.0),
}

REAL_BACKENDS = ("claude-haiku", "gpt-4o-mini", "llama-3.1-8b")
# no-credit-card line-up: Claude (Anthropic) + GPT (open-weight, Groq) + Llama (Groq)
CARD_FREE_BACKENDS = ("claude-haiku", "gpt-oss-20b", "llama-3.1-8b")
GITHUB_MODELS_URL = os.environ.get("GITHUB_MODELS_URL", "https://models.github.ai/inference")


class _OpenAICompatibleClient(BaseLLMClient):
    """Chat Completions client; OpenAI and Groq share this API shape."""

    def __init__(self, sdk_client, model: str, model_key: str,
                 max_tokens: int = 1024, temperature: float = 0.0,
                 extra_params: dict | None = None):
        self._client = sdk_client
        self.model = model
        self.model_key = model_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_params = extra_params or {}

    def complete(self, system: str, user: str) -> LLMResponse:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            **self.extra_params,
        )
        latency_ms = (time.perf_counter() - start) * 1000
        if not hasattr(resp, "choices"):
            # The SDK returns the raw body when the server doesn't send JSON
            # (an HTML error page, a proxy block, a wrong endpoint URL).
            raise RuntimeError(
                f"{self.model_key}: the API at {getattr(self._client, 'base_url', '?')} returned "
                f"a non-JSON response, so it is likely a wrong URL, blocked network or service "
                f"error. Start of response: {str(resp)[:300]!r}")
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
    def __init__(self, model: str = "llama-3.1-8b-instant", model_key: str = "llama-3.1-8b", **kw):
        from groq import Groq
        if "gpt-oss" in model:
            # reasoning model: keep reasoning short so it doesn't eat the output budget
            kw.setdefault("max_tokens", 4096)
            kw.setdefault("extra_params", {"reasoning_effort": "low"})
        super().__init__(Groq(api_key=_require_key("GROQ_API_KEY")), model, model_key, **kw)


class CustomOpenAICompatibleClient(_OpenAICompatibleClient):
    """Any OpenAI-compatible chat API: base URL in LLAMA_BASE_URL, key in LLAMA_API_KEY."""

    def __init__(self, model: str, model_key: str = "llama-3.1-8b", **kw):
        from openai import OpenAI
        base_url = os.environ.get("LLAMA_BASE_URL", "").strip()
        if not base_url:
            raise RuntimeError("LLAMA_PROVIDER=custom needs LLAMA_BASE_URL in .env "
                               "(e.g. https://api.cerebras.ai/v1).")
        if is_local_url(base_url):
            api_key = os.environ.get("LLAMA_API_KEY") or "local"  # local servers ignore it
            kw.setdefault("max_tokens", 1024)
        else:
            api_key = _require_key("LLAMA_API_KEY")
        # local models on a CPU can take a while per call
        sdk = OpenAI(base_url=base_url, api_key=api_key, timeout=600.0)
        super().__init__(sdk, model, model_key, **kw)


class GitHubModelsLLMClient(_OpenAICompatibleClient):
    """GPT models through GitHub Models' OpenAI-compatible endpoint (no billing account needed)."""

    def __init__(self, model: str = "openai/gpt-4o-mini", model_key: str = "gpt-4o-mini-github", **kw):
        from openai import OpenAI
        sdk = OpenAI(base_url=GITHUB_MODELS_URL, api_key=_require_key("GITHUB_MODELS_TOKEN"))
        super().__init__(sdk, model, model_key, **kw)


class RetryingClient(BaseLLMClient):
    """Retries transient API errors (rate limits, timeouts) with exponential backoff.

    Defaults wait 2+4+8+16+32 s (about a minute) before giving up, which rides out
    per-minute rate limits on free tiers (Groq, GitHub Models).
    """

    def __init__(self, inner: BaseLLMClient, attempts: int = 6, base_delay: float = 2.0):
        self.inner = inner
        self.model = inner.model
        self.model_key = inner.model_key
        self.attempts = attempts
        self.base_delay = base_delay

    def complete(self, system: str, user: str) -> LLMResponse:
        for attempt in range(self.attempts):
            try:
                return self.inner.complete(system, user)
            except Exception as exc:  # noqa: BLE001 — provider SDKs raise different types
                if attempt == self.attempts - 1 or not is_transient(exc):
                    raise
                time.sleep(self.base_delay * (2 ** attempt))
        raise RuntimeError("unreachable")


def is_transient(exc: Exception) -> bool:
    """True for errors worth retrying: rate limits, timeouts, connection drops, 5xx.

    Bad keys (401/403), unknown models (404), bad requests (400) and code errors
    (TypeError) fail the same way every time, so they are raised immediately.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    name = type(exc).__name__
    return any(k in name for k in ("RateLimit", "Timeout", "Connection", "Overloaded",
                                   "InternalServer", "ServiceUnavailable"))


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
        client = GroqLLMClient(model=spec.model_id, model_key=spec.key)
    elif spec.provider == "github":
        client = GitHubModelsLLMClient(model=spec.model_id, model_key=spec.key)
    elif spec.provider == "custom":
        client = CustomOpenAICompatibleClient(model=spec.model_id, model_key=spec.key)
    else:
        raise ValueError(f"Unsupported provider {spec.provider!r}")

    return RetryingClient(client) if retry else client


def estimate_cost(model_key: str, input_tokens: int, output_tokens: int) -> float:
    """USD cost of a run from token counts and MODEL_REGISTRY prices."""
    spec = MODEL_REGISTRY.get(model_key)
    if spec is None:
        return 0.0
    return (input_tokens * spec.input_price_per_m + output_tokens * spec.output_price_per_m) / 1_000_000
