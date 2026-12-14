"""
Check that each configured LLM backend is reachable and answers, without
running the benchmark. Prints a status per backend; never prints API keys.

    python -m src.eval.check_backends                 # every backend with a key set
    python -m src.eval.check_backends llama-3.1-8b    # just one

For GitHub Models it also lists the Llama model ids your token can use.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request

from src.agent.llm_router import (GITHUB_MODELS_URL, MODEL_REGISTRY, REAL_BACKENDS, get_client,
                                  is_available, is_local_url)

EXTRA = ("gpt-oss-20b", "gpt-4o-mini-github")
_SECRET = re.compile(r"(sk-ant-[\w-]+|sk-[\w-]{20,}|gsk_\w+|github_pat_\w+|ghp_\w+)")


def _clean(text: str, limit: int = 300) -> str:
    """One line, trimmed, with anything that looks like a key masked."""
    return _SECRET.sub("[key hidden]", " ".join(str(text).split()))[:limit]


def check_github_catalog() -> None:
    token = os.environ.get("GITHUB_MODELS_TOKEN")
    if not token:
        print("  catalog: skipped (GITHUB_MODELS_TOKEN not set)")
        return
    url = GITHUB_MODELS_URL.replace("/inference", "") + "/catalog/models"
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}", "Accept": "application/json",
        "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status, ctype, body = resp.status, resp.headers.get("content-type"), resp.read()
    except urllib.error.HTTPError as exc:
        status, ctype, body = exc.code, exc.headers.get("content-type"), exc.read()
    except Exception as exc:  # noqa: BLE001 — network errors vary by platform
        print(f"  catalog: FAILED to connect: {_clean(exc)}")
        print("           -> network is blocking models.github.ai; try another network (e.g. phone hotspot)")
        return

    print(f"  catalog: HTTP {status}, content-type {ctype}")
    try:
        data = json.loads(body)
        ids = [m.get("id") or m.get("name") for m in data] if isinstance(data, list) else []
        llamas = [i for i in ids if i and "llama" in i.lower()]
        print(f"  catalog: {len(ids)} models; Llama ids: {llamas or 'none found'}")
    except (json.JSONDecodeError, AttributeError, TypeError):
        print(f"  catalog: not JSON. Start of reply: {_clean(body.decode('utf-8', 'replace'))!r}")
        if status in (401, 403):
            print("           -> token rejected: it needs the 'Models' permission set to Read-only")


def check_custom_models() -> None:
    """List Llama ids from an OpenAI-compatible /models endpoint (LLAMA_PROVIDER=custom)."""
    base = os.environ.get("LLAMA_BASE_URL", "").strip()
    print(f"  base url: {base or '(LLAMA_BASE_URL not set)'}")
    key = os.environ.get("LLAMA_API_KEY") or ("local" if is_local_url(base) else "")
    if not base or not key:
        return
    try:
        from openai import OpenAI
        ids = [m.id for m in OpenAI(base_url=base, api_key=key, timeout=30.0).models.list().data]
        llamas = [i for i in ids if "llama" in i.lower()]
        print(f"  models: {len(ids)} available; Llama ids: {llamas or 'none found'}")
    except Exception as exc:  # noqa: BLE001
        print(f"  models: could not list ({type(exc).__name__}: {_clean(exc, 200)})")
        if is_local_url(base):
            print("          -> is Ollama running? Open the Ollama app, or run: ollama serve")


def check_model(key: str) -> bool:
    spec = MODEL_REGISTRY[key]
    print(f"\n{key}  ({spec.provider}: {spec.model_id})")
    if spec.provider == "mock":
        print("  OK (offline mock, no network needed)")
        return True
    if not is_available(key):
        print(f"  SKIPPED: {spec.env_var} not set in .env")
        return False
    if spec.provider == "github":
        check_github_catalog()
    if spec.provider == "custom":
        check_custom_models()
    try:
        resp = get_client(key, retry=False).complete(
            "You are a connectivity check. Reply with the single word OK.", "ping")
        print(f"  chat: OK  reply={_clean(resp.text, 40)!r}  tokens in/out={resp.input_tokens}/{resp.output_tokens}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  chat: FAILED  {type(exc).__name__}: {_clean(exc)}")
        msg = str(exc)
        if "404" in msg or "not found" in msg.lower() or "unknown_model" in msg:
            print("        -> model id not available: pick one from the catalog list and set it in .env")
        elif "401" in msg or "403" in msg or "auth" in msg.lower():
            print("        -> key/token rejected or network blocked: re-copy the key, or try another network")
        elif "timed out" in msg.lower() or "10060" in msg or "connect" in msg.lower():
            print("        -> could not connect: the network is blocking this service; try another network")
        return False


def main(argv: list[str] | None = None) -> int:
    keys = (argv if argv is not None else sys.argv[1:]) or [
        k for k in (*REAL_BACKENDS, *EXTRA) if is_available(k)]
    unknown = [k for k in keys if k not in MODEL_REGISTRY]
    if unknown:
        print(f"Unknown model key(s) {unknown}; choose from {sorted(MODEL_REGISTRY)}")
        return 2
    if not keys:
        print("No backend keys found in .env.")
        return 2
    results = {k: check_model(k) for k in keys}
    print("\nSummary: " + ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
