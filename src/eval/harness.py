"""
Evaluation harness: run every synthetic task through the agent on every
configured LLM backend, score each run, and write results.

Usage:
    # offline, deterministic (no API keys):
    python -m src.eval.harness --models mock

    # the 3-backend benchmark (needs ANTHROPIC_API_KEY, OPENAI_API_KEY, GROQ_API_KEY):
    python -m src.eval.harness --models claude-haiku,gpt-4o-mini,llama-3.1-8b

    # same, and write the results table into README.md:
    python -m src.eval.harness --models claude-haiku,gpt-4o-mini,llama-3.1-8b --update-readme

    # no credit card for OpenAI? GPT via Groq (same key as Llama) or GitHub Models:
    python -m src.eval.harness --models claude-haiku,gpt-oss-20b,llama-3.1-8b --update-readme
    python -m src.eval.harness --models gpt-4o-mini-github

    # ablation: no verifier/retry loop
    python -m src.eval.harness --models claude-haiku --no-verifier

    # CI gate: exit 1 if any model's task success rate < 0.75
    python -m src.eval.harness --models mock --fail-under 0.75

Outputs (data/eval_results/):
    run_<timestamp>.json   config + per-model summary + every scored run
    run_<timestamp>.csv    one row per (model, task)
    latest.json            copy of the most recent run (read by the dashboard)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent.graph import build_graph, initial_state
from src.agent.llm_router import MODEL_REGISTRY, get_client, is_available, is_local_url
from src.eval.scorers import score_run, summarize
from src.generator.task_generator import DEFAULT_OUT as DEFAULT_TASKS, load_tasks
from src.guardrails.guardrail_layer import GuardrailLayer

RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "eval_results"
README = Path(__file__).resolve().parents[2] / "README.md"
README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
DISPLAY_NAMES = {"claude-haiku": "Claude Haiku 4.5", "gpt-4o-mini": "GPT-4o-mini",
                 "gpt-oss-20b": "GPT-OSS 20B (Groq)",
                 "gpt-4o-mini-github": "GPT-4o-mini (GitHub Models)",
                 "llama-3.1-8b": "Llama 3.1 8B (Groq)", "mock": "Mock (offline)"}


def run_model(model_key: str, tasks: list[dict], use_verifier: bool = True,
              use_guardrails: bool = True, workers: int = 1) -> list[dict[str, Any]]:
    client = get_client(model_key)
    app = build_graph(client=client, guardrails=GuardrailLayer() if use_guardrails else None,
                      use_verifier=use_verifier)

    def run_one(task: dict) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            state = app.invoke(initial_state(task["task"], task["task_id"]),
                               {"recursion_limit": 50})
        except Exception as exc:  # noqa: BLE001 — a crashed run is a failed run, not a crashed eval
            state = {"outcome": None, "error": f"{type(exc).__name__}: {exc}"}
        row = score_run(task, state, model_key)
        row["wall_ms"] = (time.perf_counter() - start) * 1000
        return row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(run_one, tasks))


def crashed_runs(result: dict[str, Any]) -> dict[str, int]:
    """Runs per model that ended in an API/runtime error rather than an agent outcome."""
    counts: dict[str, int] = {}
    for r in result["runs"]:
        if r["outcome"] is None and r.get("error"):
            counts[r["model"]] = counts.get(r["model"], 0) + 1
    return counts


def _report_crashes(model_key: str, rows: list[dict]) -> None:
    """Print API/runtime errors so a broken key or model id is obvious, not a silent 0%."""
    crashed = [r for r in rows if r["outcome"] is None and r.get("error")]
    if not crashed:
        return
    print(f"[error] {model_key}: {len(crashed)}/{len(rows)} runs crashed. First error:\n"
          f"        {crashed[0]['error'][:400]}", file=sys.stderr)
    if len(crashed) == len(rows):
        print(f"        Every {model_key} run failed: check its API key and model id "
              f"(see .env.example), then rerun.", file=sys.stderr)


def run_eval(models: list[str], tasks: list[dict], use_verifier: bool = True,
             use_guardrails: bool = True, workers: int = 1) -> dict[str, Any]:
    all_rows: list[dict] = []
    summaries: dict[str, dict] = {}
    skipped: list[str] = []
    for m in models:
        if not is_available(m):
            print(f"[skip] {m}: {MODEL_REGISTRY[m].env_var} not set", file=sys.stderr)
            skipped.append(m)
            continue
        print(f"[run] {m} on {len(tasks)} tasks ...", file=sys.stderr)
        rows = run_model(m, tasks, use_verifier, use_guardrails, workers)
        all_rows += rows
        summaries[m] = summarize(rows)
        _report_crashes(m, rows)

    overall = summarize([{**r, "model": "ALL"} for r in all_rows]) if all_rows else {}
    return {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "config": {"models": models, "skipped": skipped, "n_tasks": len(tasks),
                   "use_verifier": use_verifier, "use_guardrails": use_guardrails,
                   "model_ids": {m: MODEL_REGISTRY[m].model_id for m in models},
                   "local_models": [m for m in models if MODEL_REGISTRY[m].provider == "custom"
                                    and is_local_url(os.environ.get("LLAMA_BASE_URL", ""))]},
        "summary": summaries,
        "overall": overall,
        "runs": all_rows,
    }


def write_results(result: dict[str, Any], out_dir: Path = RESULTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run_{result['run_id']}.json"
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    if result["runs"]:
        fields = [k for k in result["runs"][0] if k not in ("tool_trace",)]
        with (out_dir / f"run_{result['run_id']}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(result["runs"])
    return path


_DEFAULT_IDS = {"claude-haiku": "claude-haiku-4-5-20251001", "gpt-4o-mini": "gpt-4o-mini",
                "gpt-oss-20b": "openai/gpt-oss-20b", "gpt-4o-mini-github": "openai/gpt-4o-mini",
                "llama-3.1-8b": "llama-3.1-8b-instant"}
_GITHUB_LLAMA_DEFAULT = "meta/Meta-Llama-3.1-8B-Instruct"


def display_name(model_key: str, model_id: str | None, local: bool = False) -> str:
    """Friendly name; shows the real model id when .env overrides the default one."""
    if local:
        return f"Llama: `{model_id}` (local, Ollama)"
    name = DISPLAY_NAMES.get(model_key, model_key)
    if model_key == "llama-3.1-8b" and model_id == _GITHUB_LLAMA_DEFAULT:
        return "Llama 3.1 8B (GitHub Models)"
    if model_id and model_key in _DEFAULT_IDS and model_id != _DEFAULT_IDS[model_key]:
        family = {"claude-haiku": "Claude", "llama-3.1-8b": "Llama"}.get(model_key, "GPT")
        return f"{family}: `{model_id}`"
    return name


def results_markdown(result: dict[str, Any]) -> str:
    """Markdown results table for one harness run."""
    cfg = result["config"]
    lines = [f"_Run `{result['run_id']}` · {cfg['n_tasks']} tasks · verifier="
             f"{'on' if cfg['use_verifier'] else 'off'} · guardrails="
             f"{'on' if cfg['use_guardrails'] else 'off'}._", "",
             "| Backend | Task success | Tool-call acc. | Cost / task | Cost / success | p95 latency |",
             "|---|---|---|---|---|---|"]
    ids = cfg.get("model_ids", {})
    local = set(cfg.get("local_models", []))
    rows = [(display_name(m, ids.get(m), m in local), s) for m, s in result["summary"].items()]
    if len(rows) > 1 and result.get("overall"):
        rows.append(("**All backends**", result["overall"]))
    for name, s in rows:
        n_ok = round(s["task_success_rate"] * s["n_tasks"])
        cps = s["cost_per_success_usd"]
        lines.append(
            f"| {name} | {s['task_success_rate']:.1%} ({n_ok}/{s['n_tasks']}) "
            f"| {s['tool_call_accuracy']:.1%} | ${s['avg_cost_per_task_usd']:.5f} "
            f"| {'n/a' if cps is None else f'${cps:.5f}'} | {s['latency_p95_ms'] / 1000:.2f}s |")
    return "\n".join(lines)


def update_readme(result: dict[str, Any], readme: Path | None = None) -> bool:
    """Replace the block between the RESULTS markers in README.md. Returns False if no markers."""
    readme = readme or README  # resolved at call time so tests can redirect it
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    readme.write_text(f"{head}{README_START}\n{results_markdown(result)}\n{README_END}{tail}",
                      encoding="utf-8")
    return True


def print_table(result: dict[str, Any]) -> None:
    header = (f"{'model':<14}{'success':>9}{'outcome':>9}{'tools':>8}{'halluc':>8}"
              f"{'retries':>9}{'$/task':>11}{'$/success':>11}{'p95 ms':>9}")
    print(header)
    print("-" * len(header))
    rows = list(result["summary"].values())
    if len(rows) > 1 and result.get("overall"):
        rows.append(result["overall"])
    for s in rows:
        cps = s["cost_per_success_usd"]
        print(f"{s['model']:<14}{s['task_success_rate']:>9.1%}{s['outcome_accuracy']:>9.1%}"
              f"{s['tool_call_accuracy']:>8.1%}{s['hallucination_rate']:>8.1%}"
              f"{s['avg_retries']:>9.2f}{s['avg_cost_per_task_usd']:>11.5f}"
              f"{(cps if cps is not None else float('nan')):>11.5f}{s['latency_p95_ms']:>9.0f}")
    for s in result["summary"].values():
        print(f"\n{s['model']} success by category: "
              + ", ".join(f"{k}={v:.0%}" for k, v in s["success_by_category"].items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent evaluation harness.")
    parser.add_argument("--models", default="mock",
                        help=f"comma-separated keys from {sorted(MODEL_REGISTRY)}")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--limit", type=int, default=None, help="only run the first N tasks")
    parser.add_argument("--no-verifier", action="store_true", help="ablate the verifier/retry loop")
    parser.add_argument("--no-guardrails", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="parallel tasks per model")
    parser.add_argument("--fail-under", type=float, default=None,
                        help="exit 1 if any model's task success rate is below this")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--update-readme", action="store_true",
                        help="write this run's results table into README.md")
    parser.add_argument("--allow-crashes", action="store_true",
                        help="with --update-readme, write the table even if some runs crashed")
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in MODEL_REGISTRY]
    if unknown:
        parser.error(f"unknown model(s) {unknown}; choose from {sorted(MODEL_REGISTRY)}")

    tasks = load_tasks(args.tasks)[: args.limit]
    result = run_eval(models, tasks, not args.no_verifier, not args.no_guardrails, args.workers)
    if not result["summary"]:
        print("No models ran (missing API keys?). Use --models mock to run offline.", file=sys.stderr)
        return 2

    path = write_results(result, args.out_dir)
    print_table(result)
    print(f"\nWrote {path}")
    crashed = crashed_runs(result)
    if args.update_readme and crashed and not args.allow_crashes:
        print(f"NOT updating {README.name}: {sum(crashed.values())} runs crashed "
              f"({', '.join(f'{m}: {n}' for m, n in crashed.items())}). Crashed runs count as "
              f"failures, so the table would understate those models. Fix the error and rerun, "
              f"or pass --allow-crashes to write it anyway.", file=sys.stderr)
    elif args.update_readme:
        if update_readme(result):
            print(f"Updated results table in {README.name}")
        else:
            print(f"WARNING: no {README_START} markers found in {README.name}", file=sys.stderr)

    if args.fail_under is not None:
        low = {m: s["task_success_rate"] for m, s in result["summary"].items()
               if s["task_success_rate"] < args.fail_under}
        if low:
            print(f"FAIL: task success below {args.fail_under:.0%}: {low}", file=sys.stderr)
            return 1
        print(f"PASS: all models >= {args.fail_under:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
