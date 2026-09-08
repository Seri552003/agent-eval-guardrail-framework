"""
Week 1 entry point — run a single task through the agent end to end.

Usage:
    python run_agent.py --task "Book a flight from JFK to SFO on 2026-10-14"
    python run_agent.py --task "..." --mock      # no API key / network required
"""

from __future__ import annotations

import argparse
import json
import os

from src.agent.graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one task through the agent.")
    parser.add_argument("--task", required=True, help="Natural-language task for the agent.")
    parser.add_argument("--mock", action="store_true",
                         help="Force the offline MockLLMClient (no API key/network needed).")
    args = parser.parse_args()

    if args.mock:
        os.environ.pop("ANTHROPIC_API_KEY", None)

    app = build_graph()
    initial_state = {
        "task": args.task,
        "task_id": "manual-run",
        "retry_count": 0,
        "status": "planning",
    }

    final_state = app.invoke(initial_state)

    print("\n=== FINAL STATE ===")
    print(json.dumps(final_state, indent=2, default=str))
    print("\n=== ANSWER ===")
    print(final_state.get("final_answer") or f"FAILED: {final_state.get('error')}")


if __name__ == "__main__":
    main()
