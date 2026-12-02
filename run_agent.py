"""
Run a single task through the agent end to end.

Usage:
    python run_agent.py --task "Book a flight from JFK to SFO on 2026-10-14" --mock
    python run_agent.py --task "..." --model claude-haiku      # or gpt-4o-mini, llama-3.1-8b
    python run_agent.py --task "..." --mock --no-guardrails
"""

from __future__ import annotations

import argparse
import json

from src.agent.graph import build_graph, initial_state
from src.agent.llm_router import MODEL_REGISTRY, estimate_cost, get_client
from src.guardrails.guardrail_layer import GuardrailLayer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one task through the agent.")
    parser.add_argument("--task", required=True, help="Natural-language task for the agent.")
    parser.add_argument("--model", default="claude-haiku", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--mock", action="store_true",
                        help="Use the offline MockLLMClient (no API key/network needed).")
    parser.add_argument("--no-guardrails", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="print the full final state")
    args = parser.parse_args()

    model = "mock" if args.mock else args.model
    guardrails = None if args.no_guardrails else GuardrailLayer()
    app = build_graph(client=get_client(model), guardrails=guardrails)
    final = app.invoke(initial_state(args.task))

    if args.verbose:
        print(json.dumps(final, indent=2, default=str))
    print(f"\nmodel:    {model}")
    print(f"outcome:  {final.get('outcome')}")
    print(f"retries:  {final.get('retry_count', 0)}")
    print(f"tools:    {[r['tool'] for r in final.get('tool_results', [])]}")
    print(f"cost:     ${estimate_cost(model, final.get('input_tokens', 0), final.get('output_tokens', 0)):.6f}")
    if final.get("guardrail_events"):
        print(f"guardrails: {[e['stage'] + ': ' + '; '.join(e['reasons']) for e in final['guardrail_events']]}")
    print(f"\nanswer:   {final.get('final_answer') or 'FAILED/BLOCKED: ' + str(final.get('error'))}")


if __name__ == "__main__":
    main()
