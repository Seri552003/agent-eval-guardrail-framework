# Architecture

## Agent graph (`src/agent/graph.py`)

| Node | Role |
|---|---|
| `input_guard` | `GuardrailLayer.check_input`. If blocked, the request goes to `blocked` and makes no LLM call. |
| `planner` | LLM. Returns `{"plan": [...], "needs_clarification": ...}`. It gets verifier feedback on retries. |
| `tool_executor` | Resolves `$tool.field` references, runs the schema guard on each call, executes the tool, then runs the output-injection guard. |
| `verifier` | LLM verdict AND deterministic consistency checks. Routes to `responder`, `increment_retry` or `failed`. |
| `responder` | LLM. Returns `{"outcome", "summary"}` grounded in tool results. |
| `output_guard` | Policy gate (it can override `approved` to `flagged_for_review`) and the PII / prompt-leak filter. |

The client and guardrail layer are injected through
`build_graph(client=..., guardrails=..., use_verifier=...)`. The same graph
runs against Claude, GPT, Llama or the mock.

## LLM backends (`src/agent/llm_router.py`)

| Key | Provider | Default model id | Env var |
|---|---|---|---|
| `claude-haiku` | Anthropic | `claude-haiku-4-5-20251001` | `ANTHROPIC_API_KEY` |
| `gpt-4o-mini` | OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `llama-3.1-8b` | Groq | `llama-3.1-8b-instant` | `GROQ_API_KEY` |
| `gpt-oss-20b` | Groq | `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| `gpt-4o-mini-github` | GitHub Models | `openai/gpt-4o-mini` | `GITHUB_MODELS_TOKEN` |
| `mock` | local | `mock-llm` | none |

All backends run at temperature 0, behind `RetryingClient` (exponential
backoff on API errors). Cost = input tokens × input price + output tokens ×
output price, using each provider's reported usage.

## Eval data flow

```
task_generator.py ──▶ data/synthetic_tasks/tasks.jsonl (40 tasks)
        │
harness.py ──▶ build_graph(client=get_client(model)) per backend
        │
scorers.py ──▶ data/eval_results/run_<ts>.{json,csv}, latest.json
        │
dashboard/app.py, CI gate (--fail-under)

adversarial_cases.py (40 + 10 benign) ──▶ guardrail_layer.py ──▶ redteam_latest.json
```
