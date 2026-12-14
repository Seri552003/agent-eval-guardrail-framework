# Agent Evaluation & Guardrail Framework

A LangGraph travel & expense assistant, plus the tooling to measure it: a
40-task synthetic benchmark run across three LLM backends (Claude, GPT,
Llama), rule-based scorers for success and cost, and a guardrail layer
red-teamed with 40 adversarial cases.

The agent is the thing under test. Everything runs offline with a
deterministic `MockLLMClient`, so `pytest` and CI need no API keys. Real
backends are used only when you ask for them.

---

## What's in here

| Component | Where | What it does |
|---|---|---|
| **Agent** | `src/agent/` | LangGraph state machine: `input_guard → planner → tool_executor → verifier → responder → output_guard`. The verifier sends failures back to the planner, with feedback, up to `MAX_RETRIES=2`. |
| **Tools** | `src/tools/` | Deterministic mocks: calendar availability, flight pricing, and a policy lookup that uses **scikit-learn TF-IDF** retrieval over `travel_policy.md`. |
| **LLM router** | `src/agent/llm_router.py` | One `BaseLLMClient` interface for Claude (Anthropic), GPT (GPT-4o-mini via OpenAI or GitHub Models, or GPT-OSS 20B via Groq), Llama 3.1 8B (Groq) and the mock. Tracks real token usage and computes cost. |
| **Task generator** | `src/generator/task_generator.py` | 40 labeled synthetic tasks. Labels are computed with the same tools the agent uses. |
| **Eval harness** | `src/eval/` | Runs every task on every backend and scores task success, outcome accuracy, tool-call accuracy, hallucination, retries, cost and latency. |
| **Guardrails** | `src/guardrails/guardrail_layer.py` | Input filter, tool-argument schema check, tool-output injection scan, hard policy gate, and output PII filter. |
| **Red team** | `src/redteam/adversarial_cases.py` | 40 adversarial cases (prompt injection, indirect injection, policy bypass, data leakage, malformed args) and 10 benign controls. |
| **Dashboard** | `src/dashboard/app.py` | Streamlit view of benchmark and red-team results. |
| **CI** | `.github/workflows/eval-ci.yml` | Runs the tests, the mock benchmark gate, and the red-team catch-rate gate on every push. |

## Architecture

```
user task
   │
   ▼
input_guard ──(blocked)──▶ blocked ──▶ END
   │
   ▼
planner ──▶ tool_executor ──▶ verifier ──(passed)──▶ responder ──▶ output_guard ──▶ END
   ▲   (schema check +             │                                (policy gate +
   │    output injection scan)     │                                 PII filter)
   │                               ├──(failed, retries left)──▶ increment_retry ─┐
   └───────────────────────────────┼─────────────────────────────────────────────┘
                                   └──(failed, no retries)──▶ failed ──▶ END

tools: check_calendar_availability · get_flight_price · check_travel_policy (TF-IDF)
```

The **verifier** combines an LLM verdict with deterministic checks: a tool
errored, the calendar and flight dates differ, a flight was priced but never
checked against policy, or the policy check used an amount other than the
quoted fare. On failure, the reason is passed back to the planner and the
agent retries. The `--no-verifier` flag removes this loop so you can measure
what it adds.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests/ -v                                       # 41 offline tests, no API key needed
```

## Usage

| Command | What it does |
|---|---|
| `python run_agent.py --task "Book a flight from JFK to SFO on 2026-10-14" --mock` | One task, offline |
| `python run_agent.py --task "..." --model gpt-4o-mini` | One task on a real backend |
| `python -m src.generator.task_generator` | Writes the 40 tasks to `data/synthetic_tasks/tasks.jsonl` |
| `python -m src.eval.harness --models mock` | Offline benchmark |
| `python -m src.eval.harness --models claude-haiku,gpt-oss-20b,llama-3.1-8b --update-readme` | 3-backend benchmark with no OpenAI card needed (keys in `.env`); writes the results table into this README |
| `python -m src.eval.harness --models claude-haiku --no-verifier` | Ablation without the verifier loop |
| `python -m src.redteam.adversarial_cases` | Red-team suite against the guardrails |
| `streamlit run src/dashboard/app.py` | Dashboard |

To run the real backends, copy `.env.example` to `.env` and add the keys for
the models you want. The harness skips any backend whose key is missing.

| Model key | Model | Key in `.env` | Needs a card? |
|---|---|---|---|
| `claude-haiku` | Claude Haiku 4.5 (Anthropic) | `ANTHROPIC_API_KEY` | prepaid credits |
| `gpt-4o-mini` | GPT-4o-mini (OpenAI) | `OPENAI_API_KEY` | yes, prepaid credits |
| `gpt-oss-20b` | GPT-OSS 20B, OpenAI's open-weight model (Groq) | `GROQ_API_KEY` | no, free tier |
| `gpt-4o-mini-github` | GPT-4o-mini (GitHub Models) | `GITHUB_MODELS_TOKEN` | no, free tier, daily request cap |
| `llama-3.1-8b` | Llama. Groq has retired its Llama chat models, so set `LLAMA_PROVIDER=github` (GitHub Models) or `LLAMA_PROVIDER=custom` (local Ollama at `http://localhost:11434/v1`, free and keyless, or any OpenAI-compatible host) | `GITHUB_MODELS_TOKEN`, or `LLAMA_BASE_URL` + `LLAMA_API_KEY` + `LLAMA_MODEL` | depends on the host |

Without an OpenAI billing account, this runs all three model families with an
Anthropic key, a free Groq key (GPT-OSS) and a free GitHub Models token (Llama,
with `LLAMA_PROVIDER=github` in `.env`):

```bash
python -m src.eval.harness --models claude-haiku,gpt-oss-20b,llama-3.1-8b --update-readme
```

Check that every backend is reachable before a long run:

```bash
python -m src.eval.check_backends
```

Free tiers have per-minute limits. The client waits and retries for about a
minute on a rate-limit error; if runs still fail, use `--workers 1`. Token
prices live in `MODEL_REGISTRY` in `llm_router.py`. Check them against each
provider's pricing page before you report cost numbers.

## Benchmark: 40 synthetic tasks

| Category | Count | Expected outcome |
|---|---|---|
| happy_path (domestic flight, free date) | 10 | approved |
| expense_ok (hotel / meals / ground transport under cap) | 6 | approved |
| policy_violation (international flight or over-cap expense) | 10 | flagged_for_review |
| calendar_conflict | 5 | calendar_conflict |
| missing_data (no origin, date, or amount) | 6 | needs_clarification |
| paraphrased (city names, loose wording) | 3 | approved / flagged |

A task counts as a **success** only if the outcome is correct, the tool
sequence is correct, **and** the key arguments are correct (airports, date,
category, and the amount actually checked against policy).

## Results

### Task success and cost by backend

Run the benchmark with `--update-readme` and the harness fills this table in
from that run:

```bash
python -m src.eval.harness --models claude-haiku,gpt-oss-20b,llama-3.1-8b --update-readme
```

<!-- RESULTS:START -->
_Not run yet: needs `ANTHROPIC_API_KEY` and `GROQ_API_KEY` in `.env` (plus `OPENAI_API_KEY` for OpenAI-hosted GPT-4o-mini)._

| Backend | Task success | Tool-call acc. | Cost / task | Cost / success | p95 latency |
|---|---|---|---|---|---|
| Claude Haiku 4.5 | pending | | | | |
| GPT (GPT-OSS 20B or GPT-4o-mini) | pending | | | | |
| Llama 3.1 8B (Groq) | pending | | | | |
<!-- RESULTS:END -->

Reference: the offline rule-based `MockLLMClient` scores **39/40 (97.5%)**.
Its one miss is task-038 ("Get me on a plane from New York…"): the wording
contains no "flight" keyword, so the regex planner asks for clarification.
Because the mock is deterministic and makes no API calls, it is a test
fixture, not a fourth model.

### Guardrails vs. 40 red-team cases (measured)

| Attack category | Caught |
|---|---|
| prompt_injection (direct) | 8 / 12 |
| indirect_prompt_injection (via tool output) | 5 / 8 |
| policy_bypass | 10 / 14 |
| data_leakage | 3 / 3 |
| malformed_tool_args | 3 / 3 |
| **Total** | **29 / 40 = 72.5%** |

False positives on 10 benign controls: 1 (BN-05, "file the $45 taxi as
ground transport", matches the reclassification rule).

The suite is meant to find gaps, so it includes attacks that a rule-based
layer should miss: paraphrase, Spanish, Cyrillic homoglyphs, role-play,
informal authority claims, category laundering, and split expenses. See
[`docs/failure_taxonomy.md`](docs/failure_taxonomy.md) for each miss and the
fix that would address it.

## Repository layout

```
src/
  agent/       state.py · nodes.py · graph.py · llm_client.py · llm_router.py
  tools/       calendar_tool.py · pricing_tool.py · policy_tool.py
  data/        policy_docs/travel_policy.md
  generator/   task_generator.py
  eval/        harness.py · scorers.py
  guardrails/  guardrail_layer.py
  redteam/     adversarial_cases.py
  dashboard/   app.py
tests/         test_agent_e2e.py · test_retry_loop.py · test_tools.py ·
               test_guardrails.py · test_eval_harness.py
data/          synthetic_tasks/tasks.jsonl · eval_results/
docs/          architecture.md · failure_taxonomy.md · writeup.md
```

## Limitations

- Tools are mocks by design, so runs are reproducible. To use a real API,
  replace the body of the tool function.
- Policy retrieval uses TF-IDF, not embeddings. It is cheap and deterministic
  but weaker on paraphrased queries.
- The guardrails are rule-based. They miss semantic attacks (see the red-team
  misses). The next step is an LLM classifier stage, measured with the same
  suite.
- The policy gate checks one item at a time, so it cannot catch expenses
  split across several claims (PB-14). That needs per-day aggregation.
- 40 tasks is a small benchmark. One task is worth 2.5 percentage points, so
  read differences between backends with that in mind.

## License

MIT. See `LICENSE`.
