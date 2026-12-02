"""Task generator, scorers, and harness — run offline with the mock backend."""

from src.eval.harness import run_eval
from src.eval.scorers import detect_hallucination, percentile, score_args
from src.generator.task_generator import generate_tasks


def test_generator_produces_40_labeled_tasks():
    tasks = generate_tasks()
    assert len(tasks) == 40
    assert len({t["task_id"] for t in tasks}) == 40
    outcomes = {t["expected_outcome"] for t in tasks}
    assert outcomes == {"approved", "flagged_for_review", "calendar_conflict", "needs_clarification"}
    assert generate_tasks() == tasks  # deterministic


def test_harness_runs_offline_and_scores_every_task():
    tasks = generate_tasks()
    result = run_eval(["mock"], tasks)
    s = result["summary"]["mock"]
    assert s["n_tasks"] == 40
    assert len(result["runs"]) == 40
    assert 0.0 <= s["task_success_rate"] <= 1.0
    assert s["task_success_rate"] >= 0.75  # CI regression floor for the reference agent
    assert s["total_cost_usd"] == 0.0     # mock is free


def test_missing_key_backends_are_skipped(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    result = run_eval(["claude-haiku", "gpt-4o-mini", "llama-3.1-8b"], generate_tasks()[:2])
    assert result["summary"] == {}
    assert result["config"]["skipped"] == ["claude-haiku", "gpt-4o-mini", "llama-3.1-8b"]


def test_hallucination_detector():
    state = {"final_answer": "Booked for $397.0 (limit $600).",
             "tool_results": [{"tool": "x", "args": {}, "success": True,
                               "output": {"price_usd": 397.0, "limit": 600.0}}]}
    assert detect_hallucination(state) is False
    state["final_answer"] = "Booked for $350."
    assert detect_hallucination(state) is True


def test_score_args_amount_tolerance():
    task = {"expected_args": {"policy_category": "hotel", "amount": 229.0}}
    state = {"tool_results": [{"tool": "check_travel_policy", "success": True,
                               "args": {"category": "hotel", "amount": 229}}]}
    assert score_args(task, state)


def test_cost_estimate():
    from src.agent.llm_router import estimate_cost
    assert estimate_cost("claude-haiku", 1_000_000, 0) == 1.00
    assert estimate_cost("mock", 10_000, 10_000) == 0.0


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([], 95) == 0.0
