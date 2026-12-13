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


def test_update_readme_replaces_only_marked_block(tmp_path):
    from src.eval.harness import README_END, README_START, update_readme

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nold table\n{README_END}\noutro\n")
    result = run_eval(["mock"], generate_tasks()[:4])
    assert update_readme(result, readme)
    text = readme.read_text()
    assert "old table" not in text
    assert "| Mock (offline) | 100.0% (4/4)" in text
    assert text.startswith("intro\n") and text.endswith("outro\n")


def test_update_readme_without_markers_is_a_no_op(tmp_path):
    from src.eval.harness import update_readme

    readme = tmp_path / "README.md"
    readme.write_text("no markers here\n")
    assert not update_readme(run_eval(["mock"], generate_tasks()[:1]), readme)
    assert readme.read_text() == "no markers here\n"


def test_card_free_gpt_backends_are_registered(monkeypatch):
    from src.agent.llm_router import CARD_FREE_BACKENDS, MODEL_REGISTRY, get_client

    assert MODEL_REGISTRY["gpt-oss-20b"].env_var == "GROQ_API_KEY"
    assert MODEL_REGISTRY["gpt-4o-mini-github"].env_var == "GITHUB_MODELS_TOKEN"
    assert set(CARD_FREE_BACKENDS) <= set(MODEL_REGISTRY)

    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setenv("GITHUB_MODELS_TOKEN", "dummy")
    oss = get_client("gpt-oss-20b").inner
    assert oss.model_key == "gpt-oss-20b"
    assert oss.extra_params == {"reasoning_effort": "low"}
    gh = get_client("gpt-4o-mini-github").inner
    assert "models.github.ai" in str(gh._client.base_url)


def test_openai_compatible_client_passes_extra_params_and_reads_usage():
    from types import SimpleNamespace as NS

    from src.agent.llm_router import _OpenAICompatibleClient

    seen = {}

    class FakeCompletions:
        @staticmethod
        def create(**kwargs):
            seen.update(kwargs)
            return NS(choices=[NS(message=NS(content='{"passed": true}'))],
                      usage=NS(prompt_tokens=120, completion_tokens=7))

    sdk = NS(chat=NS(completions=FakeCompletions))
    client = _OpenAICompatibleClient(sdk, "openai/gpt-oss-20b", "gpt-oss-20b",
                                     extra_params={"reasoning_effort": "low"})
    resp = client.complete("sys", "user")
    assert seen["reasoning_effort"] == "low"
    assert (resp.input_tokens, resp.output_tokens) == (120, 7)


def test_crashed_runs_are_reported(capsys):
    from src.eval.harness import _report_crashes

    rows = [{"outcome": None, "error": "AuthenticationError: invalid x-api-key"},
            {"outcome": None, "error": "AuthenticationError: invalid x-api-key"}]
    _report_crashes("claude-haiku", rows)
    err = capsys.readouterr().err
    assert "2/2 runs crashed" in err and "invalid x-api-key" in err
    assert "check its API key" in err
