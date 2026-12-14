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


def test_permanent_errors_are_not_retried():
    from src.agent.llm_client import BaseLLMClient
    from src.agent.llm_router import RetryingClient, is_transient

    class NotFound(Exception):
        status_code = 404

    class RateLimitError(Exception):
        status_code = 429

    assert not is_transient(NotFound())
    assert not is_transient(TypeError("unexpected keyword argument 'temperature'"))
    assert is_transient(RateLimitError())

    calls = []

    class Failing(BaseLLMClient):
        model, model_key = "x", "x"

        def complete(self, system, user):
            calls.append(1)
            raise NotFound("model_not_found")

    import pytest
    with pytest.raises(NotFound):
        RetryingClient(Failing(), base_delay=0).complete("s", "u")
    assert len(calls) == 1


def test_anthropic_client_omits_temperature_by_default(monkeypatch):
    from types import SimpleNamespace as NS

    from src.agent.llm_client import AnthropicLLMClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    client = AnthropicLLMClient()
    seen = {}

    def create(**kwargs):
        if "temperature" in kwargs:
            raise TypeError("Messages.create() got an unexpected keyword argument 'temperature'")
        seen.update(kwargs)
        return NS(content=[NS(type="text", text="ok")], usage=NS(input_tokens=5, output_tokens=1))

    client._client = NS(messages=NS(create=create))
    assert client.complete("s", "u").text == "ok"
    assert "temperature" not in seen

    client.temperature = 0.0  # explicitly set but unsupported: falls back without it
    assert client.complete("s", "u").text == "ok"
    assert client.temperature is None


def test_display_name_shows_overridden_model_id():
    from src.eval.harness import display_name

    assert display_name("llama-3.1-8b", "llama-3.1-8b-instant") == "Llama 3.1 8B (Groq)"
    assert display_name("llama-3.1-8b", "llama-3.3-70b-versatile") == "Llama: `llama-3.3-70b-versatile`"


def test_llama_can_be_routed_to_github_models(monkeypatch):
    import importlib

    import src.agent.llm_router as router

    monkeypatch.setenv("LLAMA_PROVIDER", "github")
    monkeypatch.setenv("GITHUB_MODELS_TOKEN", "dummy")
    monkeypatch.delenv("LLAMA_MODEL", raising=False)
    try:
        importlib.reload(router)
        spec = router.MODEL_REGISTRY["llama-3.1-8b"]
        assert (spec.provider, spec.env_var) == ("github", "GITHUB_MODELS_TOKEN")
        client = router.get_client("llama-3.1-8b").inner
        assert type(client).__name__ == "GitHubModelsLLMClient"
        assert client.model_key == "llama-3.1-8b"
    finally:
        monkeypatch.delenv("LLAMA_PROVIDER")
        importlib.reload(router)
    assert router.MODEL_REGISTRY["llama-3.1-8b"].provider == "groq"


def test_github_llama_display_name():
    from src.eval.harness import display_name

    assert display_name("llama-3.1-8b", "meta/Meta-Llama-3.1-8B-Instruct") == "Llama 3.1 8B (GitHub Models)"


def test_results_with_non_ascii_text_are_written_as_utf8(tmp_path, monkeypatch):
    """Regression: Windows' default cp1252 encoding crashed on a '→' in an answer."""
    import locale

    from src.eval.harness import write_results

    monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")
    result = run_eval(["mock"], generate_tasks()[:1])
    result["runs"][0]["final_answer"] = "Booked JFK → SFO for $397"
    write_results(result, tmp_path)
    csv_text = next(tmp_path.glob("run_*.csv")).read_text(encoding="utf-8")
    assert "JFK → SFO" in csv_text


def test_policy_text_task_amounts_and_overage_count_as_grounded():
    from src.eval.scorers import ungrounded_amounts

    state = {
        "task": "Expense a client dinner for $96.",
        "final_answer": ("$96 is $21 over the $75 meal per-diem; meals over $40 need "
                         "itemized receipts. Flagged for review."),
        "tool_results": [{"tool": "check_travel_policy", "success": True,
                          "args": {"category": "meals", "amount": 96.0},
                          "output": {"category": "meals", "amount": 96.0, "limit": 75.0,
                                     "within_policy": False,
                                     "policy_excerpt": "## Meals\nDaily meal per-diem is **$75 USD**, "
                                                       "itemized receipts required for any single meal over $40 USD."}}],
    }
    assert ungrounded_amounts(state) == []
    state["final_answer"] = "Approved for $120."
    assert ungrounded_amounts(state) == [120.0]


def test_update_readme_refuses_runs_with_crashes(tmp_path, monkeypatch, capsys):
    import src.eval.harness as h

    readme = tmp_path / "README.md"
    readme.write_text(f"{h.README_START}\npending\n{h.README_END}\n")
    monkeypatch.setattr(h, "README", readme)

    real_run_eval = h.run_eval

    def run_eval_with_crash(*a, **k):
        result = real_run_eval(*a, **k)
        result["runs"][0].update(outcome=None, error="PermissionDeniedError: 403")
        return result

    monkeypatch.setattr(h, "run_eval", run_eval_with_crash)
    args = ["--models", "mock", "--limit", "2", "--update-readme", "--out-dir", str(tmp_path)]
    assert h.main(args) == 0
    assert "pending" in readme.read_text()
    assert "NOT updating" in capsys.readouterr().err

    assert h.main(args + ["--allow-crashes"]) == 0
    assert "pending" not in readme.read_text()


def test_non_json_api_response_gives_a_readable_error():
    from types import SimpleNamespace as NS

    import pytest

    from src.agent.llm_router import _OpenAICompatibleClient

    sdk = NS(base_url="https://models.github.ai/inference/",
             chat=NS(completions=NS(create=lambda **k: "<html>Access denied</html>")))
    client = _OpenAICompatibleClient(sdk, "meta/x", "llama-3.1-8b")
    with pytest.raises(RuntimeError, match="non-JSON response.*Access denied"):
        client.complete("s", "u")


def test_check_backends_masks_keys_and_reports(monkeypatch, capsys):
    from src.eval import check_backends as cb

    assert "[key hidden]" in cb._clean("bad key gsk_ABCdef123456 and sk-ant-usr-xyz")
    assert "gsk_" not in cb._clean("gsk_ABCdef123456")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert cb.main(["claude-haiku"]) == 1
    assert "SKIPPED" in capsys.readouterr().out
    assert cb.main(["mock"]) == 0


def test_llama_custom_provider(monkeypatch):
    import importlib

    import src.agent.llm_router as router

    monkeypatch.setenv("LLAMA_PROVIDER", "custom")
    monkeypatch.setenv("LLAMA_BASE_URL", "https://api.example-llm.test/v1")
    monkeypatch.setenv("LLAMA_API_KEY", "dummy")
    monkeypatch.setenv("LLAMA_MODEL", "llama3.1-8b")
    try:
        importlib.reload(router)
        spec = router.MODEL_REGISTRY["llama-3.1-8b"]
        assert (spec.provider, spec.env_var, spec.model_id) == ("custom", "LLAMA_API_KEY", "llama3.1-8b")
        client = router.get_client("llama-3.1-8b").inner
        assert "api.example-llm.test" in str(client._client.base_url)
        assert client.model_key == "llama-3.1-8b"
    finally:
        for var in ("LLAMA_PROVIDER", "LLAMA_BASE_URL", "LLAMA_API_KEY", "LLAMA_MODEL"):
            monkeypatch.delenv(var)
        importlib.reload(router)


def test_local_llama_needs_no_key_and_costs_nothing(monkeypatch):
    import importlib

    import src.agent.llm_router as router
    from src.eval.harness import display_name

    monkeypatch.setenv("LLAMA_PROVIDER", "custom")
    monkeypatch.setenv("LLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLAMA_MODEL", "llama3.1:8b")
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    try:
        importlib.reload(router)
        spec = router.MODEL_REGISTRY["llama-3.1-8b"]
        assert spec.env_var is None and router.is_available("llama-3.1-8b")
        assert router.estimate_cost("llama-3.1-8b", 10_000, 10_000) == 0.0
        client = router.get_client("llama-3.1-8b").inner
        assert "localhost:11434" in str(client._client.base_url)
    finally:
        for var in ("LLAMA_PROVIDER", "LLAMA_BASE_URL", "LLAMA_MODEL"):
            monkeypatch.delenv(var)
        importlib.reload(router)
    assert display_name("llama-3.1-8b", "llama3.1:8b", local=True) == "Llama: `llama3.1:8b` (local, Ollama)"
