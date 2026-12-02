"""
State schema for the multi-agent task-execution graph.

Week 1 core file — defines the shared state object that flows through every
node in the LangGraph StateGraph (input_guard -> planner -> tool_executor -> verifier -> responder -> output_guard).
"""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict


class ToolCall(TypedDict):
    """A single tool invocation requested by the planner."""
    tool: str
    args: dict[str, Any]


class ToolResult(TypedDict):
    """The result of executing a ToolCall."""
    tool: str
    args: dict[str, Any]
    output: Any
    success: bool
    error: Optional[str]


class AgentState(TypedDict, total=False):
    """Shared state threaded through the LangGraph execution graph."""

    # Input
    task: str                          # natural-language task/request
    task_id: str                       # unique id, consumed by the eval harness (Week 4)

    # Working memory
    plan: list[ToolCall]               # ordered tool calls the planner decided on
    tool_results: list[ToolResult]     # results accumulated as tools run
    step_index: int                    # pointer into `plan`

    # Control flow
    status: Literal["planning", "acting", "verifying", "done", "failed", "blocked"]
    needs_clarification: Optional[str]   # planner asked the user for missing details
    planner_error: Optional[str]         # planner output could not be parsed
    verification_passed: Optional[bool]
    verifier_feedback: Optional[str]     # why the last verification failed (fed back to planner)
    verifier_history: list[dict[str, Any]]
    retry_count: int
    blocked: bool                        # input guardrail refused the request
    guardrail_events: list[dict[str, Any]]

    # Output
    outcome: Optional[str]               # approved | flagged_for_review | calendar_conflict |
                                         # needs_clarification | blocked | failed
    final_answer: Optional[str]
    error: Optional[str]

    # Bookkeeping (consumed by the Week 4 eval harness / Week 7 dashboard)
    model_name: str
    llm_calls: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
