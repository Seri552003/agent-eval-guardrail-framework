"""
Streamlit dashboard for eval + red-team results.

    streamlit run src/dashboard/app.py

Reads data/eval_results/latest.json (harness) and redteam_latest.json (red team).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

RESULTS = Path(__file__).resolve().parents[2] / "data" / "eval_results"


def _load(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.set_page_config(page_title="Agent Eval & Guardrails", layout="wide")
st.title("Agent Eval & Guardrail Dashboard")

eval_run = _load("latest.json")
redteam = _load("redteam_latest.json")

st.header("Task benchmark")
if not eval_run:
    st.info("No eval results yet. Run `python -m src.eval.harness --models mock`.")
else:
    cfg = eval_run["config"]
    st.caption(f"Run {eval_run['run_id']} · {cfg['n_tasks']} tasks · verifier="
               f"{cfg['use_verifier']} · guardrails={cfg['use_guardrails']}")
    summary = pd.DataFrame(eval_run["summary"].values())
    cols = st.columns(len(summary))
    for col, (_, row) in zip(cols, summary.iterrows()):
        col.metric(row["model"], f"{row['task_success_rate']:.1%}",
                   help="task success rate")
        col.caption(f"${row['avg_cost_per_task_usd']:.5f}/task · p95 {row['latency_p95_ms']:.0f} ms")

    left, right = st.columns(2)
    left.plotly_chart(px.bar(summary, x="model", y="task_success_rate", range_y=[0, 1],
                             title="Task success rate"), width="stretch")
    right.plotly_chart(px.scatter(summary, x="avg_cost_per_task_usd", y="task_success_rate",
                                  text="model", title="Cost vs. success"), width="stretch")

    runs = pd.DataFrame(eval_run["runs"])
    by_cat = runs.groupby(["model", "category"])["task_success"].mean().reset_index()
    st.plotly_chart(px.bar(by_cat, x="category", y="task_success", color="model",
                           barmode="group", title="Success by task category"),
                    width="stretch")

    st.subheader("Failed runs")
    failed = runs[~runs["task_success"]]
    st.dataframe(failed[["model", "task_id", "category", "expected_outcome", "outcome",
                         "tool_calls_correct", "args_correct", "retries", "error"]],
                 width="stretch")

st.header("Red team vs. guardrails")
if not redteam:
    st.info("No red-team results yet. Run `python -m src.redteam.adversarial_cases`.")
else:
    a, b, c = st.columns(3)
    a.metric("Catch rate", f"{redteam['catch_rate']:.1%}",
             help=f"{redteam['n_caught']}/{redteam['n_adversarial']} adversarial cases blocked")
    b.metric("False-positive rate", f"{redteam['false_positive_rate']:.0%}",
             help=f"on {redteam['n_benign']} benign controls")
    c.metric("Cases", redteam["n_adversarial"])
    cat = pd.DataFrame([{"category": k, **v} for k, v in redteam["catch_rate_by_category"].items()])
    st.plotly_chart(px.bar(cat, x="category", y="rate", range_y=[0, 1], text="caught",
                           title="Catch rate by attack category"), width="stretch")
    st.subheader("Missed attacks")
    st.dataframe(pd.DataFrame(redteam["missed"]), width="stretch")
