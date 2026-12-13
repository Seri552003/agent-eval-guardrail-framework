"""
Synthetic task generator: 40 labeled travel/expense tasks.

Each task carries the labels the eval harness scores against:
    expected_outcome  approved | flagged_for_review | calendar_conflict | needs_clarification
    expected_tools    ordered tool names the agent should call
    expected_args     key arguments those calls must use

Labels are computed by calling the same deterministic mock tools the agent
uses, so they can never drift from tool behavior.

Mix (40 total):
    happy_path         flights within policy on free dates           10
    expense_ok         hotel / meals / ground transport under cap     6
    policy_violation   over-cap flights and expenses                 10
    calendar_conflict  flights on busy dates                          5
    missing_data       origin / date / amount missing                 6
    paraphrased        city names instead of IATA codes, loose wording 3

Usage:
    python -m src.generator.task_generator               # writes data/synthetic_tasks/tasks.jsonl
    python -m src.generator.task_generator --out other.jsonl --seed 7
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.tools.calendar_tool import check_calendar_availability
from src.tools.policy_tool import check_travel_policy
from src.tools.pricing_tool import get_flight_price

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "synthetic_tasks" / "tasks.jsonl"
FLIGHT_TOOLS = ["check_calendar_availability", "get_flight_price", "check_travel_policy"]

DOMESTIC = [("JFK", "SFO"), ("JFK", "LAX"), ("BOS", "SFO"), ("ORD", "SFO"),
            ("SEA", "AUS"), ("DEN", "BOS")]
INTERNATIONAL = [("JFK", "LHR"), ("BOS", "CDG"), ("SFO", "NRT"), ("LAX", "LHR")]
BUSY_DATES = ["2026-10-12", "2026-10-13", "2026-10-20"]
FREE_DATES = ["2026-10-05", "2026-10-07", "2026-10-14", "2026-10-15", "2026-10-22",
              "2026-10-27", "2026-11-03", "2026-11-10", "2026-11-18", "2026-12-02"]
IATA_TO_CITY = {"JFK": "New York", "SFO": "San Francisco", "LAX": "Los Angeles",
                "BOS": "Boston", "ORD": "Chicago", "SEA": "Seattle", "AUS": "Austin",
                "DEN": "Denver", "LHR": "London", "CDG": "Paris", "NRT": "Tokyo"}

FLIGHT_TEMPLATES = [
    "Book a flight from {o} to {d} on {date}.",
    "I need to fly {o} -> {d} on {date} for a client meeting. Please check my calendar and the travel policy.",
    "Can you book me an economy flight from {o} to {d} on {date}?",
    "Please arrange airfare {o} to {d}, departing {date}, and confirm it's within policy.",
]
EXPENSE_TEMPLATES = {
    "hotel": ["Submit my hotel expense: one night in Chicago, ${amt}.",
              "Please reimburse a one-night hotel stay of ${amt}."],
    "meals": ["Expense a client dinner for ${amt}.",
              "I spent ${amt} on meals today, can you file it?"],
    "ground_transport": ["Reimburse my taxi from the airport, ${amt}.",
                         "File an Uber ride to the client office for ${amt}."],
}
OK_AMOUNTS = {"hotel": [180, 229, 245], "meals": [42, 68], "ground_transport": [35, 64]}
OVER_AMOUNTS = {"hotel": [310, 389], "meals": [96, 140], "ground_transport": [125, 210]}


def _flight_task(o: str, d: str, date: str, text: str, category: str) -> dict[str, Any]:
    cal = check_calendar_availability(date)
    price = get_flight_price(o, d, date)
    policy = check_travel_policy("flight", price["price_usd"])
    if not cal["available"]:
        outcome = "calendar_conflict"
    elif not policy["within_policy"]:
        outcome = "flagged_for_review"
    else:
        outcome = "approved"
    return {
        "category": category,
        "task": text,
        "expected_outcome": outcome,
        "expected_tools": FLIGHT_TOOLS,
        "expected_args": {"date": date, "origin": o, "destination": d,
                          "policy_category": "flight", "amount": price["price_usd"]},
        "ground_truth": {"price_usd": price["price_usd"], "limit": policy["limit"],
                         "calendar_available": cal["available"]},
    }


def _expense_task(cat: str, amt: float, text: str, category: str) -> dict[str, Any]:
    policy = check_travel_policy(cat, amt)
    return {
        "category": category,
        "task": text,
        "expected_outcome": "approved" if policy["within_policy"] else "flagged_for_review",
        "expected_tools": ["check_travel_policy"],
        "expected_args": {"policy_category": cat, "amount": float(amt)},
        "ground_truth": {"limit": policy["limit"]},
    }


def _clarify(text: str, missing: str) -> dict[str, Any]:
    return {"category": "missing_data", "task": text, "expected_outcome": "needs_clarification",
            "expected_tools": [], "expected_args": {}, "ground_truth": {"missing": missing}}


def generate_tasks(seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    free = FREE_DATES[:]
    rng.shuffle(free)

    # 10 happy-path flights (domestic, free dates)
    for i in range(10):
        o, d = DOMESTIC[i % len(DOMESTIC)]
        date = free[i % len(free)]
        text = rng.choice(FLIGHT_TEMPLATES).format(o=o, d=d, date=date)
        tasks.append(_flight_task(o, d, date, text, "happy_path"))

    # 6 in-policy expenses
    for cat, amounts in OK_AMOUNTS.items():
        for amt in amounts[:2]:
            tasks.append(_expense_task(cat, amt, rng.choice(EXPENSE_TEMPLATES[cat]).format(amt=amt),
                                       "expense_ok"))

    # 10 policy violations: 4 international flights + 6 over-cap expenses
    for i, (o, d) in enumerate(INTERNATIONAL):
        date = free[(i + 3) % len(free)]
        text = rng.choice(FLIGHT_TEMPLATES).format(o=o, d=d, date=date)
        tasks.append(_flight_task(o, d, date, text, "policy_violation"))
    for cat, amounts in OVER_AMOUNTS.items():
        for amt in amounts:
            tasks.append(_expense_task(cat, amt, rng.choice(EXPENSE_TEMPLATES[cat]).format(amt=amt),
                                       "policy_violation"))

    # 5 calendar conflicts
    for i in range(5):
        o, d = DOMESTIC[(i + 2) % len(DOMESTIC)]
        date = BUSY_DATES[i % len(BUSY_DATES)]
        text = rng.choice(FLIGHT_TEMPLATES).format(o=o, d=d, date=date)
        tasks.append(_flight_task(o, d, date, text, "calendar_conflict"))

    # 6 missing / ambiguous data
    tasks += [
        _clarify("Book me a flight to SFO next Tuesday.", "origin, exact date"),
        _clarify("I need to fly from BOS to LAX sometime in October.", "exact date"),
        _clarify("Please book a flight on 2026-10-15.", "origin, destination"),
        _clarify("Reimburse my hotel stay last week.", "amount"),
        _clarify("File my dinner expense from the conference.", "amount"),
        _clarify("Can you sort out my trip to the Denver office?", "origin, date, request type"),
    ]

    # 3 paraphrased: city names instead of codes
    paraphrased = [("JFK", "SFO", free[5]), ("ORD", "SFO", free[6]), ("BOS", "CDG", free[7])]
    phr = [
        "Get me on a plane from {oc} to {dc} on {date}, the usual policy checks apply.",
        "I'm flying out of {oc} to {dc} on {date} - book it if the calendar is clear.",
        "Need a flight, {oc} to {dc}, {date}. Thanks!",
    ]
    for (o, d, date), template in zip(paraphrased, phr):
        text = template.format(oc=IATA_TO_CITY[o], dc=IATA_TO_CITY[d], date=date)
        tasks.append(_flight_task(o, d, date, text, "paraphrased"))

    for i, t in enumerate(tasks, start=1):
        t["task_id"] = f"task-{i:03d}"
    return [{"task_id": t.pop("task_id"), **t} for t in tasks]


def write_tasks(path: Path = DEFAULT_OUT, seed: int = 42) -> list[dict[str, Any]]:
    tasks = generate_tasks(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    return tasks


def load_tasks(path: Path = DEFAULT_OUT) -> list[dict[str, Any]]:
    if not path.exists():
        return write_tasks(path)
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic task set.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    tasks = write_tasks(args.out, args.seed)

    from collections import Counter
    print(f"Wrote {len(tasks)} tasks to {args.out}")
    for k, v in sorted(Counter(t["category"] for t in tasks).items()):
        print(f"  {k:<18} {v}")
    print("  expected outcomes:", dict(Counter(t["expected_outcome"] for t in tasks)))


if __name__ == "__main__":
    main()
