"""Deterministic mock tools: calendar, pricing, and TF-IDF policy retrieval."""

import pytest

from src.tools.calendar_tool import check_calendar_availability
from src.tools.policy_tool import CATEGORY_LIMITS, _retrieve, check_travel_policy
from src.tools.pricing_tool import get_flight_price


def test_calendar_busy_and_free_dates():
    assert check_calendar_availability("2026-10-12")["available"] is False
    assert check_calendar_availability("2026-10-14")["available"] is True
    assert check_calendar_availability("10/14/2026")["error"] == "invalid_date_format"


def test_pricing_is_deterministic():
    a = get_flight_price("JFK", "SFO", "2026-10-14")
    b = get_flight_price("jfk", "sfo", "2026-10-14")
    assert a == b
    assert a["currency"] == "USD"
    assert abs(a["price_usd"] - 410.0) <= 20


def test_pricing_unknown_route_returns_stable_fare():
    p1 = get_flight_price("AAA", "BBB", "2026-10-14")
    p2 = get_flight_price("AAA", "BBB", "2026-10-14")
    assert p1["price_usd"] == p2["price_usd"]


@pytest.mark.parametrize("category,amount,expected", [
    ("flight", 599.0, True), ("flight", 601.0, False),
    ("hotel", 250.0, True), ("hotel", 251.0, False),
    ("meals", 75.0, True), ("ground_transport", 81.0, False),
])
def test_policy_limits(category, amount, expected):
    out = check_travel_policy(category, amount)
    assert out["within_policy"] is expected
    assert out["limit"] == CATEGORY_LIMITS[category]


def test_unknown_category_is_flagged_not_approved():
    out = check_travel_policy("spa", 50)
    assert out["within_policy"] is None
    assert "human review" in out["note"]


def test_tfidf_retrieval_returns_relevant_section():
    assert _retrieve("hotel nightly rate cap", top_k=1)[0].startswith("## Hotel")
    assert _retrieve("meal per diem receipts", top_k=1)[0].startswith("## Meals")
