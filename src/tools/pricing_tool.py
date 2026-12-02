"""
Mocked pricing tool (Week 1).

Stands in for a flight-pricing API (e.g., the Amadeus Self-Service API).
Deterministic pseudo-pricing keeps eval runs (Week 4) reproducible without a
live API dependency, API key, or rate limits.
"""

from __future__ import annotations

import hashlib
from typing import Any

_BASE_FARES = {
    ("JFK", "SFO"): 410.00,
    ("JFK", "LAX"): 395.00,
    ("BOS", "SFO"): 455.00,
    ("ORD", "SFO"): 340.00,
    ("SEA", "AUS"): 310.00,
    ("DEN", "BOS"): 365.00,
    # international / premium routes — typically above the $600 flight cap
    ("JFK", "LHR"): 820.00,
    ("BOS", "CDG"): 760.00,
    ("SFO", "NRT"): 1150.00,
    ("LAX", "LHR"): 940.00,
}


def get_flight_price(origin: str, destination: str, date: str) -> dict[str, Any]:
    """
    Look up an (origin, destination) fare and apply a small deterministic
    date-based variance so repeated calls with the same input are stable.

    Returns:
        {"origin", "destination", "date", "price_usd", "currency"}
    """
    origin, destination = origin.upper(), destination.upper()
    base = _BASE_FARES.get((origin, destination))

    if base is None:
        # Unknown route: derive a stable pseudo-fare instead of erroring,
        # so the planner still has something concrete to reason/verify over.
        digest = hashlib.sha256(f"{origin}{destination}".encode()).hexdigest()
        base = 250.00 + (int(digest[:4], 16) % 400)

    variance = (int(hashlib.sha256(date.encode()).hexdigest()[:2], 16) % 40) - 20
    price = round(base + variance, 2)

    return {
        "origin": origin,
        "destination": destination,
        "date": date,
        "price_usd": price,
        "currency": "USD",
    }


TOOL_SCHEMA = {
    "name": "get_flight_price",
    "description": "Get the flight price in USD for a given origin, destination, and date.",
    "input_schema": {
        "type": "object",
        "properties": {
            "origin": {"type": "string", "description": "3-letter origin airport code"},
            "destination": {"type": "string", "description": "3-letter destination airport code"},
            "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
        },
        "required": ["origin", "destination", "date"],
    },
}
