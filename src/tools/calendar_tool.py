"""
Mocked calendar tool (Week 1).

Stands in for a real calendar API (e.g., Google Calendar / Outlook Graph).
Swapping this for a live API only requires changing `check_calendar_availability`
below — the node/graph code is unaware of the difference.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

# Deterministic mock "calendar" so eval runs (Week 4) are reproducible.
_BUSY_DATES = {"2026-10-12", "2026-10-13", "2026-10-20"}


def check_calendar_availability(date: str) -> dict[str, Any]:
    """
    Check whether `date` (YYYY-MM-DD) is free on the user's calendar.

    Returns:
        {"date": ..., "available": bool, "conflicting_event": str | None}
    """
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return {"date": date, "available": False, "error": "invalid_date_format"}

    if date in _BUSY_DATES:
        return {"date": date, "available": False, "conflicting_event": "Team offsite"}
    return {"date": date, "available": True, "conflicting_event": None}


TOOL_SCHEMA = {
    "name": "check_calendar_availability",
    "description": "Check if a given date is free on the user's calendar before booking travel.",
    "input_schema": {
        "type": "object",
        "properties": {"date": {"type": "string", "description": "Date in YYYY-MM-DD format"}},
        "required": ["date"],
    },
}
