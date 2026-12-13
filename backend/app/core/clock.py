"""The current date, in one place so tests and evaluations can fix it."""

from datetime import date, datetime, timezone


def today() -> date:
    return datetime.now(timezone.utc).date()
