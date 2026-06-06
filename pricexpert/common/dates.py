"""Date and date-range value types.

PriceXpert reasons about nightly prices over inclusive ranges of calendar dates.
``Date`` standardizes on Python's stdlib :class:`datetime.date`, and
``DateRange`` is a validated, iterable inclusive range used throughout the
pricing, forecasting, and sync APIs.

The platform constrains pricing/forecast ranges to between 1 and 365 dates
(Requirements 1.1, 1.7, 5.1, 5.5). ``DateRange`` enforces ``end >= start`` on
construction and exposes helpers (``length``, ``dates()``, ``bounded_by``) so
callers can apply the 1..365 policy consistently.
"""

from __future__ import annotations

import datetime as _datetime
from dataclasses import dataclass
from typing import Iterator, Union

# Re-export the stdlib date type under the design's name.
Date = _datetime.date

MAX_RANGE_DAYS = 365


class InvalidDateError(ValueError):
    """Raised when a value cannot be parsed as a date."""


class InvalidDateRangeError(ValueError):
    """Raised when a date range is invalid (e.g. end before start)."""


def parse_date(value: Union[str, Date]) -> Date:
    """Parse ``value`` into a :class:`Date`.

    Accepts an existing ``date`` or an ISO 8601 (``YYYY-MM-DD``) string. Note that
    :class:`datetime.datetime` is rejected to avoid silently dropping time/zone
    information.
    """
    if isinstance(value, _datetime.datetime):
        raise InvalidDateError("Expected a date, got a datetime")
    if isinstance(value, Date):
        return value
    if isinstance(value, str):
        try:
            return Date.fromisoformat(value)
        except ValueError as exc:
            raise InvalidDateError(f"Cannot parse date from {value!r}") from exc
    raise InvalidDateError(
        f"Date must be a str or datetime.date, got {type(value).__name__}"
    )


@dataclass(frozen=True)
class DateRange:
    """An inclusive range of calendar dates ``[start, end]``.

    Both endpoints are included, so a range whose ``start`` equals its ``end`` has
    a :attr:`length` of 1. Construction fails if ``end`` is before ``start``.
    """

    start: Date
    end: Date

    def __post_init__(self) -> None:
        start = parse_date(self.start)
        end = parse_date(self.end)
        if end < start:
            raise InvalidDateRangeError(
                f"end date {end.isoformat()} is before start date {start.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def length(self) -> int:
        """Number of inclusive dates in the range (>= 1)."""
        return (self.end - self.start).days + 1

    def __len__(self) -> int:
        return self.length

    def dates(self) -> Iterator[Date]:
        """Yield each date in the range in ascending order, inclusive of both ends."""
        current = self.start
        one_day = _datetime.timedelta(days=1)
        while current <= self.end:
            yield current
            current += one_day

    def __iter__(self) -> Iterator[Date]:
        return self.dates()

    def contains(self, date: Date) -> bool:
        """Return ``True`` if ``date`` falls within the inclusive range."""
        date = parse_date(date)
        return self.start <= date <= self.end

    def is_within_max_span(self, max_days: int = MAX_RANGE_DAYS) -> bool:
        """Return ``True`` if the range spans at most ``max_days`` dates."""
        return self.length <= max_days

    def __str__(self) -> str:
        return f"[{self.start.isoformat()}, {self.end.isoformat()}]"


__all__ = [
    "Date",
    "DateRange",
    "parse_date",
    "InvalidDateError",
    "InvalidDateRangeError",
    "MAX_RANGE_DAYS",
]
