"""Market metrics and local-event models.

Mirrors the design's ``MarketMetrics`` and ``LocalEvent`` structures. Validators
enforce that ``occupancyRate`` and ``demandIndex`` lie in the closed range
``[0, 1]`` (design MarketMetrics rule) and that events have a valid date span.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Tuple

from pricexpert.common import UUID, Date, Money, parse_date
from pricexpert.models.validators import (
    ValidationError,
    to_decimal,
    validate_demand_index,
    validate_end_on_or_after_start,
    validate_non_empty_string,
)


@dataclass(frozen=True, kw_only=True)
class LocalEvent:
    """A local event that is expected to lift demand for a market."""

    name: str
    start_date: Date
    end_date: Date
    expected_demand_lift: Decimal

    def __post_init__(self) -> None:
        validate_non_empty_string(self.name, field="name", max_length=300)
        start = parse_date(self.start_date)
        end = parse_date(self.end_date)
        validate_end_on_or_after_start(start, end, field="endDate")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self,
            "expected_demand_lift",
            to_decimal(self.expected_demand_lift, field="expectedDemandLift"),
        )


@dataclass(frozen=True, kw_only=True)
class MarketMetrics:
    """Aggregated, anonymized market signals for a market on a date."""

    market_id: UUID
    date: Date
    median_rate: Money
    occupancy_rate: Decimal
    demand_index: Decimal
    events: Tuple[LocalEvent, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", parse_date(self.date))
        if not isinstance(self.median_rate, Money):
            raise ValidationError("medianRate must be Money", field="medianRate")
        object.__setattr__(
            self,
            "occupancy_rate",
            validate_demand_index(self.occupancy_rate, field="occupancyRate"),
        )
        object.__setattr__(
            self, "demand_index", validate_demand_index(self.demand_index, field="demandIndex")
        )
        events = tuple(self.events)
        for event in events:
            if not isinstance(event, LocalEvent):
                raise ValidationError("events must contain LocalEvent values", field="events")
        object.__setattr__(self, "events", events)


__all__ = ["MarketMetrics", "LocalEvent"]
