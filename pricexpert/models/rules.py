"""Pricing rule-set models.

Mirrors the design's ``RuleSet`` and its component rule structures
(``SeasonalRule``, ``LeadTimeRule``, ``GapRule``, ``LosRule``). The model-level
validators enforce the invariants from the design's *Validation Rules* section
and the requirements they trace to:

- ``minPrice <= maxPrice`` and both ``> 0`` (Requirement 6.1)
- every adjustment/discount percentage within ``-90%..+500%`` (Requirement 6.2)
- all monetary fields share the listing's single currency (Requirements 13.x)

The integer rule thresholds (``withinDays``, ``maxGapNights``, ``minNights``) are
validated as positive integers at the model level; their configured upper bounds
(Requirements 6.7-6.9) are enforced by the Rules Service.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional, Tuple

from pricexpert.common import UUID, CurrencyCode, Date, Money, new_uuid, parse_date
from pricexpert.models.validators import (
    ValidationError,
    validate_end_on_or_after_start,
    validate_percentage,
    validate_positive_int,
    validate_positive_price,
    validate_price_order,
    validate_single_currency,
)


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


@dataclass(frozen=True, kw_only=True)
class SeasonalRule:
    """A date-bounded percentage adjustment applied to a season."""

    start_date: Date
    end_date: Date
    adjustment_pct: Decimal

    def __post_init__(self) -> None:
        start = parse_date(self.start_date)
        end = parse_date(self.end_date)
        validate_end_on_or_after_start(start, end, field="endDate")
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(
            self, "adjustment_pct", validate_percentage(self.adjustment_pct, field="adjustmentPct")
        )


@dataclass(frozen=True, kw_only=True)
class LeadTimeRule:
    """A last-minute discount applied within ``within_days`` of arrival."""

    within_days: int
    discount_pct: Decimal

    def __post_init__(self) -> None:
        validate_positive_int(self.within_days, field="withinDays", lower=1, upper=365)
        object.__setattr__(
            self, "discount_pct", validate_percentage(self.discount_pct, field="discountPct")
        )


@dataclass(frozen=True, kw_only=True)
class GapRule:
    """An orphan-gap discount applied to vacant gaps up to ``max_gap_nights``."""

    max_gap_nights: int
    discount_pct: Decimal

    def __post_init__(self) -> None:
        validate_positive_int(self.max_gap_nights, field="maxGapNights", lower=1, upper=30)
        object.__setattr__(
            self, "discount_pct", validate_percentage(self.discount_pct, field="discountPct")
        )


@dataclass(frozen=True, kw_only=True)
class LosRule:
    """A length-of-stay discount applied to stays of ``min_nights`` or more."""

    min_nights: int
    discount_pct: Decimal

    def __post_init__(self) -> None:
        validate_positive_int(self.min_nights, field="minNights", lower=1, upper=365)
        object.__setattr__(
            self, "discount_pct", validate_percentage(self.discount_pct, field="discountPct")
        )


@dataclass(frozen=True, kw_only=True)
class RuleSet:
    """The user-controlled pricing constraints for a single listing."""

    listing_id: UUID
    min_price: Money
    max_price: Money
    id: UUID = field(default_factory=new_uuid)
    base_price_override: Optional[Money] = None
    weekend_adjustment_pct: Decimal = Decimal("0")
    seasonal_adjustments: Tuple[SeasonalRule, ...] = ()
    last_minute_discounts: Tuple[LeadTimeRule, ...] = ()
    orphan_gap_rules: Tuple[GapRule, ...] = ()
    length_of_stay_rules: Tuple[LosRule, ...] = ()
    updated_at: _dt.datetime = field(default_factory=_utc_now)
    # The listing's single currency, derived from the price bounds in
    # __post_init__. Declared init=False so it is not a constructor argument.
    currency: CurrencyCode = field(init=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        # min/max are positive and ordered, within a single currency.
        validate_positive_price(self.min_price, field="minPrice")
        validate_positive_price(self.max_price, field="maxPrice")
        validate_price_order(self.min_price, self.max_price)
        # All monetary fields share the listing's currency (Requirements 13.x).
        currency: CurrencyCode = validate_single_currency(
            self.min_price, self.max_price, self.base_price_override, field="currency"
        )
        if self.base_price_override is not None:
            validate_positive_price(self.base_price_override, field="basePriceOverride")
        object.__setattr__(self, "currency", currency)
        # Weekend adjustment percentage bound (Requirement 6.2).
        object.__setattr__(
            self,
            "weekend_adjustment_pct",
            validate_percentage(self.weekend_adjustment_pct, field="weekendAdjustmentPct"),
        )
        # Normalize nested rule collections to immutable, type-checked tuples.
        object.__setattr__(self, "seasonal_adjustments", self._coerce(self.seasonal_adjustments, SeasonalRule, "seasonalAdjustments"))
        object.__setattr__(self, "last_minute_discounts", self._coerce(self.last_minute_discounts, LeadTimeRule, "lastMinuteDiscounts"))
        object.__setattr__(self, "orphan_gap_rules", self._coerce(self.orphan_gap_rules, GapRule, "orphanGapRules"))
        object.__setattr__(self, "length_of_stay_rules", self._coerce(self.length_of_stay_rules, LosRule, "lengthOfStayRules"))

    @staticmethod
    def _coerce(values, expected_type, field_name) -> Tuple:
        items = tuple(values)
        for item in items:
            if not isinstance(item, expected_type):
                raise ValidationError(
                    f"{field_name} must contain {expected_type.__name__} values",
                    field=field_name,
                )
        return items


__all__ = [
    "RuleSet",
    "SeasonalRule",
    "LeadTimeRule",
    "GapRule",
    "LosRule",
]
