"""Nightly price and price-explanation models.

Mirrors the design's ``NightlyPrice``, ``PriceExplanation``, and
``ExplanationStep`` structures. Model-level validators enforce the always-true
invariants:

- ``demandIndex`` lies in the closed range ``[0, 1]`` (design NightlyPrice rule)
- a ``NightlyPrice``'s monetary fields share a single currency (Requirements 13.x)
- an ``ExplanationStep``'s ``priceBefore``/``priceAfter`` share a currency

The bounds invariant for ``AUTO`` prices (Requirement 1.2) and the
explanation-chaining/final-equals-finalPrice properties (Requirements 4.2, 4.4)
are enforced by the Pricing Engine when it produces these records; helpers here
(:attr:`PriceExplanation.final_price`, :meth:`PriceExplanation.is_chained`)
support those checks.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Tuple

from pricexpert.common import UUID, Date, Money, PriceSource, parse_date
from pricexpert.models.validators import (
    ValidationError,
    validate_demand_index,
    validate_non_empty_string,
    validate_single_currency,
)


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


@dataclass(frozen=True, kw_only=True)
class NightlyPrice:
    """A computed price record for a listing on a specific date."""

    listing_id: UUID
    date: Date
    final_price: Money
    recommended_base_price: Money
    demand_index: Decimal
    source: PriceSource
    applied_rule_ids: Tuple[UUID, ...] = ()
    computed_at: _dt.datetime = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", parse_date(self.date))
        if not isinstance(self.source, PriceSource):
            raise ValidationError("source must be a PriceSource", field="source")
        # finalPrice and recommendedBasePrice share the listing's single currency.
        validate_single_currency(
            self.final_price, self.recommended_base_price, field="currency"
        )
        # demandIndex in [0, 1].
        object.__setattr__(
            self, "demand_index", validate_demand_index(self.demand_index, field="demandIndex")
        )
        rule_ids = tuple(self.applied_rule_ids)
        for rid in rule_ids:
            if not isinstance(rid, UUID):
                raise ValidationError(
                    "appliedRuleIds must contain UUID values", field="appliedRuleIds"
                )
        object.__setattr__(self, "applied_rule_ids", rule_ids)


@dataclass(frozen=True, kw_only=True)
class ExplanationStep:
    """A single step in a price derivation trace."""

    description: str
    price_before: Money
    price_after: Money

    def __post_init__(self) -> None:
        validate_non_empty_string(self.description, field="description", max_length=500)
        validate_single_currency(self.price_before, self.price_after, field="currency")


@dataclass(frozen=True, kw_only=True)
class PriceExplanation:
    """An ordered derivation trace describing how a night's price was computed."""

    listing_id: UUID
    date: Date
    steps: Tuple[ExplanationStep, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", parse_date(self.date))
        steps = tuple(self.steps)
        if not steps:
            raise ValidationError(
                "a PriceExplanation must contain at least one step", field="steps"
            )
        for step in steps:
            if not isinstance(step, ExplanationStep):
                raise ValidationError(
                    "steps must contain ExplanationStep values", field="steps"
                )
        # All steps operate within a single currency.
        validate_single_currency(
            *[s.price_after for s in steps], *[s.price_before for s in steps], field="currency"
        )
        object.__setattr__(self, "steps", steps)

    @property
    def final_price(self) -> Money:
        """The ``priceAfter`` of the final step (the explained Final_Price)."""
        return self.steps[-1].price_after

    def is_chained(self) -> bool:
        """Return ``True`` if each step's ``priceBefore`` equals the previous
        step's ``priceAfter`` (Requirement 4.4)."""
        for prev, current in zip(self.steps, self.steps[1:]):
            if current.price_before != prev.price_after:
                return False
        return True


__all__ = ["NightlyPrice", "PriceExplanation", "ExplanationStep"]
