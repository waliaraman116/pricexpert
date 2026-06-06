"""Canonical data models for PriceXpert.

This package implements the entity models from the design's *Data Models*
section together with their field-level validators (task 1.2). Every monetary
value is a :class:`pricexpert.common.Money` carrying a single
:class:`pricexpert.common.CurrencyCode`, so the currency-consistency invariant
(Requirements 13.1-13.3) holds by construction.

Exports:

- Accounts/users: :class:`User`, :class:`AccountSettings`
- Listings: :class:`Listing`, :class:`ExternalRef`, :class:`GeoLocation`
- Rules: :class:`RuleSet`, :class:`SeasonalRule`, :class:`LeadTimeRule`,
  :class:`GapRule`, :class:`LosRule`
- Pricing: :class:`NightlyPrice`, :class:`PriceExplanation`,
  :class:`ExplanationStep`
- Bookings: :class:`Booking`
- Market: :class:`MarketMetrics`, :class:`LocalEvent`
- Validation: :class:`ValidationError` and the ``validate_*`` helpers
"""

from __future__ import annotations

from pricexpert.models.account import AccountSettings
from pricexpert.models.booking import Booking
from pricexpert.models.listing import ExternalRef, GeoLocation, Listing
from pricexpert.models.market import LocalEvent, MarketMetrics
from pricexpert.models.pricing import (
    ExplanationStep,
    NightlyPrice,
    PriceExplanation,
)
from pricexpert.models.rules import (
    GapRule,
    LeadTimeRule,
    LosRule,
    RuleSet,
    SeasonalRule,
)
from pricexpert.models.user import User
from pricexpert.models.validators import (
    DEMAND_INDEX_MAX,
    DEMAND_INDEX_MIN,
    PERCENTAGE_MAX,
    PERCENTAGE_MIN,
    PRICE_BOUND_MAX,
    PRICE_BOUND_MIN,
    ValidationError,
    normalize_email,
    validate_checkout_after_checkin,
    validate_demand_index,
    validate_email_format,
    validate_email_unique,
    validate_end_on_or_after_start,
    validate_non_empty_string,
    validate_non_negative_int,
    validate_percentage,
    validate_positive_int,
    validate_positive_price,
    validate_price_order,
    validate_price_within_bounds,
    validate_single_currency,
)

__all__ = [
    # entities
    "User",
    "AccountSettings",
    "Listing",
    "ExternalRef",
    "GeoLocation",
    "RuleSet",
    "SeasonalRule",
    "LeadTimeRule",
    "GapRule",
    "LosRule",
    "NightlyPrice",
    "PriceExplanation",
    "ExplanationStep",
    "Booking",
    "MarketMetrics",
    "LocalEvent",
    # validation
    "ValidationError",
    "normalize_email",
    "validate_email_format",
    "validate_email_unique",
    "validate_positive_price",
    "validate_price_order",
    "validate_price_within_bounds",
    "validate_percentage",
    "validate_demand_index",
    "validate_checkout_after_checkin",
    "validate_end_on_or_after_start",
    "validate_single_currency",
    "validate_non_negative_int",
    "validate_positive_int",
    "validate_non_empty_string",
    "PERCENTAGE_MIN",
    "PERCENTAGE_MAX",
    "DEMAND_INDEX_MIN",
    "DEMAND_INDEX_MAX",
    "PRICE_BOUND_MIN",
    "PRICE_BOUND_MAX",
]
