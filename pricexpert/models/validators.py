"""Reusable validators for PriceXpert data models.

This module centralizes the field-level validation rules referenced by the
design's data-model *Validation Rules* sections and the requirements they trace
to. Keeping them here lets both the model ``__post_init__`` guards and the
higher-level services (Account, Portfolio, Rules) share a single, authoritative
implementation and raise a consistent :class:`ValidationError`.

Validators implemented (task 1.2):

- email format and uniqueness (Requirements 11.1, 11.2)
- ``basePrice > 0`` (Requirement 7.1, design Listing rules)
- ``minPrice <= maxPrice`` (Requirement 6.1, design RuleSet rules)
- adjustment/discount percentage bounds, ``-90% .. +500%`` (Requirement 6.2)
- ``demandIndex`` in the closed range ``[0, 1]`` (design NightlyPrice rules)
- ``checkOut > checkIn`` (Requirement, design Booking rules)
- single-currency invariant (Requirements 13.1, 13.2, 13.3)
- ``maxListings`` is a non-negative integer (Requirement 11.4)
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Iterable, Optional, Union

from pricexpert.common import CurrencyCode, Date, Money, parse_date

# ---------------------------------------------------------------------------
# Configured bounds (see referenced requirements)
# ---------------------------------------------------------------------------

#: Lower/upper bounds for adjustment and discount percentages (Requirement 6.2).
#: Percentages are expressed in percentage points, e.g. ``15`` == +15%,
#: ``-90`` == -90%, ``500`` == +500%.
PERCENTAGE_MIN = Decimal("-90")
PERCENTAGE_MAX = Decimal("500")

#: Closed range for a normalized demand index (design NightlyPrice/MarketMetrics).
DEMAND_INDEX_MIN = Decimal("0")
DEMAND_INDEX_MAX = Decimal("1")

#: Configured min/max price bounds for rule sets (Requirement 6.1). Enforced by
#: the Rules Service; exposed here so the bound is defined in exactly one place.
PRICE_BOUND_MIN = Decimal("1")
PRICE_BOUND_MAX = Decimal("1000000")

# A pragmatic, single-line email pattern: one or more local-part characters, an
# ``@``, a domain with at least one dot, and a 2+ character TLD. It deliberately
# rejects whitespace, consecutive dots at the boundaries, and missing parts.
_EMAIL_RE = re.compile(
    r"^(?!.*\.\.)[A-Za-z0-9._%+\-]+@[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}$"
)


class ValidationError(ValueError):
    """Raised when a model or service input fails validation.

    Carries the offending ``field`` name and, where applicable, the ``bound``
    that was violated, so callers (e.g. the Rules Service) can surface
    field-level errors per Requirement 6.3.
    """

    def __init__(
        self,
        message: str,
        *,
        field: Optional[str] = None,
        bound: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.field = field
        self.bound = bound

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        base = super().__str__()
        if self.field:
            return f"{self.field}: {base}"
        return base


# ---------------------------------------------------------------------------
# Numeric coercion helper
# ---------------------------------------------------------------------------
def to_decimal(value: Union[int, str, Decimal, float], *, field: str) -> Decimal:
    """Coerce ``value`` into a finite :class:`~decimal.Decimal`.

    ``float`` is accepted but routed through ``str`` to avoid surfacing binary
    floating-point artefacts (e.g. ``0.1`` -> ``0.1`` rather than
    ``0.1000000000000000055...``). ``bool`` is rejected explicitly because it is
    an ``int`` subclass and almost always indicates a programming error.
    """
    if isinstance(value, bool):
        raise ValidationError(
            f"{field} must be a number, not a boolean", field=field
        )
    try:
        if isinstance(value, Decimal):
            amount = value
        elif isinstance(value, int):
            amount = Decimal(value)
        elif isinstance(value, float):
            amount = Decimal(str(value))
        elif isinstance(value, str):
            amount = Decimal(value)
        else:
            raise ValidationError(
                f"{field} must be int, float, str, or Decimal, "
                f"got {type(value).__name__}",
                field=field,
            )
    except InvalidOperation as exc:
        raise ValidationError(f"{field} is not a valid number: {value!r}", field=field) from exc
    if not amount.is_finite():
        raise ValidationError(f"{field} must be finite, got {value!r}", field=field)
    return amount


# ---------------------------------------------------------------------------
# Email (Requirements 11.1, 11.2)
# ---------------------------------------------------------------------------
def normalize_email(email: str) -> str:
    """Return a canonical (trimmed, lower-cased) form of ``email`` for storage
    and uniqueness comparison."""
    if not isinstance(email, str):
        raise ValidationError(
            f"email must be a string, got {type(email).__name__}", field="email"
        )
    return email.strip().lower()


def validate_email_format(email: str) -> str:
    """Validate that ``email`` is well-formed and return its normalized form.

    Raises :class:`ValidationError` if the address is malformed.
    """
    normalized = normalize_email(email)
    if not normalized:
        raise ValidationError("email must not be empty", field="email")
    if len(normalized) > 254:
        raise ValidationError("email exceeds the maximum length of 254", field="email")
    if not _EMAIL_RE.match(normalized):
        raise ValidationError(f"email {email!r} is not well-formed", field="email")
    return normalized


def validate_email_unique(email: str, existing_emails: Iterable[str]) -> str:
    """Validate that ``email`` is well-formed and not already present.

    ``existing_emails`` is any iterable of currently registered addresses;
    comparison is case-insensitive. Returns the normalized email on success.
    """
    normalized = validate_email_format(email)
    existing_normalized = {normalize_email(e) for e in existing_emails}
    if normalized in existing_normalized:
        raise ValidationError(f"email {email!r} is already in use", field="email")
    return normalized


# ---------------------------------------------------------------------------
# Money / price validators
# ---------------------------------------------------------------------------
def validate_positive_price(price: Money, *, field: str = "price") -> Money:
    """Validate that ``price`` is a :class:`Money` strictly greater than zero
    (design Listing rule ``basePrice > 0``; Requirement 7.1)."""
    if not isinstance(price, Money):
        raise ValidationError(
            f"{field} must be Money, got {type(price).__name__}", field=field
        )
    if price.amount <= Decimal("0"):
        raise ValidationError(
            f"{field} must be greater than 0, got {price.amount}",
            field=field,
            bound="> 0",
        )
    return price


def validate_price_order(min_price: Money, max_price: Money) -> None:
    """Validate ``minPrice <= maxPrice`` within a single currency
    (Requirement 6.1; design RuleSet rule)."""
    if not isinstance(min_price, Money) or not isinstance(max_price, Money):
        raise ValidationError("minPrice and maxPrice must be Money", field="minPrice")
    if min_price.currency != max_price.currency:
        raise ValidationError(
            f"minPrice currency {min_price.currency} does not match "
            f"maxPrice currency {max_price.currency}",
            field="maxPrice",
        )
    if min_price.amount > max_price.amount:
        raise ValidationError(
            f"minPrice {min_price.amount} must be <= maxPrice {max_price.amount}",
            field="minPrice",
            bound="minPrice <= maxPrice",
        )


def validate_price_within_bounds(
    price: Money,
    *,
    field: str,
    lower: Decimal = PRICE_BOUND_MIN,
    upper: Decimal = PRICE_BOUND_MAX,
) -> Money:
    """Validate that a price amount lies within the configured ``[lower, upper]``
    bounds (Requirement 6.1: rule-set min/max within 1..1,000,000)."""
    validate_positive_price(price, field=field)
    if price.amount < lower or price.amount > upper:
        raise ValidationError(
            f"{field} {price.amount} is outside the bounds [{lower}, {upper}]",
            field=field,
            bound=f"[{lower}, {upper}]",
        )
    return price


# ---------------------------------------------------------------------------
# Percentage validator (Requirement 6.2)
# ---------------------------------------------------------------------------
def validate_percentage(
    value: Union[int, str, Decimal, float], *, field: str = "percentage"
) -> Decimal:
    """Validate that an adjustment/discount percentage lies within
    ``[-90, +500]`` percentage points and return it as a :class:`Decimal`."""
    pct = to_decimal(value, field=field)
    if pct < PERCENTAGE_MIN or pct > PERCENTAGE_MAX:
        raise ValidationError(
            f"{field} {pct} is outside the bounds "
            f"[{PERCENTAGE_MIN}%, {PERCENTAGE_MAX}%]",
            field=field,
            bound=f"[{PERCENTAGE_MIN}, {PERCENTAGE_MAX}]",
        )
    return pct


# ---------------------------------------------------------------------------
# Demand index validator (design NightlyPrice / MarketMetrics rules)
# ---------------------------------------------------------------------------
def validate_demand_index(
    value: Union[int, str, Decimal, float], *, field: str = "demandIndex"
) -> Decimal:
    """Validate that a demand/occupancy index is within the closed range
    ``[0, 1]`` and return it as a :class:`Decimal`."""
    index = to_decimal(value, field=field)
    if index < DEMAND_INDEX_MIN or index > DEMAND_INDEX_MAX:
        raise ValidationError(
            f"{field} {index} is outside the closed range [0, 1]",
            field=field,
            bound="[0, 1]",
        )
    return index


# ---------------------------------------------------------------------------
# Date ordering validators
# ---------------------------------------------------------------------------
def validate_checkout_after_checkin(check_in: Date, check_out: Date) -> None:
    """Validate ``checkOut > checkIn`` (design Booking rule)."""
    ci = parse_date(check_in)
    co = parse_date(check_out)
    if co <= ci:
        raise ValidationError(
            f"checkOut {co.isoformat()} must be after checkIn {ci.isoformat()}",
            field="checkOut",
            bound="checkOut > checkIn",
        )


def validate_end_on_or_after_start(
    start: Date, end: Date, *, field: str = "endDate"
) -> None:
    """Validate ``end >= start`` for an inclusive date span (seasonal rules,
    local events)."""
    s = parse_date(start)
    e = parse_date(end)
    if e < s:
        raise ValidationError(
            f"endDate {e.isoformat()} must be on or after startDate {s.isoformat()}",
            field=field,
            bound="endDate >= startDate",
        )


# ---------------------------------------------------------------------------
# Single-currency invariant (Requirements 13.1, 13.2, 13.3)
# ---------------------------------------------------------------------------
def validate_single_currency(
    *values: Optional[Money],
    expected: Optional[CurrencyCode] = None,
    field: str = "currency",
) -> CurrencyCode:
    """Validate that all provided :class:`Money` values share one currency.

    ``None`` values are ignored (so optional money fields can be passed
    through). If ``expected`` is given, every value must match it. Returns the
    common currency.
    """
    monies = [v for v in values if v is not None]
    if not monies and expected is None:
        raise ValidationError(
            "at least one currency value is required", field=field
        )
    reference = expected if expected is not None else monies[0].currency
    if not isinstance(reference, CurrencyCode):
        raise ValidationError(
            f"{field} must be a CurrencyCode, got {type(reference).__name__}",
            field=field,
        )
    for value in monies:
        if value.currency != reference:
            raise ValidationError(
                f"currency mismatch: expected {reference}, got {value.currency}",
                field=field,
                bound="single currency",
            )
    return reference


# ---------------------------------------------------------------------------
# Integer validators
# ---------------------------------------------------------------------------
def validate_non_negative_int(value: int, *, field: str) -> int:
    """Validate that ``value`` is a non-negative integer (Requirement 11.4:
    ``maxListings`` is a non-negative integer)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"{field} must be an integer, got {type(value).__name__}", field=field
        )
    if value < 0:
        raise ValidationError(
            f"{field} must be non-negative, got {value}",
            field=field,
            bound=">= 0",
        )
    return value


def validate_positive_int(
    value: int,
    *,
    field: str,
    lower: int = 1,
    upper: Optional[int] = None,
) -> int:
    """Validate that ``value`` is an integer within ``[lower, upper]`` (upper
    optional). Used for rule thresholds such as ``withinDays`` and ``minNights``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"{field} must be an integer, got {type(value).__name__}", field=field
        )
    if value < lower or (upper is not None and value > upper):
        bound = f"[{lower}, {upper}]" if upper is not None else f">= {lower}"
        raise ValidationError(
            f"{field} {value} is outside the bounds {bound}",
            field=field,
            bound=bound,
        )
    return value


def validate_non_empty_string(value: str, *, field: str, max_length: Optional[int] = None) -> str:
    """Validate that ``value`` is a non-empty string (optionally bounded)."""
    if not isinstance(value, str):
        raise ValidationError(
            f"{field} must be a string, got {type(value).__name__}", field=field
        )
    stripped = value.strip()
    if not stripped:
        raise ValidationError(f"{field} must not be empty", field=field)
    if max_length is not None and len(value) > max_length:
        raise ValidationError(
            f"{field} exceeds the maximum length of {max_length}",
            field=field,
            bound=f"<= {max_length}",
        )
    return value


__all__ = [
    "ValidationError",
    "to_decimal",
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
