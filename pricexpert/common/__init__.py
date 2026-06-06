"""Shared value types and enums used across all PriceXpert services.

This package is the foundation that every other plane (models, events, services)
builds on. It defines:

- Identifiers: :data:`UUID`, :func:`new_uuid`, :func:`parse_uuid`
- Money/currency: :class:`Money`, :class:`CurrencyCode`
- Dates: :data:`Date`, :class:`DateRange`
- Enums: :class:`ChannelType`, :class:`PriceSource`, and status enums
"""

from __future__ import annotations

from pricexpert.common.currency import (
    ISO_4217_CODES,
    CurrencyCode,
    InvalidCurrencyCodeError,
)
from pricexpert.common.dates import (
    MAX_RANGE_DAYS,
    Date,
    DateRange,
    InvalidDateError,
    InvalidDateRangeError,
    parse_date,
)
from pricexpert.common.enums import (
    BookingStatus,
    ChannelType,
    ConnectionStatus,
    ListingStatus,
    PriceSource,
    UserRole,
    UserStatus,
)
from pricexpert.common.identifiers import (
    UUID,
    InvalidUUIDError,
    new_uuid,
    parse_uuid,
)
from pricexpert.common.money import (
    CurrencyMismatchError,
    InvalidMoneyError,
    Money,
    Numeric,
)

__all__ = [
    # identifiers
    "UUID",
    "new_uuid",
    "parse_uuid",
    "InvalidUUIDError",
    # currency / money
    "CurrencyCode",
    "InvalidCurrencyCodeError",
    "ISO_4217_CODES",
    "Money",
    "Numeric",
    "CurrencyMismatchError",
    "InvalidMoneyError",
    # dates
    "Date",
    "DateRange",
    "parse_date",
    "InvalidDateError",
    "InvalidDateRangeError",
    "MAX_RANGE_DAYS",
    # enums
    "ChannelType",
    "PriceSource",
    "UserStatus",
    "UserRole",
    "ListingStatus",
    "BookingStatus",
    "ConnectionStatus",
]
