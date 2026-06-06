"""Booking model.

Mirrors the design's ``Booking`` structure. Validators enforce ``checkOut >
checkIn`` and that the per-night rate and total amount share a single currency
(Requirements 13.x).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Optional

from pricexpert.common import (
    UUID,
    BookingStatus,
    ChannelType,
    Date,
    Money,
    new_uuid,
    parse_date,
)
from pricexpert.models.validators import (
    ValidationError,
    validate_checkout_after_checkin,
    validate_single_currency,
)


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


@dataclass(frozen=True, kw_only=True)
class Booking:
    """A reservation imported from a channel/PMS for a listing."""

    listing_id: UUID
    channel_type: ChannelType
    check_in: Date
    check_out: Date
    nightly_rate: Money
    total_amount: Money
    id: UUID = field(default_factory=new_uuid)
    status: BookingStatus = BookingStatus.CONFIRMED
    booked_at: _dt.datetime = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if not isinstance(self.channel_type, ChannelType):
            raise ValidationError("channelType must be a ChannelType", field="channelType")
        if not isinstance(self.status, BookingStatus):
            raise ValidationError("status must be a BookingStatus", field="status")
        check_in = parse_date(self.check_in)
        check_out = parse_date(self.check_out)
        validate_checkout_after_checkin(check_in, check_out)
        object.__setattr__(self, "check_in", check_in)
        object.__setattr__(self, "check_out", check_out)
        # nightlyRate and totalAmount share the listing's single currency.
        validate_single_currency(self.nightly_rate, self.total_amount, field="currency")

    @property
    def nights(self) -> int:
        """Number of nights between check-in (inclusive) and check-out
        (exclusive)."""
        return (self.check_out - self.check_in).days


__all__ = ["Booking"]
