"""Event definitions for the PriceXpert event-driven backbone.

The platform recomputes prices and synchronizes channels in response to events
published on an in-process bus (see :mod:`pricexpert.events.bus`). This module
defines the event hierarchy:

- :class:`Event` -- the common base carrying an id and a timestamp.
- :class:`PricingEvent` -- base for events that trigger incremental price
  recomputation (new bookings, calendar changes, market shifts, rule edits).
  The Pricing Engine's ``recomputeAffected`` consumes these (Requirement 2.1).
- :class:`ListingDataChanged` -- a pricing event emitted by the Integration
  Service when external channel/PMS data changes (Requirement 9.3).
- :class:`PricesComputed` -- emitted by the Pricing Engine after a computation
  completes, triggering channel sync and notifications (Requirements 1.6, 10.1).
- :class:`SyncResult` -- emitted by the Integration Service to report the
  outcome of an outbound price push (Requirement 10.3).

Events intentionally reference only shared value types from
:mod:`pricexpert.common` (ids, dates, enums). They do **not** depend on the
``models`` package so that the event contract stays stable and decoupled: a
subscriber that needs full ``NightlyPrice`` records looks them up by
``listing_id`` and date range rather than receiving them inside the event.
"""

from __future__ import annotations

import datetime as _datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pricexpert.common import (
    ChannelType,
    Date,
    DateRange,
    UUID,
    new_uuid,
)


def _now() -> _datetime.datetime:
    """Return the current time as a timezone-aware UTC timestamp."""
    return _datetime.datetime.now(_datetime.timezone.utc)


class ChangeType(str, Enum):
    """Why a :class:`PricingEvent` was raised.

    Mirrors the change sources called out in Requirement 2.1 (booking,
    calendar, market-data, and rule-change events) so the Pricing Engine can
    reason about what triggered a recomputation.
    """

    BOOKING = "BOOKING"
    CALENDAR = "CALENDAR"
    MARKET_DATA = "MARKET_DATA"
    RULE_CHANGE = "RULE_CHANGE"


class SyncOutcome(str, Enum):
    """The outcome of an outbound channel price push."""

    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


@dataclass(frozen=True, kw_only=True)
class Event:
    """Common base for every event published on the bus.

    Instances are immutable. ``event_id`` and ``occurred_at`` default to a fresh
    id and the current UTC time, so most callers only supply the domain-specific
    fields defined by subclasses. ``kw_only`` keeps construction unambiguous and
    lets subclasses add required fields without default-ordering conflicts.
    """

    event_id: UUID = field(default_factory=new_uuid)
    occurred_at: _datetime.datetime = field(default_factory=_now)


@dataclass(frozen=True, kw_only=True)
class PricingEvent(Event):
    """Base for events that trigger incremental price recomputation.

    A ``PricingEvent`` identifies the affected listing and the inclusive range of
    dates impacted by the change, plus the :class:`ChangeType` describing what
    happened. The Pricing Engine recomputes only ``affected_range`` and leaves
    other dates untouched (Requirement 2.1).

    This class is concrete: market-data and rule-change triggers can publish a
    ``PricingEvent`` directly, while external data changes use the more specific
    :class:`ListingDataChanged` subclass. Subscribing to ``PricingEvent`` on the
    bus receives every subclass as well.
    """

    listing_id: UUID
    affected_range: DateRange
    change_type: ChangeType


@dataclass(frozen=True, kw_only=True)
class ListingDataChanged(PricingEvent):
    """Emitted when external channel/PMS data for a listing changes.

    Published by the Integration Service when an inbound webhook or import alters
    a listing's bookings or calendar availability (Requirement 9.3). It is a
    :class:`PricingEvent`, so it drives recomputation of ``affected_range`` for
    the listing.
    """

    channel_type: Optional[ChannelType] = None
    connection_id: Optional[UUID] = None


@dataclass(frozen=True, kw_only=True)
class PricesComputed(Event):
    """Emitted by the Pricing Engine after a computation completes.

    Carries the affected listing and date range so downstream subscribers (the
    Integration Service for channel sync, the Notification Service for alerts)
    can react (Requirements 1.6, 10.1). Subscribers look up the concrete
    ``NightlyPrice`` records by ``listing_id`` and ``affected_range``.
    """

    listing_id: UUID
    affected_range: DateRange
    price_count: int = 0

    def __post_init__(self) -> None:
        if self.price_count < 0:
            raise ValueError(
                f"price_count must be non-negative, got {self.price_count}"
            )

    def dates(self) -> tuple[Date, ...]:
        """Return the affected dates in ascending order."""
        return tuple(self.affected_range.dates())


@dataclass(frozen=True, kw_only=True)
class SyncResult(Event):
    """Reports the outcome of an outbound price push to a channel.

    Emitted by the Integration Service after attempting to push nightly prices
    (Requirement 10.3). A failure outcome triggers retry/backoff and a user
    notification; a success outcome confirms the channel state is in sync.
    """

    listing_id: UUID
    channel_type: ChannelType
    outcome: SyncOutcome
    detail: str = ""
    connection_id: Optional[UUID] = None

    @property
    def succeeded(self) -> bool:
        """``True`` if the push succeeded."""
        return self.outcome is SyncOutcome.SUCCESS

    @property
    def failed(self) -> bool:
        """``True`` if the push failed."""
        return self.outcome is SyncOutcome.FAILURE

    @classmethod
    def success(
        cls,
        *,
        listing_id: UUID,
        channel_type: ChannelType,
        detail: str = "",
        connection_id: Optional[UUID] = None,
    ) -> "SyncResult":
        """Construct a successful sync result."""
        return cls(
            listing_id=listing_id,
            channel_type=channel_type,
            outcome=SyncOutcome.SUCCESS,
            detail=detail,
            connection_id=connection_id,
        )

    @classmethod
    def failure(
        cls,
        *,
        listing_id: UUID,
        channel_type: ChannelType,
        detail: str = "",
        connection_id: Optional[UUID] = None,
    ) -> "SyncResult":
        """Construct a failed sync result."""
        return cls(
            listing_id=listing_id,
            channel_type=channel_type,
            outcome=SyncOutcome.FAILURE,
            detail=detail,
            connection_id=connection_id,
        )


__all__ = [
    "Event",
    "PricingEvent",
    "ListingDataChanged",
    "PricesComputed",
    "SyncResult",
    "ChangeType",
    "SyncOutcome",
]
