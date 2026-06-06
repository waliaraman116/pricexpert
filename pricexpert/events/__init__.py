"""Event-bus backbone and event definitions for PriceXpert.

This package provides the event-driven backbone that decouples PriceXpert's
services (Integration, Forecasting, Pricing Engine, Notification, ...):

- :class:`EventBus` -- an in-process publish/subscribe bus with typed,
  polymorphic subscriptions (:class:`Subscription`).
- Event types: :class:`Event` (base), :class:`PricingEvent` (recomputation
  trigger), :class:`ListingDataChanged`, :class:`PricesComputed`, and
  :class:`SyncResult`, plus the :class:`ChangeType` and :class:`SyncOutcome`
  enums.
"""

from __future__ import annotations

from pricexpert.events.bus import (
    ErrorHandler,
    EventBus,
    Handler,
    Subscription,
)
from pricexpert.events.events import (
    ChangeType,
    Event,
    ListingDataChanged,
    PricesComputed,
    PricingEvent,
    SyncOutcome,
    SyncResult,
)

__all__ = [
    # bus
    "EventBus",
    "Subscription",
    "Handler",
    "ErrorHandler",
    # events
    "Event",
    "PricingEvent",
    "ListingDataChanged",
    "PricesComputed",
    "SyncResult",
    "ChangeType",
    "SyncOutcome",
]
