"""Core enumerations shared across PriceXpert services.

These enums mirror the ``Enum { ... }`` declarations in the design document's
data models. Keeping them in one module gives every service a single,
authoritative definition of channel types, lifecycle statuses, and price
sources.
"""

from __future__ import annotations

from enum import Enum


class ChannelType(str, Enum):
    """External distribution platform or PMS connected to PriceXpert.

    Mirrors ``ExternalRef.channelType`` in the design.
    """

    AIRBNB = "AIRBNB"
    VRBO = "VRBO"
    BOOKING = "BOOKING"
    PMS_GENERIC = "PMS_GENERIC"


class PriceSource(str, Enum):
    """How a :class:`NightlyPrice` was produced.

    ``AUTO`` prices are computed by the Pricing Engine and are subject to the
    active rule set's bounds; ``MANUAL_OVERRIDE`` prices are explicitly set by a
    user and are preserved across recomputation.
    """

    AUTO = "AUTO"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"


class UserStatus(str, Enum):
    """Lifecycle status of a user account (``User.status``)."""

    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    PENDING = "PENDING"


class UserRole(str, Enum):
    """Role assigned to a user (``User.role``)."""

    HOST = "HOST"
    PROPERTY_MANAGER = "PROPERTY_MANAGER"
    ADMIN = "ADMIN"


class ListingStatus(str, Enum):
    """Lifecycle status of a listing (``Listing.status``)."""

    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    ARCHIVED = "ARCHIVED"


class BookingStatus(str, Enum):
    """Lifecycle status of a booking (``Booking.status``)."""

    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    PENDING = "PENDING"


class ConnectionStatus(str, Enum):
    """Lifecycle status of a channel/PMS connection.

    ``NEEDS_REAUTH`` is set when a credential expires or is revoked (design
    Error Scenario 4 / Requirement 9.4).
    """

    CONNECTED = "CONNECTED"
    NEEDS_REAUTH = "NEEDS_REAUTH"
    DISCONNECTED = "DISCONNECTED"


__all__ = [
    "ChannelType",
    "PriceSource",
    "UserStatus",
    "UserRole",
    "ListingStatus",
    "BookingStatus",
    "ConnectionStatus",
]
