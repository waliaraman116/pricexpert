"""Listing and related value types.

Mirrors the design's ``Listing`` and ``ExternalRef`` structures. A listing holds
its canonical configuration: a single :class:`CurrencyCode`, a ``basePrice``
expressed in that currency (enforced as ``> 0`` and single-currency), a resolved
``marketId``, and zero or more channel/PMS external references.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from pricexpert.common import (
    UUID,
    ChannelType,
    CurrencyCode,
    ListingStatus,
    Money,
    new_uuid,
)
from pricexpert.models.validators import (
    ValidationError,
    validate_non_empty_string,
    validate_positive_int,
    validate_positive_price,
    validate_single_currency,
)


@dataclass(frozen=True, kw_only=True)
class GeoLocation:
    """A geographic point used to resolve a listing's market.

    Minimal but validated: latitude in ``[-90, 90]`` and longitude in
    ``[-180, 180]``. An optional free-form ``region`` aids market resolution.
    """

    latitude: float
    longitude: float
    region: Optional[str] = None

    def __post_init__(self) -> None:
        for name, value, lo, hi in (
            ("latitude", self.latitude, -90.0, 90.0),
            ("longitude", self.longitude, -180.0, 180.0),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValidationError(f"{name} must be a number", field=name)
            if not (lo <= float(value) <= hi):
                raise ValidationError(
                    f"{name} {value} is outside [{lo}, {hi}]",
                    field=name,
                    bound=f"[{lo}, {hi}]",
                )


@dataclass(frozen=True, kw_only=True)
class ExternalRef:
    """A mapping from a PriceXpert listing to an external channel/PMS listing."""

    channel_type: ChannelType
    external_id: str
    connection_id: UUID

    def __post_init__(self) -> None:
        if not isinstance(self.channel_type, ChannelType):
            raise ValidationError("channelType must be a ChannelType", field="channelType")
        validate_non_empty_string(self.external_id, field="externalId", max_length=256)


@dataclass(frozen=True, kw_only=True)
class Listing:
    """A canonical short-term rental listing owned by a user."""

    owner_id: UUID
    title: str
    market_id: UUID
    base_price: Money
    currency: CurrencyCode
    id: UUID = field(default_factory=new_uuid)
    location: Optional[GeoLocation] = None
    external_refs: Tuple[ExternalRef, ...] = ()
    min_stay_nights: int = 1
    status: ListingStatus = ListingStatus.ACTIVE

    def __post_init__(self) -> None:
        validate_non_empty_string(self.title, field="title", max_length=500)
        if not isinstance(self.currency, CurrencyCode):
            raise ValidationError("currency must be a CurrencyCode", field="currency")
        # basePrice > 0 (Requirement 7.1) ...
        validate_positive_price(self.base_price, field="basePrice")
        # ... and expressed in the listing's single currency (Requirements 13.1/13.3).
        validate_single_currency(self.base_price, expected=self.currency, field="basePrice")
        validate_positive_int(self.min_stay_nights, field="minStayNights", lower=1, upper=365)
        if not isinstance(self.status, ListingStatus):
            raise ValidationError("status must be a ListingStatus", field="status")
        # Normalize external_refs to an immutable tuple and validate membership.
        refs = tuple(self.external_refs)
        for ref in refs:
            if not isinstance(ref, ExternalRef):
                raise ValidationError(
                    "externalRefs must contain ExternalRef values", field="externalRefs"
                )
        object.__setattr__(self, "external_refs", refs)


__all__ = ["Listing", "ExternalRef", "GeoLocation"]
