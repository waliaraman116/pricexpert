"""Portfolio Service (task 4.1).

Implements Component 6 from the design: manages a user's listings, their
grouping/tags, and per-listing configuration (base price, single currency,
resolved market assignment). It coordinates with two sibling services that are
injected as constructor dependencies:

- the **Account Service**, to read the account-level ``maxListings`` cap so the
  service can reject additions that would exceed it (Requirement 7.3); and
- the **Market Data Service**, to resolve the market a listing belongs to from
  its location (Requirements 7.1, 7.2).

Implemented operations (design ``PortfolioService`` interface):

- :meth:`PortfolioService.add_listing` -- ``addListing(userId, listing)``
- :meth:`PortfolioService.update_listing` -- ``updateListing(listingId, patch)``
- :meth:`PortfolioService.list_listings` -- ``listListings(userId, filter)``
- :meth:`PortfolioService.group_listings` -- ``groupListings(userId, groupName, listingIds)``

Requirements traceability:

- **7.1** -- adding a listing with a base price in ``0.01..999,999,999.99``, a
  valid currency code, and a resolvable market creates a canonical record
  storing the base price, the single currency, and the resolved market, and
  increments the user's active listing count by one.
- **7.2** -- an invalid base price, invalid currency code, or unresolvable market
  is rejected with a field-level error, leaving the active listing count and
  existing records unchanged.
- **7.3** -- an addition that would push the active listing count above the
  account-level ``maxListings`` setting is rejected, leaving the count and
  existing records unchanged.
- **7.4** -- grouping one or more listings under a name of ``1..100`` characters
  associates each listing with the named group and returns a confirmation
  identifying the group and the count of associated listings.
- **7.5** -- an empty or over-long group name is rejected, leaving existing group
  associations unchanged.
- **13.1** -- exactly one currency code is assigned to each listing (the base
  price and the listing currency must agree).

State is held in memory; the public contract is storage-agnostic so a persistent
operational store can be substituted later without changing callers.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from pricexpert.common import (
    UUID,
    CurrencyCode,
    ListingStatus,
    Money,
    new_uuid,
    parse_uuid,
)
from pricexpert.common.currency import InvalidCurrencyCodeError
from pricexpert.models import GeoLocation, Listing
from pricexpert.models.validators import (
    ValidationError,
    validate_non_empty_string,
    validate_positive_int,
    validate_positive_price,
    validate_single_currency,
)

# Accept either a parsed identifier or its string form at the service boundary.
IdLike = Union[UUID, str]

#: Inclusive bounds for a listing's base price (Requirements 7.1, 7.2). Amounts
#: are quantized to 2 decimal places by :class:`Money`, so ``0.01`` is the
#: smallest representable positive price.
BASE_PRICE_MIN = Decimal("0.01")
BASE_PRICE_MAX = Decimal("999999999.99")

#: Inclusive bounds for a group name length (Requirements 7.4, 7.5).
GROUP_NAME_MIN_LEN = 1
GROUP_NAME_MAX_LEN = 100


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class PortfolioError(Exception):
    """Base class for Portfolio Service errors that are not field-validation
    failures (those raise :class:`ValidationError`)."""


class ListingNotFoundError(PortfolioError):
    """Raised when a requested listing does not exist or is not owned by the user."""

    def __init__(self, listing_id: Union[str, UUID]) -> None:
        super().__init__(f"listing {listing_id!s} was not found")
        self.listing_id = listing_id


class ListingLimitExceededError(PortfolioError):
    """Raised when adding (or re-activating) a listing would exceed the
    account-level ``maxListings`` cap (Requirement 7.3)."""

    def __init__(self, *, current: int, limit: int) -> None:
        super().__init__(
            f"maxListings limit reached: {current} active listing(s) with a cap "
            f"of {limit}; adding another is not allowed"
        )
        self.current = current
        self.limit = limit


# ---------------------------------------------------------------------------
# Input / output value types
# ---------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class ListingDraft:
    """Input payload for :meth:`PortfolioService.add_listing`.

    The market is *not* supplied: it is resolved from ``location`` via the
    Market Data Service. ``currency`` may be a :class:`CurrencyCode` or its
    string code; it must agree with ``base_price``'s currency (Requirement 13.1).
    """

    title: str
    base_price: Money
    location: GeoLocation
    currency: Optional[Union[CurrencyCode, str]] = None
    min_stay_nights: int = 1
    status: ListingStatus = ListingStatus.ACTIVE
    external_refs: Tuple = ()


@dataclass(frozen=True, kw_only=True)
class ListingPatch:
    """Partial update for :meth:`PortfolioService.update_listing`.

    Only the non-``None`` fields are applied. Supplying ``location`` triggers a
    fresh market resolution; supplying ``base_price`` and/or ``currency``
    re-validates the base-price range and the single-currency invariant.
    """

    title: Optional[str] = None
    base_price: Optional[Money] = None
    currency: Optional[Union[CurrencyCode, str]] = None
    location: Optional[GeoLocation] = None
    min_stay_nights: Optional[int] = None
    status: Optional[ListingStatus] = None
    external_refs: Optional[Tuple] = None


@dataclass(frozen=True, kw_only=True)
class ListingFilter:
    """Optional filter for :meth:`PortfolioService.list_listings`."""

    status: Optional[ListingStatus] = None
    market_id: Optional[UUID] = None
    group_name: Optional[str] = None
    include_archived: bool = True


@dataclass(frozen=True)
class Page:
    """A page of listings returned by :meth:`PortfolioService.list_listings`."""

    items: Tuple[Listing, ...]
    total: int

    def __len__(self) -> int:  # pragma: no cover - convenience
        return len(self.items)


@dataclass(frozen=True)
class ListingGroup:
    """Confirmation returned by :meth:`PortfolioService.group_listings` (7.4)."""

    user_id: UUID
    name: str
    listing_ids: Tuple[UUID, ...]

    @property
    def count(self) -> int:
        """The number of listings associated with the group."""
        return len(self.listing_ids)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class PortfolioService:
    """Manages listings, grouping, and per-listing configuration.

    The Account and Market Data services are injected so the Portfolio Service
    can enforce the account-level listing cap and resolve markets without owning
    those concerns itself.
    """

    def __init__(self, account_service, market_data_service) -> None:
        if account_service is None:
            raise ValueError("account_service dependency is required")
        if market_data_service is None:
            raise ValueError("market_data_service dependency is required")
        self._accounts = account_service
        self._markets = market_data_service
        # Canonical listing records keyed by id.
        self._listings: Dict[UUID, Listing] = {}
        # user_id -> { group_name -> set(listing_id) } group memberships.
        self._groups: Dict[UUID, Dict[str, Set[UUID]]] = {}

    # ------------------------------------------------------------------
    # Add (Requirements 7.1, 7.2, 7.3, 13.1)
    # ------------------------------------------------------------------
    def add_listing(self, user_id: IdLike, draft: ListingDraft) -> Listing:
        """Create and store a canonical listing for ``user_id``.

        Validation happens *before* any state mutation so that a rejected
        addition leaves the active listing count and existing records unchanged
        (Requirements 7.2, 7.3).

        Raises:
            ValidationError: if the base price is outside
                ``0.01..999,999,999.99``, the currency code is invalid, the
                currency disagrees with the base price, or the market cannot be
                resolved (Requirement 7.2).
            ListingLimitExceededError: if the addition would exceed the
                account-level ``maxListings`` cap (Requirement 7.3).
        """
        if not isinstance(draft, ListingDraft):
            raise ValidationError("draft must be a ListingDraft", field="listing")

        owner = parse_uuid(user_id)
        # Reading account settings also confirms the user exists (it raises
        # UserNotFoundError otherwise) and yields the maxListings cap.
        settings = self._accounts.get_account_settings(owner)

        # --- field validation (Requirement 7.2) ---
        currency = self._resolve_currency(draft.currency, draft.base_price)
        self._validate_base_price(draft.base_price, currency)
        market_id = self._resolve_market(draft.location)

        # --- account-level cap (Requirement 7.3) ---
        # The new listing counts toward the cap only if it would be active
        # (anything other than ARCHIVED).
        if draft.status is not ListingStatus.ARCHIVED:
            current = self.active_listing_count(owner)
            if current + 1 > settings.max_listings:
                raise ListingLimitExceededError(
                    current=current, limit=settings.max_listings
                )

        # --- commit (Requirement 7.1, 13.1) ---
        listing = Listing(
            owner_id=owner,
            title=draft.title,
            market_id=market_id,
            base_price=draft.base_price,
            currency=currency,
            location=draft.location,
            external_refs=tuple(draft.external_refs),
            min_stay_nights=draft.min_stay_nights,
            status=draft.status,
        )
        self._listings[listing.id] = listing
        return listing

    # ------------------------------------------------------------------
    # Update (Requirements 7.2, 7.3, 13.1)
    # ------------------------------------------------------------------
    def update_listing(self, listing_id: IdLike, patch: ListingPatch) -> Listing:
        """Apply a partial update to a listing and return the updated record.

        All validation runs before the stored record is replaced, so a rejected
        update leaves the existing listing unchanged. Re-activating an archived
        listing is subject to the same ``maxListings`` cap as an addition
        (Requirement 7.3).
        """
        if not isinstance(patch, ListingPatch):
            raise ValidationError("patch must be a ListingPatch", field="patch")

        current = self._require_listing(listing_id)
        changes: Dict[str, object] = {}

        if patch.title is not None:
            changes["title"] = validate_non_empty_string(
                patch.title, field="title", max_length=500
            )

        # Determine the effective currency and base price for cross-validation.
        new_currency = current.currency
        if patch.currency is not None:
            new_currency = self._coerce_currency(patch.currency)
            changes["currency"] = new_currency

        if patch.base_price is not None:
            self._validate_base_price(patch.base_price, new_currency)
            changes["base_price"] = patch.base_price
        elif patch.currency is not None:
            # Currency changed without a new price: the existing price must still
            # be expressed in the (new) single currency (Requirement 13.1).
            validate_single_currency(
                current.base_price, expected=new_currency, field="currency"
            )

        if patch.location is not None:
            changes["location"] = patch.location
            changes["market_id"] = self._resolve_market(patch.location)

        if patch.min_stay_nights is not None:
            changes["min_stay_nights"] = validate_positive_int(
                patch.min_stay_nights, field="minStayNights", lower=1, upper=365
            )

        if patch.external_refs is not None:
            changes["external_refs"] = tuple(patch.external_refs)

        if patch.status is not None:
            if not isinstance(patch.status, ListingStatus):
                raise ValidationError("status must be a ListingStatus", field="status")
            # Re-activating an archived listing is gated by the cap (7.3).
            reactivating = (
                current.status is ListingStatus.ARCHIVED
                and patch.status is not ListingStatus.ARCHIVED
            )
            if reactivating:
                settings = self._accounts.get_account_settings(current.owner_id)
                # Count active listings other than this one.
                active_others = self.active_listing_count(current.owner_id)
                if active_others + 1 > settings.max_listings:
                    raise ListingLimitExceededError(
                        current=active_others, limit=settings.max_listings
                    )
            changes["status"] = patch.status

        if not changes:
            return current

        updated = dataclasses.replace(current, **changes)
        self._listings[updated.id] = updated
        return updated

    # ------------------------------------------------------------------
    # List (design listListings)
    # ------------------------------------------------------------------
    def list_listings(
        self, user_id: IdLike, filter: Optional[ListingFilter] = None
    ) -> Page:
        """Return the listings owned by ``user_id`` matching ``filter``.

        Results preserve insertion order for determinism. The optional
        :class:`ListingFilter` can restrict by status, market, group membership,
        and whether archived listings are included.
        """
        owner = parse_uuid(user_id)
        flt = filter or ListingFilter()

        group_members: Optional[Set[UUID]] = None
        if flt.group_name is not None:
            group_members = self._groups.get(owner, {}).get(flt.group_name, set())

        items: List[Listing] = []
        for listing in self._listings.values():
            if listing.owner_id != owner:
                continue
            if not flt.include_archived and listing.status is ListingStatus.ARCHIVED:
                continue
            if flt.status is not None and listing.status is not flt.status:
                continue
            if flt.market_id is not None and listing.market_id != flt.market_id:
                continue
            if group_members is not None and listing.id not in group_members:
                continue
            items.append(listing)

        return Page(items=tuple(items), total=len(items))

    # ------------------------------------------------------------------
    # Group (Requirements 7.4, 7.5)
    # ------------------------------------------------------------------
    def group_listings(
        self, user_id: IdLike, group_name: str, listing_ids: Sequence[IdLike]
    ) -> ListingGroup:
        """Associate one or more owned listings with a named group.

        On success returns a :class:`ListingGroup` identifying the group and the
        count of listings now associated with it (Requirement 7.4).

        Raises:
            ValidationError: if the group name is empty or longer than 100
                characters (Requirement 7.5), or if ``listing_ids`` is empty.
            ListingNotFoundError: if any id does not refer to a listing owned by
                the user. In every rejection case, existing group associations
                are left unchanged.
        """
        owner = parse_uuid(user_id)

        # Validate the group name first; an invalid name leaves associations
        # unchanged (Requirement 7.5).
        name = validate_non_empty_string(
            group_name, field="groupName", max_length=GROUP_NAME_MAX_LEN
        )

        ids = list(listing_ids)
        if not ids:
            raise ValidationError(
                "at least one listing must be supplied to group", field="listingIds"
            )

        # Resolve and ownership-check every listing before mutating, so a single
        # bad id rejects the whole operation without partial association.
        resolved: List[UUID] = []
        for raw in ids:
            lid = parse_uuid(raw)
            listing = self._listings.get(lid)
            if listing is None or listing.owner_id != owner:
                raise ListingNotFoundError(raw)
            resolved.append(lid)

        members = self._groups.setdefault(owner, {}).setdefault(name, set())
        members.update(resolved)

        return ListingGroup(
            user_id=owner,
            name=name,
            listing_ids=tuple(sorted(members, key=str)),
        )

    # ------------------------------------------------------------------
    # Queries / helpers
    # ------------------------------------------------------------------
    def get_listing(self, listing_id: IdLike) -> Listing:
        """Return a stored listing or raise :class:`ListingNotFoundError`."""
        return self._require_listing(listing_id)

    def active_listing_count(self, user_id: IdLike) -> int:
        """Return the number of non-archived listings owned by ``user_id``.

        This is the count enforced against the account-level ``maxListings`` cap
        (Requirements 7.1, 7.3)."""
        owner = parse_uuid(user_id)
        return sum(
            1
            for listing in self._listings.values()
            if listing.owner_id == owner and listing.status is not ListingStatus.ARCHIVED
        )

    # ------------------------------------------------------------------
    # Internal validation helpers
    # ------------------------------------------------------------------
    def _validate_base_price(self, base_price: Money, currency: CurrencyCode) -> None:
        """Validate the base price is Money, within bounds, and single-currency."""
        validate_positive_price(base_price, field="basePrice")
        if base_price.amount < BASE_PRICE_MIN or base_price.amount > BASE_PRICE_MAX:
            raise ValidationError(
                f"basePrice {base_price.amount} is outside the bounds "
                f"[{BASE_PRICE_MIN}, {BASE_PRICE_MAX}]",
                field="basePrice",
                bound=f"[{BASE_PRICE_MIN}, {BASE_PRICE_MAX}]",
            )
        # Single-currency invariant (Requirement 13.1).
        validate_single_currency(base_price, expected=currency, field="currency")

    def _resolve_currency(
        self,
        currency: Optional[Union[CurrencyCode, str]],
        base_price: Money,
    ) -> CurrencyCode:
        """Resolve the listing currency, defaulting to the base price currency."""
        if currency is None:
            if not isinstance(base_price, Money):
                raise ValidationError("basePrice must be Money", field="basePrice")
            return base_price.currency
        return self._coerce_currency(currency)

    @staticmethod
    def _coerce_currency(currency: Union[CurrencyCode, str]) -> CurrencyCode:
        """Coerce a currency input into a validated :class:`CurrencyCode`."""
        if isinstance(currency, CurrencyCode):
            return currency
        try:
            return CurrencyCode(currency)
        except InvalidCurrencyCodeError as exc:
            raise ValidationError(str(exc), field="currency") from exc

    def _resolve_market(self, location: GeoLocation) -> UUID:
        """Resolve a market for ``location`` via the Market Data Service.

        Any failure to resolve is surfaced as a field-level error on ``market``
        (Requirement 7.2)."""
        if location is None:
            raise ValidationError(
                "a location is required to resolve the listing's market",
                field="market",
            )
        try:
            market_id = self._markets.resolve_market(location)
        except ValidationError as exc:
            raise ValidationError(
                f"market could not be resolved: {exc.args[0]}", field="market"
            ) from exc
        except Exception as exc:  # defensive: any resolver failure -> field error
            raise ValidationError(
                f"market could not be resolved for the supplied location: {exc}",
                field="market",
            ) from exc
        if market_id is None:
            raise ValidationError(
                "market could not be resolved for the supplied location",
                field="market",
            )
        return market_id

    def _require_listing(self, listing_id: IdLike) -> Listing:
        """Resolve ``listing_id`` to a stored listing or raise."""
        try:
            lid = parse_uuid(listing_id)
        except Exception as exc:
            raise ListingNotFoundError(listing_id) from exc
        listing = self._listings.get(lid)
        if listing is None:
            raise ListingNotFoundError(listing_id)
        return listing


__all__ = [
    "PortfolioService",
    "ListingDraft",
    "ListingPatch",
    "ListingFilter",
    "Page",
    "ListingGroup",
    "PortfolioError",
    "ListingNotFoundError",
    "ListingLimitExceededError",
    "BASE_PRICE_MIN",
    "BASE_PRICE_MAX",
    "GROUP_NAME_MIN_LEN",
    "GROUP_NAME_MAX_LEN",
]
