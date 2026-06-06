"""Analytics & Dashboard Service (task 13.1).

Implements Component 7 from the design: serves market dashboards, revenue
reports, occupancy trends, and price-history visualizations to the web app.

Implemented operations (design ``AnalyticsService`` interface):

- :meth:`AnalyticsService.get_market_dashboard` -- ``getMarketDashboard(marketId, dateRange)``
- :meth:`AnalyticsService.get_revenue_report` -- ``getRevenueReport(userId, dateRange, grouping)``
- :meth:`AnalyticsService.get_occupancy_trend` -- ``getOccupancyTrend(listingId, dateRange)``
- :meth:`AnalyticsService.get_price_history` -- ``getPriceHistory(listingId, dateRange)``

Requirements traceability:

- **8.1** -- :meth:`get_market_dashboard` returns the per-date market metrics
  (median rate, occupancy rate, demand index) for the requested market/range by
  reading from the injected :class:`MarketDataService`.
- **8.2** -- :meth:`get_revenue_report` computes the derived KPIs **RevPAR**,
  **ADR**, and **occupancy %** for the requested date range and grouping from
  the user's listings and bookings.
- **8.4** -- :meth:`get_price_history` returns the recorded
  :class:`~pricexpert.models.NightlyPrice` values for a listing/range.
- **8.5** -- every read first checks the requesting user's
  ``marketAnalyticsEnabled`` toggle (via the injected Account Service) and
  rejects the request with :class:`AnalyticsDisabledError` when the toggle is
  ``false``.

Dependency injection
--------------------
The design wires this service to the operational/analytics stores. To keep the
service decoupled and testable, the constructor injects:

- an **Account Service** (to read ``AccountSettings`` and enforce the
  ``marketAnalyticsEnabled`` toggle for Requirement 8.5);
- a **Market Data Service** (to source market dashboards for Requirement 8.1); and
- an **analytics data source** -- any object satisfying
  :class:`AnalyticsDataSource` -- that supplies the user's listings, bookings,
  and recorded nightly prices used to compute revenue/occupancy/price-history.

A simple in-memory implementation (:class:`InMemoryAnalyticsRepository`) is
provided for wiring and tests; a persistent time-series-backed implementation
can be substituted without changing the service.

Note on signatures
-------------------
The design's ``getMarketDashboard``/``getOccupancyTrend``/``getPriceHistory``
declarations do not carry a ``userId``. Because Requirement 8.5 gates *every*
market-analytics request on the requesting user's settings, each method here
accepts the requesting ``user_id`` so the toggle can be enforced uniformly. This
is an additive, enforcement-only extension of the design contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pricexpert.common import (
    UUID,
    BookingStatus,
    CurrencyCode,
    Date,
    DateRange,
    Money,
    parse_uuid,
)
from pricexpert.common.money import CurrencyMismatchError
from pricexpert.models import (
    Booking,
    Listing,
    MarketMetrics,
    NightlyPrice,
    ValidationError,
)

# Accept either a parsed identifier or its string form at the service boundary.
IdLike = Union[UUID, str]

#: Quantum used when reporting an occupancy fraction in ``[0, 1]``. Four decimal
#: places keeps the value precise enough to render as a percentage with two
#: fractional digits.
_OCCUPANCY_QUANTUM = Decimal("0.0001")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class AnalyticsError(Exception):
    """Base class for Analytics Service errors that are not field-validation
    failures (those raise :class:`ValidationError`)."""


class AnalyticsDisabledError(AnalyticsError):
    """Raised when market analytics is disabled for the requesting user.

    Enforces Requirement 8.5: where ``marketAnalyticsEnabled`` is ``false`` in
    the user's :class:`~pricexpert.models.AccountSettings`, market-analytics
    requests are rejected.
    """

    def __init__(self, user_id: Union[str, UUID]) -> None:
        super().__init__(
            f"market analytics is disabled for user {user_id!s}; enable "
            "marketAnalytics in account settings to access analytics"
        )
        self.user_id = user_id


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------
class Grouping(str, Enum):
    """How a revenue report's KPIs are partitioned (design ``Grouping``).

    - ``TOTAL`` -- a single aggregate over all of the user's listings.
    - ``BY_LISTING`` -- one aggregate per listing (each in its own currency).
    - ``DAILY`` -- one aggregate per calendar date in the range.
    - ``MONTHLY`` -- one aggregate per calendar month in the range.
    """

    TOTAL = "TOTAL"
    BY_LISTING = "BY_LISTING"
    DAILY = "DAILY"
    MONTHLY = "MONTHLY"


# ---------------------------------------------------------------------------
# Analytics data source (listings, bookings, recorded prices)
# ---------------------------------------------------------------------------
class AnalyticsDataSource(ABC):
    """Read-only source of the records the Analytics Service reports on.

    Implementations expose the user's listings (for currency and available-room
    accounting), the bookings that realize revenue/occupancy, and the recorded
    nightly prices for price-history. The service treats this as the analytics
    store from the design.
    """

    @abstractmethod
    def get_listings_for_user(self, user_id: UUID) -> Sequence[Listing]:
        """Return the listings owned by ``user_id``."""

    @abstractmethod
    def get_bookings(self, listing_id: UUID, date_range: DateRange) -> Sequence[Booking]:
        """Return bookings for ``listing_id`` that may overlap ``date_range``."""

    @abstractmethod
    def get_nightly_prices(
        self, listing_id: UUID, date_range: DateRange
    ) -> Sequence[NightlyPrice]:
        """Return recorded nightly prices for ``listing_id`` within ``date_range``."""


class InMemoryAnalyticsRepository(AnalyticsDataSource):
    """A simple in-memory :class:`AnalyticsDataSource` for wiring and tests.

    Records are added explicitly; reads are filtered by owner/listing and date
    range. This is storage-agnostic glue: a persistent, time-series-backed
    implementation can replace it without changing the service.
    """

    def __init__(self) -> None:
        self._listings: Dict[UUID, Listing] = {}
        self._bookings: Dict[UUID, List[Booking]] = {}
        self._prices: Dict[UUID, List[NightlyPrice]] = {}

    # -- population ----------------------------------------------------------
    def add_listing(self, listing: Listing) -> None:
        """Register a listing so it counts toward its owner's reports."""
        if not isinstance(listing, Listing):
            raise ValidationError("listing must be a Listing", field="listing")
        self._listings[listing.id] = listing

    def add_booking(self, booking: Booking) -> None:
        """Record a booking against its listing."""
        if not isinstance(booking, Booking):
            raise ValidationError("booking must be a Booking", field="booking")
        self._bookings.setdefault(booking.listing_id, []).append(booking)

    def add_nightly_price(self, price: NightlyPrice) -> None:
        """Record a computed nightly price against its listing."""
        if not isinstance(price, NightlyPrice):
            raise ValidationError("price must be a NightlyPrice", field="price")
        self._prices.setdefault(price.listing_id, []).append(price)

    def add_nightly_prices(self, prices: Iterable[NightlyPrice]) -> None:
        """Record several nightly prices."""
        for price in prices:
            self.add_nightly_price(price)

    # -- reads ---------------------------------------------------------------
    def get_listings_for_user(self, user_id: UUID) -> Sequence[Listing]:
        return tuple(
            listing
            for listing in self._listings.values()
            if listing.owner_id == user_id
        )

    def get_bookings(self, listing_id: UUID, date_range: DateRange) -> Sequence[Booking]:
        results = [
            booking
            for booking in self._bookings.get(listing_id, ())
            if _booking_overlaps_range(booking, date_range)
        ]
        return tuple(results)

    def get_nightly_prices(
        self, listing_id: UUID, date_range: DateRange
    ) -> Sequence[NightlyPrice]:
        results = [
            price
            for price in self._prices.get(listing_id, ())
            if date_range.contains(price.date)
        ]
        return tuple(results)


# ---------------------------------------------------------------------------
# Result value types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketDashboard:
    """Per-date market metrics for a market and range (Requirement 8.1)."""

    market_id: UUID
    date_range: DateRange
    metrics: Tuple[MarketMetrics, ...]

    @property
    def average_occupancy(self) -> Decimal:
        """Mean occupancy rate across the available dates (``0`` when empty)."""
        return _mean_index([m.occupancy_rate for m in self.metrics])

    @property
    def average_demand_index(self) -> Decimal:
        """Mean demand index across the available dates (``0`` when empty)."""
        return _mean_index([m.demand_index for m in self.metrics])


@dataclass(frozen=True)
class RevenueKPIs:
    """Derived revenue KPIs for one report group (Requirement 8.2).

    ``occupancy`` is a fraction in ``[0, 1]``. By construction
    ``revpar == adr * occupancy`` (within rounding): RevPAR is revenue per
    available room-night, ADR is revenue per sold room-night, and occupancy is
    sold / available.
    """

    revpar: Money
    adr: Money
    occupancy: Decimal
    nights_sold: int
    available_nights: int
    revenue: Money

    @property
    def occupancy_percent(self) -> Decimal:
        """Occupancy expressed as a 0..100 percentage."""
        return (self.occupancy * Decimal(100)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )


@dataclass(frozen=True)
class RevenueGroup:
    """One partition of a revenue report (e.g. a listing, day, or month)."""

    key: str
    label: str
    kpis: RevenueKPIs


@dataclass(frozen=True)
class RevenueReport:
    """A revenue report broken down by the requested grouping (Requirement 8.2)."""

    user_id: UUID
    date_range: DateRange
    grouping: Grouping
    groups: Tuple[RevenueGroup, ...]


@dataclass(frozen=True)
class OccupancyPoint:
    """Occupancy for a single listing on a single date (1 occupied, 0 vacant)."""

    date: Date
    occupied: bool

    @property
    def occupancy(self) -> Decimal:
        """``1`` when the night is occupied, otherwise ``0``."""
        return Decimal(1) if self.occupied else Decimal(0)


@dataclass(frozen=True)
class OccupancySeries:
    """A per-date occupancy trend for a listing over a range."""

    listing_id: UUID
    date_range: DateRange
    points: Tuple[OccupancyPoint, ...]

    @property
    def occupancy_rate(self) -> Decimal:
        """The fraction of nights in the range that are occupied (``[0, 1]``)."""
        if not self.points:
            return Decimal(0)
        occupied = sum(1 for point in self.points if point.occupied)
        return (Decimal(occupied) / Decimal(len(self.points))).quantize(
            _OCCUPANCY_QUANTUM, rounding=ROUND_HALF_UP
        )


@dataclass(frozen=True)
class PriceHistory:
    """The recorded nightly prices for a listing over a range (Requirement 8.4)."""

    listing_id: UUID
    date_range: DateRange
    prices: Tuple[NightlyPrice, ...]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _booking_overlaps_range(booking: Booking, date_range: DateRange) -> bool:
    """Return ``True`` if a booking occupies any date in the inclusive range.

    A booking occupies the nights ``[check_in, check_out)`` (checkout exclusive).
    """
    # Overlap exists when the booking's occupied span intersects the range.
    return booking.check_in <= date_range.end and (
        booking.check_out - Date.resolution
    ) >= date_range.start


def _booking_nights_in_dates(booking: Booking, dates: Iterable[Date]) -> int:
    """Count how many of ``dates`` fall within the booking's occupied nights."""
    return sum(1 for d in dates if booking.check_in <= d < booking.check_out)


def _mean_index(values: Sequence[Decimal]) -> Decimal:
    """Return the mean of indices, quantized to 2 dp (``0`` for an empty input)."""
    if not values:
        return Decimal(0)
    total = sum(values, Decimal(0))
    mean = total / Decimal(len(values))
    return mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class AnalyticsService:
    """Serves dashboards, revenue reports, occupancy trends, and price history.

    The Account Service, Market Data Service, and an analytics data source are
    injected so the service can enforce the per-user analytics toggle, source
    market dashboards, and read the records it reports on without owning those
    concerns itself.
    """

    def __init__(self, account_service, market_data_service, data_source) -> None:
        if account_service is None:
            raise ValueError("account_service dependency is required")
        if market_data_service is None:
            raise ValueError("market_data_service dependency is required")
        if data_source is None:
            raise ValueError("data_source dependency is required")
        self._accounts = account_service
        self._markets = market_data_service
        self._data = data_source

    # ------------------------------------------------------------------
    # Market dashboard (Requirements 8.1, 8.5)
    # ------------------------------------------------------------------
    def get_market_dashboard(
        self, user_id: IdLike, market_id: UUID, date_range: DateRange
    ) -> MarketDashboard:
        """Return per-date market metrics for ``market_id`` over ``date_range``.

        The metrics include each date's median rate, occupancy rate, and demand
        index (Requirement 8.1). Raises :class:`AnalyticsDisabledError` if the
        requesting user has market analytics disabled (Requirement 8.5).
        """
        self._require_analytics_enabled(user_id)
        date_range = self._require_range(date_range)
        metrics = tuple(self._markets.get_market_metrics(market_id, date_range))
        return MarketDashboard(
            market_id=market_id, date_range=date_range, metrics=metrics
        )

    # ------------------------------------------------------------------
    # Revenue report (Requirements 8.2, 8.5)
    # ------------------------------------------------------------------
    def get_revenue_report(
        self,
        user_id: IdLike,
        date_range: DateRange,
        grouping: Grouping = Grouping.TOTAL,
    ) -> RevenueReport:
        """Return derived revenue KPIs (RevPAR, ADR, occupancy %) for the user.

        KPIs are computed from the user's listings (for available room-nights and
        currency) and their confirmed bookings (for sold nights and realized
        revenue), partitioned by ``grouping`` (Requirement 8.2). Raises
        :class:`AnalyticsDisabledError` when analytics is disabled
        (Requirement 8.5).
        """
        uid = self._require_analytics_enabled(user_id)
        date_range = self._require_range(date_range)
        if not isinstance(grouping, Grouping):
            raise ValidationError("grouping must be a Grouping", field="grouping")

        listings = list(self._data.get_listings_for_user(uid))
        bookings_by_listing = {
            listing.id: [
                booking
                for booking in self._data.get_bookings(listing.id, date_range)
                if booking.status is BookingStatus.CONFIRMED
            ]
            for listing in listings
        }

        if grouping is Grouping.BY_LISTING:
            groups = self._groups_by_listing(listings, bookings_by_listing, date_range)
        elif grouping is Grouping.DAILY:
            groups = self._groups_by_period(
                listings, bookings_by_listing, date_range, monthly=False
            )
        elif grouping is Grouping.MONTHLY:
            groups = self._groups_by_period(
                listings, bookings_by_listing, date_range, monthly=True
            )
        else:  # Grouping.TOTAL
            groups = self._group_total(listings, bookings_by_listing, date_range)

        return RevenueReport(
            user_id=uid,
            date_range=date_range,
            grouping=grouping,
            groups=tuple(groups),
        )

    # ------------------------------------------------------------------
    # Occupancy trend (Requirements 8.2, 8.5)
    # ------------------------------------------------------------------
    def get_occupancy_trend(
        self, user_id: IdLike, listing_id: IdLike, date_range: DateRange
    ) -> OccupancySeries:
        """Return a per-date occupancy trend for a listing over the range.

        Each point reports whether the listing is occupied on that night, derived
        from its confirmed bookings. Raises :class:`AnalyticsDisabledError` when
        analytics is disabled (Requirement 8.5).
        """
        self._require_analytics_enabled(user_id)
        date_range = self._require_range(date_range)
        lid = parse_uuid(listing_id)

        bookings = [
            booking
            for booking in self._data.get_bookings(lid, date_range)
            if booking.status is BookingStatus.CONFIRMED
        ]
        occupied_dates = {
            d
            for booking in bookings
            for d in date_range.dates()
            if booking.check_in <= d < booking.check_out
        }
        points = tuple(
            OccupancyPoint(date=d, occupied=d in occupied_dates)
            for d in date_range.dates()
        )
        return OccupancySeries(listing_id=lid, date_range=date_range, points=points)

    # ------------------------------------------------------------------
    # Price history (Requirements 8.4, 8.5)
    # ------------------------------------------------------------------
    def get_price_history(
        self, user_id: IdLike, listing_id: IdLike, date_range: DateRange
    ) -> PriceHistory:
        """Return the recorded nightly prices for a listing over the range.

        Prices are returned in ascending date order (Requirement 8.4). Raises
        :class:`AnalyticsDisabledError` when analytics is disabled
        (Requirement 8.5).
        """
        self._require_analytics_enabled(user_id)
        date_range = self._require_range(date_range)
        lid = parse_uuid(listing_id)

        prices = sorted(
            self._data.get_nightly_prices(lid, date_range),
            key=lambda price: (price.date, price.computed_at),
        )
        return PriceHistory(
            listing_id=lid, date_range=date_range, prices=tuple(prices)
        )

    # ------------------------------------------------------------------
    # Revenue grouping helpers
    # ------------------------------------------------------------------
    def _group_total(
        self,
        listings: Sequence[Listing],
        bookings_by_listing: Dict[UUID, List[Booking]],
        date_range: DateRange,
    ) -> List[RevenueGroup]:
        if not listings:
            return []
        currency = self._report_currency(listings)
        dates = list(date_range.dates())
        kpis = self._kpis_for_dates(
            listings, bookings_by_listing, dates, currency
        )
        return [RevenueGroup(key="TOTAL", label="All listings", kpis=kpis)]

    def _groups_by_listing(
        self,
        listings: Sequence[Listing],
        bookings_by_listing: Dict[UUID, List[Booking]],
        date_range: DateRange,
    ) -> List[RevenueGroup]:
        dates = list(date_range.dates())
        groups: List[RevenueGroup] = []
        for listing in listings:
            kpis = self._kpis_for_dates(
                [listing], bookings_by_listing, dates, listing.currency
            )
            groups.append(
                RevenueGroup(key=str(listing.id), label=listing.title, kpis=kpis)
            )
        return groups

    def _groups_by_period(
        self,
        listings: Sequence[Listing],
        bookings_by_listing: Dict[UUID, List[Booking]],
        date_range: DateRange,
        *,
        monthly: bool,
    ) -> List[RevenueGroup]:
        if not listings:
            return []
        currency = self._report_currency(listings)

        # Partition the range's dates into ordered buckets, preserving order.
        buckets: "Dict[str, List[Date]]" = {}
        labels: Dict[str, str] = {}
        for d in date_range.dates():
            if monthly:
                key = f"{d.year:04d}-{d.month:02d}"
                labels[key] = key
            else:
                key = d.isoformat()
                labels[key] = key
            buckets.setdefault(key, []).append(d)

        groups: List[RevenueGroup] = []
        for key, dates in buckets.items():
            kpis = self._kpis_for_dates(
                listings, bookings_by_listing, dates, currency
            )
            groups.append(RevenueGroup(key=key, label=labels[key], kpis=kpis))
        return groups

    def _kpis_for_dates(
        self,
        listings: Sequence[Listing],
        bookings_by_listing: Dict[UUID, List[Booking]],
        dates: Sequence[Date],
        currency: CurrencyCode,
    ) -> RevenueKPIs:
        """Compute RevPAR, ADR, and occupancy for a set of listings over ``dates``."""
        available_nights = len(listings) * len(dates)
        nights_sold = 0
        revenue = Money.zero(currency)

        for listing in listings:
            for booking in bookings_by_listing.get(listing.id, ()):
                nights = _booking_nights_in_dates(booking, dates)
                if nights == 0:
                    continue
                nights_sold += nights
                try:
                    revenue = revenue + booking.nightly_rate.scale(nights)
                except CurrencyMismatchError as exc:
                    # A booking whose currency differs from the report currency
                    # would violate the single-currency invariant (13.x).
                    raise ValidationError(
                        f"cannot aggregate revenue across currencies: {exc}",
                        field="currency",
                    ) from exc

        if nights_sold > 0:
            adr = Money(revenue.amount / Decimal(nights_sold), currency)
        else:
            adr = Money.zero(currency)

        if available_nights > 0:
            revpar = Money(revenue.amount / Decimal(available_nights), currency)
            occupancy = (Decimal(nights_sold) / Decimal(available_nights)).quantize(
                _OCCUPANCY_QUANTUM, rounding=ROUND_HALF_UP
            )
        else:
            revpar = Money.zero(currency)
            occupancy = Decimal(0)

        return RevenueKPIs(
            revpar=revpar,
            adr=adr,
            occupancy=occupancy,
            nights_sold=nights_sold,
            available_nights=available_nights,
            revenue=revenue,
        )

    @staticmethod
    def _report_currency(listings: Sequence[Listing]) -> CurrencyCode:
        """Return the single currency shared by ``listings``.

        Aggregating revenue across listings in different currencies would break
        the currency-consistency invariant, so a mixed set is rejected.
        """
        currencies = {listing.currency for listing in listings}
        if len(currencies) > 1:
            raise ValidationError(
                "cannot aggregate revenue across listings with differing "
                f"currencies: {sorted(str(c) for c in currencies)}",
                field="currency",
            )
        return next(iter(currencies))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _require_analytics_enabled(self, user_id: IdLike) -> UUID:
        """Resolve the user and enforce the ``marketAnalyticsEnabled`` toggle.

        Raises:
            AnalyticsDisabledError: if market analytics is disabled for the user
                (Requirement 8.5). Propagates the Account Service's
                ``UserNotFoundError`` if the user does not exist.
        """
        uid = parse_uuid(user_id)
        if not self._accounts.is_feature_enabled(uid, "marketAnalytics"):
            raise AnalyticsDisabledError(uid)
        return uid

    @staticmethod
    def _require_range(date_range: DateRange) -> DateRange:
        if not isinstance(date_range, DateRange):
            raise ValidationError("date_range must be a DateRange", field="date_range")
        return date_range


__all__ = [
    "AnalyticsService",
    "AnalyticsDataSource",
    "InMemoryAnalyticsRepository",
    "Grouping",
    "MarketDashboard",
    "RevenueReport",
    "RevenueGroup",
    "RevenueKPIs",
    "OccupancySeries",
    "OccupancyPoint",
    "PriceHistory",
    "AnalyticsError",
    "AnalyticsDisabledError",
]
