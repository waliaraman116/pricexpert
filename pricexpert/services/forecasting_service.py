"""Demand Forecasting Service (task 7.1).

Implements Component 3 from the design: produces a per-date demand index and a
demand-driven base price recommendation for a listing, combining listing-level
booking history, market-level signals, seasonality, day-of-week patterns,
booking lead time, and local events.

Implemented operations (design ``ForecastingService`` interface):

- :meth:`ForecastingService.forecast_demand` -- ``forecastDemand(listingId, dateRange)``
  returns a :class:`DemandForecast` whose per-date ``Demand_Index`` is a numeric
  value in the closed range ``[0, 1]`` rounded to 2 decimal places (Requirement
  5.1), computed from all six input factors (Requirement 5.2).
- :meth:`ForecastingService.recommend_base_price` -- ``recommendBasePrice(listingId, dateRange)``
  maps each date's demand index to a recommended base price derived from the
  listing base price and market elasticity, ``>= 0.00`` and within the listing's
  configured min/max bounds when such bounds are defined (Requirement 5.3).

Low-confidence fallback (Requirements 5.4 and 5.7):

- When fresh market data is unavailable for a market/date, the forecast for that
  date is produced from listing-level history and seasonality baselines and the
  confidence flag is set to ``LOW`` (Requirement 5.4).
- When the listing has fewer than :data:`MIN_HISTORY_DAYS` days of booking
  history, the forecast is produced from market-level signals and seasonality
  baselines and the confidence flag is set to ``LOW`` (Requirement 5.7).

Separation of concerns / task boundary
--------------------------------------
The numeric *computation* of forecasts and recommendations (task 7.1) and the
*input validation* layered on top of it (task 7.2) are kept distinct. Request
resolution and validation both flow through the single seam
:meth:`ForecastingService._prepare`, which rejects invalid date ranges (start
before today, end before start, span outside 1..365; Requirement 5.5) and
non-existent listings (Requirement 5.6) *before* any ``Demand_Index`` is
computed -- so a rejected request never yields a partial forecast. The numeric
computation lives in the pure helpers :meth:`_demand_index_for_date` and
:meth:`_recommended_price`, which take already-resolved, already-validated inputs
and therefore stay independent of how requests are validated.

Dependencies are injected so the service stays decoupled and testable:

- a *listing provider* (``get_listing(listing_id) -> Listing`` or a callable) to
  resolve the listing's base price, currency, and market;
- the *Market Data Service* (``get_market_metrics(market_id, date_range)``) for
  market-level signals; and
- an optional *booking-history provider* and *rule-bounds provider* for
  listing-level history and the listing's configured price bounds.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from typing import (
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

from pricexpert.common import (
    MAX_RANGE_DAYS,
    UUID,
    BookingStatus,
    Date,
    DateRange,
    Money,
    parse_uuid,
)
from pricexpert.models import Booking, Listing, MarketMetrics
from pricexpert.models.validators import ValidationError

# ---------------------------------------------------------------------------
# Tunable model constants
# ---------------------------------------------------------------------------

#: Quantum used to round a demand index to 2 decimal places (Requirement 5.1).
_INDEX_QUANTUM = Decimal("0.01")

#: Closed range for a normalized demand index.
_DEMAND_MIN = Decimal("0")
_DEMAND_MAX = Decimal("1")

#: Neutral baseline demand used when no listing/market signal is available
#: (seasonality baseline fallback, Requirements 5.4/5.7).
_BASELINE_DEMAND = Decimal("0.5")

#: Relative weights for blending the available demand signals. When only one
#: signal is present it is used on its own; when both are present they are
#: combined as a weighted mean.
_WEIGHT_HISTORY = Decimal("0.5")
_WEIGHT_MARKET = Decimal("0.5")

#: Minimum number of days of booking history required before the listing-level
#: history signal is trusted; below this the forecast falls back to market and
#: seasonality baselines and is flagged low-confidence (Requirement 5.7).
MIN_HISTORY_DAYS = 30

#: Trailing window (in days, ending "today") over which historical occupancy is
#: measured from the listing's confirmed bookings.
_HISTORY_WINDOW_DAYS = 365

#: Default market price elasticity used to map a demand index to a recommended
#: base price. At demand ``0.5`` the recommendation equals the listing base
#: price; higher demand raises it and lower demand lowers it. Centralised here so
#: the elasticity is defined in one place and can be overridden per service.
DEFAULT_ELASTICITY = Decimal("0.5")

#: Demand level treated as "neutral" (recommendation == base price).
_NEUTRAL_DEMAND = Decimal("0.5")

#: Additive day-of-week adjustment for nights that fall on a configured weekend
#: night (Friday/Saturday), reflecting higher weekend booking pressure.
_WEEKEND_DOW_LIFT = Decimal("0.08")
_WEEKEND_WEEKDAYS = frozenset({4, 5})  # Mon=0 .. Fri=4, Sat=5

#: Deterministic month-of-year seasonality curve (1=Jan .. 12=Dec), expressed as
#: an additive adjustment to the demand index. Northern-hemisphere style: summer
#: and the December holidays peak, deep winter/shoulder months dip.
_SEASONALITY_BY_MONTH: Dict[int, Decimal] = {
    1: Decimal("-0.10"),
    2: Decimal("-0.08"),
    3: Decimal("-0.02"),
    4: Decimal("0.00"),
    5: Decimal("0.03"),
    6: Decimal("0.08"),
    7: Decimal("0.10"),
    8: Decimal("0.10"),
    9: Decimal("0.04"),
    10: Decimal("0.00"),
    11: Decimal("-0.04"),
    12: Decimal("0.06"),
}

#: Maximum total additive lift contributed by overlapping local events for a date.
_MAX_EVENT_LIFT = Decimal("0.30")


# ---------------------------------------------------------------------------
# Errors (task 7.2)
# ---------------------------------------------------------------------------
class ForecastError(Exception):
    """Base class for Demand Forecasting Service errors.

    Forecast input validation (task 7.2) raises either this hierarchy or the
    shared :class:`~pricexpert.models.validators.ValidationError`:

    - An invalid date range -- start before today, end before start, or a span
      outside ``1..365`` days -- raises ``ValidationError`` with ``field`` set to
      ``"dateRange"`` (Requirement 5.5).
    - A request for a listing that does not exist raises
      :class:`ForecastListingNotFoundError` (Requirement 5.6).

    In both cases the error is raised from the :meth:`ForecastingService._prepare`
    seam *before* any ``Demand_Index`` values are computed, so a rejected request
    never yields a partial forecast or recommendation.
    """


class ForecastListingNotFoundError(ForecastError):
    """Raised when a forecast is requested for a listing that does not exist.

    Satisfies Requirement 5.6: the service rejects the request and returns an
    error indication that the listing was not found, producing no ``Demand_Index``
    values. A listing is treated as non-existent when the injected listing
    provider returns ``None`` or signals failure by raising.
    """


# ---------------------------------------------------------------------------
# Confidence flag
# ---------------------------------------------------------------------------
class ConfidenceLevel(str, Enum):
    """Confidence attached to a forecast/recommendation.

    ``LOW`` is set whenever fresh market data is unavailable for a date
    (Requirement 5.4) or the listing has fewer than :data:`MIN_HISTORY_DAYS`
    days of booking history (Requirement 5.7); otherwise ``HIGH``.
    """

    HIGH = "HIGH"
    LOW = "LOW"


# ---------------------------------------------------------------------------
# Provider protocols (duck-typed; callables are also accepted)
# ---------------------------------------------------------------------------
@runtime_checkable
class ListingProvider(Protocol):
    """Anything able to resolve a :class:`Listing` by id (e.g. Portfolio Service)."""

    def get_listing(self, listing_id: UUID) -> Listing:  # pragma: no cover - protocol
        ...


@runtime_checkable
class BookingHistoryProvider(Protocol):
    """Anything able to return a listing's historical bookings."""

    def get_booking_history(
        self, listing_id: UUID
    ) -> Sequence[Booking]:  # pragma: no cover - protocol
        ...


# A listing provider may be the protocol object or a bare callable.
ListingProviderLike = Union[ListingProvider, Callable[[UUID], Listing]]
BookingHistoryProviderLike = Union[
    BookingHistoryProvider, Callable[[UUID], Sequence[Booking]]
]
#: Returns the listing's configured ``(min_price, max_price)`` bounds, or ``None``.
RuleBoundsProviderLike = Callable[[UUID], Optional[Tuple[Money, Money]]]
ClockLike = Callable[[], Date]

# Accept either a parsed identifier or its string form at the service boundary.
IdLike = Union[UUID, str]


# ---------------------------------------------------------------------------
# Output value types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DemandPoint:
    """A single date's forecasted demand index and its confidence flag."""

    date: Date
    demand_index: Decimal
    confidence: ConfidenceLevel


@dataclass(frozen=True)
class DemandForecast:
    """Per-date demand forecast for a listing over a date range.

    ``confidence`` is the overall flag: ``LOW`` if any contributing date is low
    confidence, otherwise ``HIGH`` (Requirements 5.4, 5.7).
    """

    listing_id: UUID
    date_range: DateRange
    points: Tuple[DemandPoint, ...]
    confidence: ConfidenceLevel

    def index_for(self, date: Date) -> Optional[Decimal]:
        """Return the demand index for ``date``, or ``None`` if not in the range."""
        for point in self.points:
            if point.date == date:
                return point.demand_index
        return None


@dataclass(frozen=True)
class PriceRecommendation:
    """A demand-driven recommended base price for a listing on a date.

    ``recommended_base_price`` is ``>= 0.00`` and, where the listing has
    configured min/max bounds, lies within them (Requirement 5.3).
    """

    listing_id: UUID
    date: Date
    demand_index: Decimal
    recommended_base_price: Money
    confidence: ConfidenceLevel


# ---------------------------------------------------------------------------
# Internal request context (the seam task 7.2 can wrap)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _ForecastContext:
    """Already-resolved inputs needed to compute a forecast for a request."""

    listing: Listing
    date_range: DateRange
    today: Date
    history_occupancy: Decimal
    history_is_sufficient: bool
    metrics_by_date: Dict[Date, MarketMetrics]


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class ForecastingService:
    """Computes per-date demand indices and demand-driven base price recommendations."""

    def __init__(
        self,
        *,
        market_data_service,
        listing_provider: ListingProviderLike,
        booking_history_provider: Optional[BookingHistoryProviderLike] = None,
        rule_bounds_provider: Optional[RuleBoundsProviderLike] = None,
        elasticity: Decimal = DEFAULT_ELASTICITY,
        clock: Optional[ClockLike] = None,
    ) -> None:
        if market_data_service is None:
            raise ValueError("market_data_service dependency is required")
        if listing_provider is None:
            raise ValueError("listing_provider dependency is required")
        self._markets = market_data_service
        self._listing_provider = listing_provider
        self._booking_history_provider = booking_history_provider
        self._rule_bounds_provider = rule_bounds_provider
        self._elasticity = Decimal(elasticity)
        self._clock: ClockLike = clock or _dt.date.today

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def forecast_demand(self, listing_id: IdLike, date_range: DateRange) -> DemandForecast:
        """Forecast a per-date demand index for a listing over ``date_range``.

        Each date's index is a :class:`~decimal.Decimal` in the closed range
        ``[0, 1]`` rounded to 2 decimal places (Requirement 5.1), blending the
        listing's historical occupancy, market-level signals, a month-of-year
        seasonality curve, a day-of-week weekend lift, a booking lead-time
        factor, and any local events for the date (Requirement 5.2). Dates with
        no fresh market data, and every date when listing history is thin, are
        flagged low confidence (Requirements 5.4, 5.7).
        """
        ctx = self._prepare(listing_id, date_range)
        points: List[DemandPoint] = []
        any_low = False
        for date in ctx.date_range.dates():
            index, confidence = self._demand_index_for_date(date, ctx)
            if confidence is ConfidenceLevel.LOW:
                any_low = True
            points.append(DemandPoint(date=date, demand_index=index, confidence=confidence))
        overall = ConfidenceLevel.LOW if any_low else ConfidenceLevel.HIGH
        return DemandForecast(
            listing_id=ctx.listing.id,
            date_range=ctx.date_range,
            points=tuple(points),
            confidence=overall,
        )

    def recommend_base_price(
        self, listing_id: IdLike, date_range: DateRange
    ) -> List[PriceRecommendation]:
        """Map a demand forecast to a recommended base price per date.

        The recommendation is derived from the listing base price and the market
        elasticity: at the neutral demand level it equals the base price, higher
        demand raises it and lower demand lowers it. Each result is non-negative
        and, when the listing has configured min/max bounds, clamped within them
        (Requirement 5.3). Confidence is carried through from the forecast.
        """
        ctx = self._prepare(listing_id, date_range)
        bounds = self._resolve_bounds(ctx.listing)
        recommendations: List[PriceRecommendation] = []
        for date in ctx.date_range.dates():
            index, confidence = self._demand_index_for_date(date, ctx)
            price = self._recommended_price(ctx.listing.base_price, index, bounds)
            recommendations.append(
                PriceRecommendation(
                    listing_id=ctx.listing.id,
                    date=date,
                    demand_index=index,
                    recommended_base_price=price,
                    confidence=confidence,
                )
            )
        return recommendations

    # ------------------------------------------------------------------
    # Request preparation seam (task 7.2 layers validation around this)
    # ------------------------------------------------------------------
    def _prepare(self, listing_id: IdLike, date_range: DateRange) -> _ForecastContext:
        """Resolve everything the computation needs for a request.

        This is the single seam through which a request is turned into resolved
        inputs, and the place where task 7.2 input validation runs. Before any
        ``Demand_Index`` is computed it rejects invalid date ranges (start before
        today, end before start, span outside ``1..365``; Requirement 5.5) and
        non-existent listings (Requirement 5.6). The numeric helpers below are
        therefore only ever reached with validated, resolved inputs.
        """
        if not isinstance(date_range, DateRange):
            raise TypeError("date_range must be a DateRange")
        today = self._clock()
        self._validate_date_range(date_range, today)
        listing = self._resolve_listing(listing_id)
        bookings = self._resolve_bookings(listing.id)
        history_occupancy, history_is_sufficient = self._summarize_history(bookings, today)
        metrics_by_date = self._resolve_market_metrics(listing.market_id, date_range)
        return _ForecastContext(
            listing=listing,
            date_range=date_range,
            today=today,
            history_occupancy=history_occupancy,
            history_is_sufficient=history_is_sufficient,
            metrics_by_date=metrics_by_date,
        )

    @staticmethod
    def _validate_date_range(date_range: DateRange, today: Date) -> None:
        """Validate a forecast date range against Requirement 5.5.

        Rejects ranges whose end is before the start, whose start is before
        ``today``, or whose span falls outside ``1..365`` days, raising a
        :class:`ValidationError` (``field="dateRange"``) before any
        ``Demand_Index`` values are produced.
        """
        start = date_range.start
        end = date_range.end
        # ``end < start`` cannot occur for a constructed DateRange, but the rule
        # is enforced explicitly so it holds regardless of how the range arrives.
        if end < start:
            raise ValidationError(
                f"date range end {end.isoformat()} is before start "
                f"{start.isoformat()}",
                field="dateRange",
                bound="end >= start",
            )
        if start < today:
            raise ValidationError(
                f"date range start {start.isoformat()} is before today "
                f"{today.isoformat()}",
                field="dateRange",
                bound="start >= today",
            )
        span = date_range.length
        if span < 1 or span > MAX_RANGE_DAYS:
            raise ValidationError(
                f"date range span {span} is outside the bounds "
                f"[1, {MAX_RANGE_DAYS}]",
                field="dateRange",
                bound=f"[1, {MAX_RANGE_DAYS}]",
            )

    # ------------------------------------------------------------------
    # Dependency resolution helpers
    # ------------------------------------------------------------------
    def _resolve_listing(self, listing_id: IdLike) -> Listing:
        """Resolve the listing via the injected provider (callable or object).

        A listing is treated as non-existent (Requirement 5.6) when the provider
        returns ``None`` or signals failure by raising; either way a
        :class:`ForecastListingNotFoundError` is raised so callers get a clear,
        specific "listing not found" indication. A genuinely misconfigured
        provider (not callable, or returning a non-``Listing`` value) still raises
        ``TypeError`` rather than being masked as a missing listing.
        """
        parse_uuid(listing_id)  # normalise/validate the id shape early
        provider = self._listing_provider
        if hasattr(provider, "get_listing"):
            getter = provider.get_listing
        elif callable(provider):
            getter = provider
        else:  # pragma: no cover - defensive
            raise TypeError("listing_provider must expose get_listing or be callable")
        try:
            listing = getter(listing_id)
        except ForecastListingNotFoundError:
            raise
        except Exception as exc:  # provider could not resolve the listing
            raise ForecastListingNotFoundError(
                f"listing {listing_id} was not found"
            ) from exc
        if listing is None:
            raise ForecastListingNotFoundError(f"listing {listing_id} was not found")
        if not isinstance(listing, Listing):
            raise TypeError("listing_provider did not return a Listing")
        return listing

    def _resolve_bookings(self, listing_id: UUID) -> Sequence[Booking]:
        """Return the listing's historical bookings (empty when none available)."""
        provider = self._booking_history_provider
        if provider is None:
            return ()
        if hasattr(provider, "get_booking_history"):
            bookings = provider.get_booking_history(listing_id)
        elif callable(provider):
            bookings = provider(listing_id)
        else:  # pragma: no cover - defensive
            raise TypeError(
                "booking_history_provider must expose get_booking_history or be callable"
            )
        return tuple(bookings) if bookings else ()

    def _resolve_market_metrics(
        self, market_id: UUID, date_range: DateRange
    ) -> Dict[Date, MarketMetrics]:
        """Fetch market metrics, returning an empty map when data is unavailable.

        Missing/stale market data is treated as "no signal" for the affected
        dates rather than an error, which drives the low-confidence fallback in
        :meth:`_demand_index_for_date` (Requirement 5.4).
        """
        try:
            metrics = self._markets.get_market_metrics(market_id, date_range)
        except Exception:
            # Any failure to retrieve fresh market data => fall back to
            # listing/seasonality baselines for every date (Requirement 5.4).
            return {}
        return {m.date: m for m in metrics} if metrics else {}

    def _resolve_bounds(self, listing: Listing) -> Optional[Tuple[Money, Money]]:
        """Return the listing's configured ``(min, max)`` price bounds, if any."""
        provider = self._rule_bounds_provider
        if provider is None:
            return None
        try:
            bounds = provider(listing.id)
        except Exception:
            return None
        if not bounds:
            return None
        low, high = bounds
        if not isinstance(low, Money) or not isinstance(high, Money):
            return None
        return (low, high)

    # ------------------------------------------------------------------
    # History summarisation
    # ------------------------------------------------------------------
    def _summarize_history(
        self, bookings: Sequence[Booking], today: Date
    ) -> Tuple[Decimal, bool]:
        """Reduce raw bookings to a trailing occupancy ratio and a sufficiency flag.

        ``history_occupancy`` is the fraction of nights booked over the trailing
        :data:`_HISTORY_WINDOW_DAYS` window ending the day before ``today`` (a
        value in ``[0, 1]``). ``history_is_sufficient`` is ``True`` only when the
        listing has at least :data:`MIN_HISTORY_DAYS` days of history, measured
        from the earliest confirmed past booking to ``today`` (Requirement 5.7).
        """
        confirmed = [
            b
            for b in bookings
            if getattr(b, "status", None) is BookingStatus.CONFIRMED
            and b.check_in < today
        ]
        if not confirmed:
            return (_BASELINE_DEMAND, False)

        window_start = today - _dt.timedelta(days=_HISTORY_WINDOW_DAYS)
        booked_nights = 0
        earliest = today
        for booking in confirmed:
            if booking.check_in < earliest:
                earliest = booking.check_in
            # Count nights that fall inside the trailing window and in the past.
            night = max(booking.check_in, window_start)
            stay_end = min(booking.check_out, today)
            while night < stay_end:
                booked_nights += 1
                night += _dt.timedelta(days=1)

        occupancy = Decimal(booked_nights) / Decimal(_HISTORY_WINDOW_DAYS)
        if occupancy < _DEMAND_MIN:
            occupancy = _DEMAND_MIN
        if occupancy > _DEMAND_MAX:
            occupancy = _DEMAND_MAX

        history_days = (today - earliest).days
        return (occupancy, history_days >= MIN_HISTORY_DAYS)

    # ------------------------------------------------------------------
    # Pure computation helpers (independent of request validation)
    # ------------------------------------------------------------------
    def _demand_index_for_date(
        self, date: Date, ctx: _ForecastContext
    ) -> Tuple[Decimal, ConfidenceLevel]:
        """Compute the rounded demand index and confidence flag for one date.

        Blends the available signals (listing history, market) into a base level,
        then applies additive seasonality, day-of-week, lead-time, and local-event
        factors, and finally clamps to ``[0, 1]`` and rounds to 2 dp.
        """
        confidence = ConfidenceLevel.HIGH
        signals: List[Decimal] = []
        weights: List[Decimal] = []

        # Listing-level history signal (Requirement 5.7 fallback when thin).
        if ctx.history_is_sufficient:
            signals.append(ctx.history_occupancy)
            weights.append(_WEIGHT_HISTORY)
        else:
            confidence = ConfidenceLevel.LOW

        # Market-level signal for this date (Requirement 5.4 fallback when stale).
        metrics = ctx.metrics_by_date.get(date)
        if metrics is not None:
            market_signal = (metrics.demand_index + metrics.occupancy_rate) / Decimal(2)
            signals.append(market_signal)
            weights.append(_WEIGHT_MARKET)
        else:
            confidence = ConfidenceLevel.LOW

        if signals:
            total_weight = sum(weights, Decimal(0))
            base = sum(
                (s * w for s, w in zip(signals, weights)), Decimal(0)
            ) / total_weight
        else:
            # No listing or market signal: use the seasonality baseline only.
            base = _BASELINE_DEMAND

        # Additive factors (seasonality, day-of-week, lead time, local events).
        base += self._seasonality_adjustment(date)
        base += self._day_of_week_adjustment(date)
        base += self._lead_time_adjustment(date, ctx.today)
        base += self._event_lift(date, metrics)

        return (self._quantize_index(base), confidence)

    @staticmethod
    def _seasonality_adjustment(date: Date) -> Decimal:
        """Return the month-of-year seasonality adjustment for ``date``."""
        return _SEASONALITY_BY_MONTH.get(date.month, Decimal("0"))

    @staticmethod
    def _day_of_week_adjustment(date: Date) -> Decimal:
        """Return the weekend-night day-of-week lift for ``date``."""
        return _WEEKEND_DOW_LIFT if date.weekday() in _WEEKEND_WEEKDAYS else Decimal("0")

    @staticmethod
    def _lead_time_adjustment(date: Date, today: Date) -> Decimal:
        """Return a booking lead-time adjustment based on days-to-arrival.

        Nights in the prime booking window get a small lift, very last-minute and
        very far-out nights a small dip, reflecting typical booking pressure.
        """
        days_to_arrival = (date - today).days
        if days_to_arrival < 0:
            return Decimal("0")
        if days_to_arrival <= 3:
            return Decimal("-0.05")
        if days_to_arrival <= 90:
            return Decimal("0.05")
        if days_to_arrival > 270:
            return Decimal("-0.05")
        return Decimal("0")

    @staticmethod
    def _event_lift(date: Date, metrics: Optional[MarketMetrics]) -> Decimal:
        """Return the additive demand lift from local events covering ``date``."""
        if metrics is None or not metrics.events:
            return Decimal("0")
        lift = Decimal("0")
        for event in metrics.events:
            if event.start_date <= date <= event.end_date:
                lift += event.expected_demand_lift
        if lift < Decimal("0"):
            lift = Decimal("0")
        if lift > _MAX_EVENT_LIFT:
            lift = _MAX_EVENT_LIFT
        return lift

    @staticmethod
    def _quantize_index(value: Decimal) -> Decimal:
        """Clamp ``value`` to ``[0, 1]`` and round to 2 decimal places."""
        if value < _DEMAND_MIN:
            value = _DEMAND_MIN
        elif value > _DEMAND_MAX:
            value = _DEMAND_MAX
        return value.quantize(_INDEX_QUANTUM, rounding=ROUND_HALF_UP)

    def _recommended_price(
        self,
        base_price: Money,
        demand_index: Decimal,
        bounds: Optional[Tuple[Money, Money]],
    ) -> Money:
        """Map a demand index to a recommended base price.

        ``price = base_price * (1 + elasticity * (demand_index - neutral))``,
        floored at zero and clamped into the listing's configured bounds when
        provided (Requirement 5.3).
        """
        factor = Decimal(1) + self._elasticity * (demand_index - _NEUTRAL_DEMAND)
        if factor < Decimal("0"):
            factor = Decimal("0")
        price = base_price.scale(factor)
        if price.amount < Decimal("0"):  # pragma: no cover - guarded by factor floor
            price = Money.zero(base_price.currency)
        if bounds is not None:
            low, high = bounds
            price = price.clamp(low, high)
        return price


__all__ = [
    "ForecastingService",
    "DemandForecast",
    "DemandPoint",
    "PriceRecommendation",
    "ConfidenceLevel",
    "ListingProvider",
    "BookingHistoryProvider",
    "ForecastError",
    "ForecastListingNotFoundError",
    "MIN_HISTORY_DAYS",
    "DEFAULT_ELASTICITY",
]
