"""Market Data Service (task 6.1).

Implements the design's ``MarketDataService`` interface:

- :meth:`MarketDataService.ingest_market_data` -- pull market signals from
  sanctioned, licensed providers and store them in *aggregated, anonymized*
  form (Requirement 8.6).
- :meth:`MarketDataService.get_market_metrics` -- retrieve the aggregated
  per-date :class:`~pricexpert.models.MarketMetrics` for a market and range.
- :meth:`MarketDataService.get_benchmark` -- return an *anonymized* comparable
  benchmark for a listing in which no individual competitor is identifiable
  (Requirement 8.3). A benchmark is only produced when it aggregates at least
  :data:`MIN_BENCHMARK_SAMPLE` distinct competitor listings (k-anonymity).
- :meth:`MarketDataService.resolve_market` -- deterministically map a
  :class:`~pricexpert.models.GeoLocation` to a market identifier.

Anonymization model
-------------------
The service is the trust boundary for third-party market data. Providers hand
the service *raw* per-competitor rate signals (:class:`RawMarketSignal` /
:class:`CompetitorRate`). The service immediately aggregates them into a single
:class:`MarketMetrics` record per date (a median rate plus occupancy/demand
indices) and retains only the *count* of distinct competitors that contributed
to that date -- never the per-competitor identifiers or individual rates. As a
result, nothing the service stores can be traced back to an individual
competitor listing, satisfying Requirements 8.3 and 8.6 by construction.

Notes on the interface contract
-------------------------------
The design declares ``getMarketMetrics(...) : MarketMetrics`` and the
:class:`MarketMetrics` model is per-date, while the call accepts a
``DateRange``. To reuse the existing per-date model faithfully,
:meth:`get_market_metrics` returns an ordered tuple of ``MarketMetrics`` -- one
per date in the range that has stored data -- which is also what the Analytics
Service needs to render "metrics for the range" (Requirement 8.1).

This module is self-contained: it depends only on shared value types
(:mod:`pricexpert.common`) and the :class:`MarketMetrics`/:class:`LocalEvent`
models, and does not import sibling services, so it can be wired up later
without circular dependencies.
"""

from __future__ import annotations

import uuid as _uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pricexpert.common import (
    UUID,
    CurrencyCode,
    Date,
    DateRange,
    Money,
    parse_date,
)
from pricexpert.models import LocalEvent, MarketMetrics, ValidationError
from pricexpert.models.validators import validate_demand_index

# ---------------------------------------------------------------------------
# Anonymity / aggregation policy
# ---------------------------------------------------------------------------

#: Minimum number of distinct competitor listings that must contribute to any
#: aggregate before it can be exposed as a benchmark. Requiring at least five
#: distinct competitors (k-anonymity with k = 5) ensures no individual
#: competitor is identifiable from a published benchmark (Requirements 8.3/8.8).
MIN_BENCHMARK_SAMPLE = 5

#: Fixed namespace used to derive deterministic market identifiers from a
#: location. Using a stable namespace guarantees the same location always
#: resolves to the same market id across processes and restarts.
_MARKET_NAMESPACE = _uuid.UUID("6f1d2c3a-9b4e-5a67-8c90-1d2e3f4a5b6c")

#: Grid resolution (decimal degrees) used to bucket free coordinates into a
#: market when no explicit region is supplied. One decimal place is roughly an
#: 11 km cell, which groups nearby comparable listings into one market.
_GRID_PRECISION = 1

_INDEX_QUANTUM = Decimal("0.01")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class MarketDataError(Exception):
    """Base class for Market Data Service errors."""


class UnsanctionedProviderError(MarketDataError):
    """Raised when a provider is not a sanctioned, licensed data source.

    Enforces Requirement 8.6: the service ingests market signals only from
    sanctioned, licensed providers.
    """


class MarketDataUnavailableError(MarketDataError):
    """Raised when no aggregated market data exists for the requested input."""


class InsufficientBenchmarkDataError(MarketDataError):
    """Raised when a benchmark cannot be anonymized to the required sample size.

    Producing a benchmark from fewer than :data:`MIN_BENCHMARK_SAMPLE` distinct
    competitor listings could make an individual competitor identifiable, which
    Requirement 8.3 forbids.
    """


class UnknownListingError(MarketDataError):
    """Raised when a benchmark is requested for a listing with no market assignment."""


# ---------------------------------------------------------------------------
# Raw provider signals (transient inputs -- never stored as-is)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompetitorRate:
    """A single competitor listing's nightly rate from a licensed provider.

    These records are *inputs only*: the service uses them to compute aggregate
    statistics and a distinct-competitor count, then discards them. The
    ``competitor_id`` is an opaque, provider-side identifier used solely to count
    distinct listings; it is never persisted by the service.
    """

    competitor_id: str
    nightly_rate: Money

    def __post_init__(self) -> None:
        if not isinstance(self.competitor_id, str) or not self.competitor_id.strip():
            raise ValidationError(
                "competitor_id must be a non-empty string", field="competitor_id"
            )
        if not isinstance(self.nightly_rate, Money):
            raise ValidationError("nightly_rate must be Money", field="nightly_rate")


@dataclass(frozen=True)
class RawMarketSignal:
    """Raw, per-date market signal supplied by a licensed provider.

    Carries the per-competitor rates (to be aggregated/anonymized), plus the
    market-level occupancy and demand indices and any local events for the date.
    """

    date: Date
    competitor_rates: Tuple[CompetitorRate, ...]
    occupancy_rate: Decimal
    demand_index: Decimal
    events: Tuple[LocalEvent, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", parse_date(self.date))
        rates = tuple(self.competitor_rates)
        if not rates:
            raise ValidationError(
                "a market signal must include at least one competitor rate",
                field="competitor_rates",
            )
        for rate in rates:
            if not isinstance(rate, CompetitorRate):
                raise ValidationError(
                    "competitor_rates must contain CompetitorRate values",
                    field="competitor_rates",
                )
        object.__setattr__(self, "competitor_rates", rates)
        object.__setattr__(
            self,
            "occupancy_rate",
            validate_demand_index(self.occupancy_rate, field="occupancy_rate"),
        )
        object.__setattr__(
            self,
            "demand_index",
            validate_demand_index(self.demand_index, field="demand_index"),
        )
        events = tuple(self.events)
        for event in events:
            if not isinstance(event, LocalEvent):
                raise ValidationError(
                    "events must contain LocalEvent values", field="events"
                )
        object.__setattr__(self, "events", events)


# ---------------------------------------------------------------------------
# Provider abstraction (sanctioned, licensed sources only)
# ---------------------------------------------------------------------------
class MarketDataProvider(ABC):
    """A sanctioned, licensed source of market signals.

    Concrete providers wrap a partner/licensed market-data API. The service only
    accepts providers whose :attr:`licensed` flag is ``True`` so that, per
    Requirement 8.6, no unsanctioned source can be ingested.
    """

    #: Whether this provider represents a sanctioned, licensed source. Providers
    #: that do not hold a data license must report ``False`` and will be rejected
    #: by :meth:`MarketDataService.register_provider`.
    licensed: bool = True

    @property
    @abstractmethod
    def name(self) -> str:
        """A stable, human-readable provider name (used for reporting)."""

    @abstractmethod
    def fetch(self, market_id: UUID, date_range: DateRange) -> Iterable[RawMarketSignal]:
        """Return raw per-date market signals for ``market_id`` over the range."""


# ---------------------------------------------------------------------------
# Service results
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IngestionReport:
    """Summary of an :meth:`MarketDataService.ingest_market_data` run."""

    market_id: UUID
    date_range: DateRange
    provider_names: Tuple[str, ...]
    dates_ingested: int
    competitor_samples: int
    anonymized: bool = True


@dataclass(frozen=True)
class Benchmark:
    """An anonymized comparable benchmark for a listing.

    Every field is an aggregate over at least :data:`MIN_BENCHMARK_SAMPLE`
    distinct competitor listings; no per-competitor identifier or individual
    rate is included, so no individual competitor is identifiable
    (Requirement 8.3).
    """

    listing_id: UUID
    market_id: UUID
    date_range: DateRange
    sample_size: int
    comparable_median_rate: Money
    rate_low: Money
    rate_high: Money
    average_occupancy: Decimal
    average_demand_index: Decimal

    def __post_init__(self) -> None:
        if self.sample_size < MIN_BENCHMARK_SAMPLE:
            raise InsufficientBenchmarkDataError(
                f"benchmark sample size {self.sample_size} is below the minimum "
                f"of {MIN_BENCHMARK_SAMPLE} distinct competitor listings"
            )

    @property
    def is_anonymized(self) -> bool:
        """Always ``True``: a benchmark exposes only aggregates over >= 5 listings."""
        return self.sample_size >= MIN_BENCHMARK_SAMPLE


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------
def _median_decimals(values: Sequence[Decimal]) -> Decimal:
    """Return the median of a non-empty sequence of decimals."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / Decimal(2)


def _median_money(values: Sequence[Money]) -> Money:
    """Return the median of a non-empty sequence of same-currency ``Money``."""
    currency = values[0].currency
    for value in values:
        if value.currency != currency:
            raise ValidationError(
                f"cannot aggregate across currencies: {currency} vs {value.currency}",
                field="currency",
                bound="single currency",
            )
    return Money(_median_decimals([v.amount for v in values]), currency)


def _mean_index(values: Sequence[Decimal]) -> Decimal:
    """Return the mean of indices in ``[0, 1]``, quantized to 2 decimal places."""
    total = sum(values, Decimal(0))
    mean = total / Decimal(len(values))
    return mean.quantize(_INDEX_QUANTUM, rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
@dataclass
class _AggregatedDate:
    """Internal, fully anonymized record for one (market, date).

    Stores the aggregated :class:`MarketMetrics` plus only the *count* of
    distinct competitors that contributed -- never per-competitor data.
    """

    metrics: MarketMetrics
    competitor_count: int


class MarketDataService:
    """Aggregates licensed market signals and serves anonymized metrics/benchmarks.

    The service keeps an in-memory store of aggregated, anonymized per-date
    market metrics. Providers must be registered (and must be licensed) before
    :meth:`ingest_market_data` can pull from them.
    """

    def __init__(self, providers: Optional[Iterable[MarketDataProvider]] = None) -> None:
        self._providers: Dict[str, MarketDataProvider] = {}
        # (market_id, date) -> aggregated, anonymized record.
        self._store: Dict[Tuple[UUID, Date], _AggregatedDate] = {}
        # listing_id -> market_id assignment used to resolve benchmarks.
        self._listing_markets: Dict[UUID, UUID] = {}
        if providers:
            for provider in providers:
                self.register_provider(provider)

    # -- provider management -------------------------------------------------
    def register_provider(self, provider: MarketDataProvider) -> None:
        """Register a sanctioned, licensed provider.

        Raises:
            UnsanctionedProviderError: if ``provider`` is not licensed.
        """
        if not isinstance(provider, MarketDataProvider):
            raise TypeError(
                f"provider must be a MarketDataProvider, got {type(provider).__name__}"
            )
        if not getattr(provider, "licensed", False):
            raise UnsanctionedProviderError(
                f"provider {provider.name!r} is not a sanctioned, licensed source"
            )
        self._providers[provider.name] = provider

    # -- listing/market association -----------------------------------------
    def assign_listing_to_market(self, listing_id: UUID, market_id: UUID) -> None:
        """Associate ``listing_id`` with ``market_id`` for benchmark resolution."""
        self._listing_markets[listing_id] = market_id

    # -- market resolution ---------------------------------------------------
    def resolve_market(self, location) -> UUID:
        """Deterministically resolve the market a location belongs to.

        ``location`` is a :class:`~pricexpert.models.GeoLocation`. When the
        location carries a ``region`` it is used as the market key; otherwise the
        coordinates are bucketed onto a fixed grid. The same location always maps
        to the same market id.
        """
        latitude = getattr(location, "latitude", None)
        longitude = getattr(location, "longitude", None)
        region = getattr(location, "region", None)
        if latitude is None or longitude is None:
            raise ValidationError(
                "location must provide latitude and longitude", field="location"
            )
        if region is not None and str(region).strip():
            key = f"region:{str(region).strip().lower()}"
        else:
            lat = round(float(latitude), _GRID_PRECISION)
            lng = round(float(longitude), _GRID_PRECISION)
            # Normalize negative zero so -0.0 and 0.0 produce the same key.
            lat = lat + 0.0
            lng = lng + 0.0
            key = f"grid:{lat:.{_GRID_PRECISION}f},{lng:.{_GRID_PRECISION}f}"
        return _uuid.uuid5(_MARKET_NAMESPACE, key)

    # -- ingestion -----------------------------------------------------------
    def ingest_market_data(
        self,
        market_id: UUID,
        date_range: DateRange,
        *,
        provider_name: Optional[str] = None,
    ) -> IngestionReport:
        """Pull, aggregate, and anonymize market signals for a market/range.

        Raw per-competitor signals are aggregated into a single
        :class:`MarketMetrics` per date and stored together with only the count
        of distinct contributing competitors. Per-competitor identifiers and
        individual rates are discarded (Requirements 8.3, 8.6).

        Args:
            market_id: The market to ingest.
            date_range: The inclusive date range to ingest.
            provider_name: Optionally restrict ingestion to a single registered
                provider; by default every registered provider is used.

        Returns:
            An :class:`IngestionReport` summarizing the run.
        """
        if not isinstance(date_range, DateRange):
            raise ValidationError("date_range must be a DateRange", field="date_range")

        providers = self._select_providers(provider_name)

        # Collect every provider's signals per date, then aggregate across all of
        # them so the stored record reflects the whole sanctioned sample.
        signals_by_date: Dict[Date, List[RawMarketSignal]] = {}
        used_providers: List[str] = []
        for provider in providers:
            produced = False
            for signal in provider.fetch(market_id, date_range):
                if not isinstance(signal, RawMarketSignal):
                    raise ValidationError(
                        "provider returned a non-RawMarketSignal value",
                        field="signal",
                    )
                if not date_range.contains(signal.date):
                    # Ignore out-of-range signals so the report stays scoped.
                    continue
                signals_by_date.setdefault(signal.date, []).append(signal)
                produced = True
            if produced:
                used_providers.append(provider.name)

        dates_ingested = 0
        competitor_samples = 0
        for date, signals in signals_by_date.items():
            aggregated = self._aggregate_date(market_id, date, signals)
            self._store[(market_id, date)] = aggregated
            dates_ingested += 1
            competitor_samples += aggregated.competitor_count

        return IngestionReport(
            market_id=market_id,
            date_range=date_range,
            provider_names=tuple(used_providers),
            dates_ingested=dates_ingested,
            competitor_samples=competitor_samples,
            anonymized=True,
        )

    def _select_providers(
        self, provider_name: Optional[str]
    ) -> List[MarketDataProvider]:
        if not self._providers:
            raise MarketDataUnavailableError(
                "no sanctioned market-data providers are registered"
            )
        if provider_name is None:
            return list(self._providers.values())
        provider = self._providers.get(provider_name)
        if provider is None:
            raise UnsanctionedProviderError(
                f"provider {provider_name!r} is not a registered, sanctioned source"
            )
        return [provider]

    def _aggregate_date(
        self,
        market_id: UUID,
        date: Date,
        signals: Sequence[RawMarketSignal],
    ) -> _AggregatedDate:
        """Collapse one date's raw signals into an anonymized record."""
        rates: List[Money] = []
        distinct_competitors: set[str] = set()
        occupancies: List[Decimal] = []
        demands: List[Decimal] = []
        events: List[LocalEvent] = []
        for signal in signals:
            for competitor in signal.competitor_rates:
                rates.append(competitor.nightly_rate)
                distinct_competitors.add(competitor.competitor_id)
            occupancies.append(signal.occupancy_rate)
            demands.append(signal.demand_index)
            events.extend(signal.events)

        median_rate = _median_money(rates)
        occupancy_rate = _mean_index(occupancies)
        demand_index = _mean_index(demands)

        metrics = MarketMetrics(
            market_id=market_id,
            date=date,
            median_rate=median_rate,
            occupancy_rate=occupancy_rate,
            demand_index=demand_index,
            events=tuple(events),
        )
        return _AggregatedDate(
            metrics=metrics,
            competitor_count=len(distinct_competitors),
        )

    # -- retrieval -----------------------------------------------------------
    def get_market_metrics(
        self, market_id: UUID, date_range: DateRange
    ) -> Tuple[MarketMetrics, ...]:
        """Return the aggregated per-date metrics stored for a market/range.

        Metrics are returned in ascending date order for every date in the range
        that has stored data. If the market has no stored data at all, a
        :class:`MarketDataUnavailableError` is raised.
        """
        if not isinstance(date_range, DateRange):
            raise ValidationError("date_range must be a DateRange", field="date_range")
        results: List[MarketMetrics] = []
        for date in date_range.dates():
            record = self._store.get((market_id, date))
            if record is not None:
                results.append(record.metrics)
        if not results:
            raise MarketDataUnavailableError(
                f"no market data available for market {market_id} in {date_range}"
            )
        return tuple(results)

    # -- benchmarking --------------------------------------------------------
    def get_benchmark(self, listing_id: UUID, date_range: DateRange) -> Benchmark:
        """Return an anonymized comparable benchmark for a listing.

        The benchmark aggregates the stored market metrics for the listing's
        market across ``date_range``. It is produced only when every contributing
        date aggregates at least :data:`MIN_BENCHMARK_SAMPLE` distinct competitor
        listings, guaranteeing no individual competitor is identifiable
        (Requirement 8.3).

        Raises:
            UnknownListingError: if the listing has no market assignment.
            MarketDataUnavailableError: if no market data exists for the range.
            InsufficientBenchmarkDataError: if the anonymity threshold is not met.
        """
        if not isinstance(date_range, DateRange):
            raise ValidationError("date_range must be a DateRange", field="date_range")
        market_id = self._listing_markets.get(listing_id)
        if market_id is None:
            raise UnknownListingError(
                f"listing {listing_id} is not assigned to a market; call "
                "assign_listing_to_market first"
            )

        records = [
            record
            for date in date_range.dates()
            if (record := self._store.get((market_id, date))) is not None
        ]
        if not records:
            raise MarketDataUnavailableError(
                f"no market data available for market {market_id} in {date_range}"
            )

        # The anonymity guarantee is per contributing date: every aggregate used
        # must cover at least MIN_BENCHMARK_SAMPLE distinct competitors. The
        # reported sample size is therefore the smallest such count.
        sample_size = min(record.competitor_count for record in records)
        if sample_size < MIN_BENCHMARK_SAMPLE:
            raise InsufficientBenchmarkDataError(
                f"benchmark for listing {listing_id} would aggregate as few as "
                f"{sample_size} competitor listings; at least "
                f"{MIN_BENCHMARK_SAMPLE} are required to keep competitors anonymous"
            )

        median_rates = [record.metrics.median_rate for record in records]
        comparable_median = _median_money(median_rates)
        currency = comparable_median.currency
        rate_low = Money(min(r.amount for r in median_rates), currency)
        rate_high = Money(max(r.amount for r in median_rates), currency)
        average_occupancy = _mean_index(
            [record.metrics.occupancy_rate for record in records]
        )
        average_demand = _mean_index(
            [record.metrics.demand_index for record in records]
        )

        return Benchmark(
            listing_id=listing_id,
            market_id=market_id,
            date_range=date_range,
            sample_size=sample_size,
            comparable_median_rate=comparable_median,
            rate_low=rate_low,
            rate_high=rate_high,
            average_occupancy=average_occupancy,
            average_demand_index=average_demand,
        )


__all__ = [
    "MarketDataService",
    "MarketDataProvider",
    "RawMarketSignal",
    "CompetitorRate",
    "IngestionReport",
    "Benchmark",
    "MarketDataError",
    "UnsanctionedProviderError",
    "MarketDataUnavailableError",
    "InsufficientBenchmarkDataError",
    "UnknownListingError",
    "MIN_BENCHMARK_SAMPLE",
]
