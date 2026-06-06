"""Composition root: wire PriceXpert's services together (task 16.1).

This module is the application's *composition root*. It instantiates a single
shared :class:`~pricexpert.events.EventBus` and every service, injects each
service's collaborators, and connects the event-driven backbone so the design's
**Main Pricing Flow** runs end to end with no orphaned components:

.. code-block:: text

    Channel/PMS -> IntegrationService.handle_webhook
        -> bus.publish(ListingDataChanged)              (Requirement 9.3)
        -> PricingEngine.recompute_affected             (Requirement 2.1)
             -> RulesService.get_resolved_active_rule_set
             -> ForecastingService.recommend_base_price
             -> persist NightlyPrice records
        -> bus.publish(PricesComputed)                  (Requirement 1.6)
        -> IntegrationService.push_prices (auto-sync)   (Requirement 10.1)
        -> bus.publish(SyncResult)                      (Requirement 10.3)
        -> NotificationService (on failure)             (Requirement 12.1)

The wiring decisions that close this loop:

- **One shared bus.** Every publisher/subscriber is given the *same*
  :class:`EventBus`, so events emitted by one service reach the others.
- **PricingEngine subscribes to pricing events.** :meth:`PricingEngine.subscribe_to_events`
  registers the engine for :class:`~pricexpert.events.PricingEvent` (and its
  subclass :class:`~pricexpert.events.ListingDataChanged`), so an inbound channel
  change drives :meth:`~pricexpert.services.pricing_engine.PricingEngine.recompute_affected`
  for exactly the affected dates (Requirements 2.1, 9.3).
- **IntegrationService is given a price provider and an auto-sync predicate.** The
  service already subscribes to :class:`~pricexpert.events.PricesComputed`; here it
  is wired with a ``price_provider`` backed by
  :meth:`PricingEngine.get_prices` (to fetch the concrete records a ``PricesComputed``
  event only references) and an ``auto_sync_enabled`` predicate backed by the
  user's :class:`~pricexpert.models.AccountSettings` via the Account Service
  (Requirements 10.1, 11.6).
- **NotificationService subscribes to sync results.** It already subscribes to
  :class:`~pricexpert.events.SyncResult` and notifies the owning user on failure
  (Requirement 12.1).

The remaining services (Account, Portfolio, Rules, Market Data, Forecasting,
Analytics, Authorization) are instantiated with their dependencies so the object
graph is complete and acyclic: shared building blocks (bus, audit log) are
created first, then leaf services, then the services that depend on them.

Forecasting needs to resolve a :class:`~pricexpert.models.Listing` by id; the
composition root owns a small :class:`ListingRegistry` that serves as that
provider and is the natural place to register canonical listings as they are
created or imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from pricexpert.common import UUID, DateRange, parse_uuid
from pricexpert.events import EventBus
from pricexpert.models import Listing
from pricexpert.services.account_service import AccountService
from pricexpert.services.analytics_service import (
    AnalyticsService,
    InMemoryAnalyticsRepository,
)
from pricexpert.services.authorization import AuditLog, AuthorizationService
from pricexpert.services.forecasting_service import ForecastingService
from pricexpert.services.integration_service import IntegrationService
from pricexpert.services.market_data_service import (
    MarketDataProvider,
    MarketDataService,
)
from pricexpert.services.notification_service import NotificationService
from pricexpert.services.portfolio_service import PortfolioService
from pricexpert.services.pricing_engine import PricingEngine
from pricexpert.services.rules_service import RulesService, RuleSetNotFoundError


class ListingRegistry:
    """In-memory canonical-listing lookup used as Forecasting's listing provider.

    The Demand Forecasting Service resolves a :class:`~pricexpert.models.Listing`
    by id to read its base price, currency, and market assignment. That listing
    needs to be visible to whatever the engine prices, however the listing was
    created (added via the Portfolio Service or imported via the Integration
    Service). The composition root owns this small registry so a single, shared
    source of canonical listings backs the end-to-end flow; it exposes the
    ``get_listing`` method the Forecasting Service duck-types against.
    """

    def __init__(self) -> None:
        self._listings: dict[UUID, Listing] = {}

    def register(self, listing: Listing) -> Listing:
        """Register (or replace) a canonical listing and return it."""
        if not isinstance(listing, Listing):
            raise TypeError("listing must be a Listing")
        self._listings[listing.id] = listing
        return listing

    def get_listing(self, listing_id) -> Optional[Listing]:
        """Return the canonical listing for ``listing_id``, or ``None`` if unknown.

        Returning ``None`` for an unknown id matches the Forecasting Service's
        contract for a non-existent listing (it raises a "listing not found"
        error in that case).
        """
        return self._listings.get(parse_uuid(listing_id))

    def __len__(self) -> int:
        return len(self._listings)


@dataclass
class PriceXpertApp:
    """The fully wired PriceXpert service graph (composition root output).

    Holds the shared :class:`EventBus` and every service instance, all connected
    through the bus so the main pricing flow runs end to end. Construct one via
    :func:`build_application`. Use :meth:`register_listing` to make a canonical
    listing visible to forecasting/pricing, and :meth:`close` to tear down bus
    subscriptions.
    """

    bus: EventBus
    account_service: AccountService
    market_data_service: MarketDataService
    portfolio_service: PortfolioService
    rules_service: RulesService
    forecasting_service: ForecastingService
    authorization_service: AuthorizationService
    audit_log: AuditLog
    pricing_engine: PricingEngine
    integration_service: IntegrationService
    analytics_service: AnalyticsService
    notification_service: NotificationService
    listing_registry: ListingRegistry
    analytics_repository: InMemoryAnalyticsRepository
    #: Subscription handle for the engine's PricingEvent subscription.
    pricing_subscription: object = None

    # -- convenience helpers ------------------------------------------------
    def register_listing(self, listing: Listing) -> Listing:
        """Register a canonical listing so forecasting/pricing can resolve it.

        Also records the listing with the Analytics repository and (when the
        listing carries a market assignment) associates it with its market for
        benchmark resolution, keeping the read-side stores consistent with the
        listing that drives pricing.
        """
        self.listing_registry.register(listing)
        self.analytics_repository.add_listing(listing)
        if listing.market_id is not None:
            self.market_data_service.assign_listing_to_market(
                listing.id, listing.market_id
            )
        return listing

    def register_listing_owner(self, listing_id, user_id) -> None:
        """Tell the Notification Service which user owns a listing.

        Lets a :class:`~pricexpert.events.SyncResult` failure that carries a
        listing id be routed to the owning user (Requirement 12.1)."""
        self.notification_service.register_listing_owner(listing_id, user_id)

    def register_connection_owner(self, connection_id, user_id) -> None:
        """Tell the Notification Service which user owns a channel connection."""
        self.notification_service.register_connection_owner(connection_id, user_id)

    def close(self) -> None:
        """Tear down event-bus subscriptions held by the wired services.

        Idempotent. Unsubscribes the pricing engine's pricing-event handler and
        closes the integration and notification subscriptions so the bus holds no
        dangling references.
        """
        if self.pricing_subscription is not None:
            try:
                self.pricing_subscription.unsubscribe()
            finally:
                self.pricing_subscription = None
        self.integration_service.close()
        self.notification_service.close()

    def __enter__(self) -> "PriceXpertApp":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def build_application(
    *,
    bus: Optional[EventBus] = None,
    market_data_providers: Optional[Sequence[MarketDataProvider]] = None,
    default_max_listings: Optional[int] = None,
) -> PriceXpertApp:
    """Instantiate and wire the full PriceXpert service graph.

    Creates a single shared :class:`EventBus` (unless one is supplied) and every
    service, injecting collaborators so the design's main pricing flow is
    connected end to end with no orphaned components (Requirements 1.6, 2.1, 9.3,
    10.1, 12.1).

    Args:
        bus: an existing event bus to wire onto; a fresh one is created when
            omitted.
        market_data_providers: optional sanctioned market-data providers to
            register on the Market Data Service.
        default_max_listings: optional override for the Account Service's default
            per-user listing cap.

    Returns:
        A :class:`PriceXpertApp` holding the shared bus and all wired services.
    """
    bus = bus if bus is not None else EventBus()

    # --- shared building blocks (no service dependencies) ---
    audit_log = AuditLog()
    authorization_service = AuthorizationService(audit_log=audit_log)
    account_service = (
        AccountService(default_max_listings=default_max_listings)
        if default_max_listings is not None
        else AccountService()
    )
    market_data_service = MarketDataService(providers=market_data_providers)
    listing_registry = ListingRegistry()
    analytics_repository = InMemoryAnalyticsRepository()

    # --- application-plane services ---
    portfolio_service = PortfolioService(account_service, market_data_service)
    rules_service = RulesService(portfolio_service=portfolio_service)

    # Forecasting resolves listings via the shared registry and reads each
    # listing's configured price bounds from the Rules Service so recommendations
    # stay within bounds when a rule set exists (Requirement 5.3).
    def _rule_bounds(listing_id):
        try:
            rule_set = rules_service.get_active_rule_set(listing_id)
        except RuleSetNotFoundError:
            return None
        return (rule_set.min_price, rule_set.max_price)

    forecasting_service = ForecastingService(
        market_data_service=market_data_service,
        listing_provider=listing_registry,
        rule_bounds_provider=_rule_bounds,
    )

    # --- pricing-intelligence plane ---
    # The engine resolves the active rule set and the demand-driven base price,
    # applies the rules, persists prices, and publishes PricesComputed on the
    # shared bus (Requirement 1.6). Sharing the authorization service's audit log
    # records manual-override changes in the same trail as rule changes (Req 3.4).
    pricing_engine = PricingEngine(
        rules_service=rules_service,
        forecasting_service=forecasting_service,
        event_bus=bus,
        authorization_service=authorization_service,
    )

    # --- data-ingestion plane ---
    # Auto-sync is gated by the owning user's AccountSettings.autoSyncEnabled
    # toggle (Requirements 10.1, 11.6). The predicate is defensive: a SyncResult
    # for an unknown user simply disables auto-sync rather than raising on the bus.
    def _auto_sync_enabled(user_id) -> bool:
        try:
            return account_service.is_feature_enabled(user_id, "autoSync")
        except Exception:
            return False

    # PricesComputed carries only ids/ranges; the integration service fetches the
    # concrete NightlyPrice records to push via the engine's read seam.
    def _price_provider(listing_id, date_range: DateRange):
        return pricing_engine.get_prices(listing_id, date_range)

    integration_service = IntegrationService(
        event_bus=bus,
        auto_sync_enabled=_auto_sync_enabled,
        price_provider=_price_provider,
    )

    # --- analytics & notifications ---
    analytics_service = AnalyticsService(
        account_service, market_data_service, analytics_repository
    )
    notification_service = NotificationService(bus)

    # --- close the loop: drive recompute from inbound pricing events ---
    # ListingDataChanged (published by the Integration Service on a webhook) is a
    # PricingEvent, so this subscription makes an inbound channel change trigger
    # recompute_affected -> PricesComputed (Requirements 2.1, 9.3).
    pricing_subscription = pricing_engine.subscribe_to_events(bus)

    return PriceXpertApp(
        bus=bus,
        account_service=account_service,
        market_data_service=market_data_service,
        portfolio_service=portfolio_service,
        rules_service=rules_service,
        forecasting_service=forecasting_service,
        authorization_service=authorization_service,
        audit_log=audit_log,
        pricing_engine=pricing_engine,
        integration_service=integration_service,
        analytics_service=analytics_service,
        notification_service=notification_service,
        listing_registry=listing_registry,
        analytics_repository=analytics_repository,
        pricing_subscription=pricing_subscription,
    )


__all__ = ["PriceXpertApp", "build_application", "ListingRegistry"]
