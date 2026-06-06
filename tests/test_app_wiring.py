"""Smoke tests for the composition root (task 16.1).

These tests verify that :func:`pricexpert.app.build_application` wires the
services together through a single shared event bus so the design's main pricing
flow runs end to end with no orphaned components:

- an inbound channel change (``ListingDataChanged``) drives
  forecasting -> pricing -> ``PricesComputed`` -> auto-sync push (Requirements
  9.3, 2.1, 1.6, 10.1); and
- a ``SyncResult`` failure notifies the owning user (Requirement 12.1).

They are intentionally small: the exhaustive end-to-end suite is task 16.2.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from pricexpert.app import build_application
from pricexpert.common import ChannelType, CurrencyCode, DateRange, Money, new_uuid
from pricexpert.events import (
    ChangeType,
    ListingDataChanged,
    PricesComputed,
    SyncResult,
)
from pricexpert.models import ExternalRef, Listing, RuleSet
from pricexpert.services.account_service import Registration
from pricexpert.services.integration_service import (
    ChannelAdapter,
    Credentials,
    PushError,
    WebhookChange,
)
from pricexpert.services.notification_service import NotificationChannel

USD = CurrencyCode("USD")


class RecordingAdapter(ChannelAdapter):
    """Mock channel adapter that imports one listing and records pushes."""

    def __init__(self, channel_type: ChannelType = ChannelType.AIRBNB, *, fail: bool = False):
        self._channel_type = channel_type
        self.external_id = "ext-listing-1"
        self.fail = fail
        self.pushes: list = []

    @property
    def channel_type(self) -> ChannelType:
        return self._channel_type

    def fetch_listings(self, ctx):
        return [
            Listing(
                owner_id=ctx.user_id,
                title="Cabin",
                market_id=new_uuid(),
                base_price=Money("150", USD),
                currency=USD,
                external_refs=(
                    ExternalRef(
                        channel_type=self._channel_type,
                        external_id=self.external_id,
                        connection_id=ctx.connection_id,
                    ),
                ),
            )
        ]

    def fetch_bookings(self, ctx, date_range):
        return []

    def parse_webhook(self, payload) -> WebhookChange:
        return WebhookChange(
            external_id=payload["external_id"],
            affected_range=payload["range"],
            change_type=ChangeType.BOOKING,
        )

    def push_prices(self, ctx, listing_id, prices):
        if self.fail:
            raise PushError("simulated channel failure")
        self.pushes.append((listing_id, tuple(prices)))


def _rule_set(listing_id) -> RuleSet:
    return RuleSet(
        listing_id=listing_id,
        min_price=Money("10", USD),
        max_price=Money("100000", USD),
        weekend_adjustment_pct=Decimal("0"),
    )


def _register_user(app) -> object:
    view = app.account_service.register_user(
        Registration(
            email=f"host-{new_uuid()}@example.com",
            display_name="Host",
            password_hash="x" * 16,
        )
    )
    return view["id"]


class TestBuildApplication:
    def test_builds_and_wires_all_subscriptions(self) -> None:
        app = build_application()
        try:
            # Engine -> PricingEvent, Integration -> PricesComputed,
            # Notification -> SyncResult: three live subscriptions.
            assert app.bus.subscriber_count() == 3
            # The whole graph is present and acyclic.
            assert app.pricing_engine is not None
            assert app.integration_service is not None
            assert app.notification_service is not None
            assert app.forecasting_service is not None
        finally:
            app.close()

    def test_close_removes_subscriptions(self) -> None:
        app = build_application()
        app.close()
        assert app.bus.subscriber_count() == 0
        # close is idempotent.
        app.close()
        assert app.bus.subscriber_count() == 0


class TestEndToEndPricingFlow:
    def test_inbound_change_drives_pricing_and_autosync_push(self) -> None:
        app = build_application()
        try:
            adapter = RecordingAdapter()
            app.integration_service.register_adapter(adapter)

            uid = _register_user(app)
            conn = app.integration_service.connect_channel(
                uid, ChannelType.AIRBNB, Credentials(secret="token", account_id="a1")
            )

            # The imported canonical listing must be visible to forecasting, and
            # needs an active rule set for the engine to price it.
            listing = app.integration_service.get_imported_listings(conn.id)[0]
            app.register_listing(listing)
            app.rules_service.create_rule_set(listing.id, _rule_set(listing.id))

            computed: list[PricesComputed] = []
            app.bus.subscribe(PricesComputed, computed.append)

            today = dt.date.today()
            affected = DateRange(start=today, end=today + dt.timedelta(days=2))

            # Inbound webhook -> ListingDataChanged on the shared bus.
            ack = app.integration_service.handle_webhook(
                ChannelType.AIRBNB,
                {"external_id": adapter.external_id, "range": affected},
            )
            assert ack.accepted

            # The engine recomputed and published PricesComputed (Req 2.1, 1.6).
            assert len(computed) == 1
            assert computed[0].listing_id == listing.id
            prices = app.pricing_engine.get_prices(listing.id, affected)
            assert len(prices) == 3

            # Auto-sync pushed the prices to the channel (Requirement 10.1).
            assert len(adapter.pushes) == 1
            pushed_listing, pushed_prices = adapter.pushes[0]
            assert pushed_listing == listing.id
            assert len(pushed_prices) == 3
        finally:
            app.close()

    def test_listing_data_changed_is_a_pricing_event_handled_by_engine(self) -> None:
        # The engine subscribes to PricingEvent, so a directly published
        # ListingDataChanged also drives recompute_affected (Req 9.3 -> 2.1).
        app = build_application()
        try:
            uid = _register_user(app)
            listing = Listing(
                owner_id=uid,
                title="Loft",
                market_id=new_uuid(),
                base_price=Money("120", USD),
                currency=USD,
            )
            app.register_listing(listing)
            app.rules_service.create_rule_set(listing.id, _rule_set(listing.id))

            computed: list[PricesComputed] = []
            app.bus.subscribe(PricesComputed, computed.append)

            today = dt.date.today()
            affected = DateRange(start=today, end=today + dt.timedelta(days=1))
            app.bus.publish(
                ListingDataChanged(
                    listing_id=listing.id,
                    affected_range=affected,
                    change_type=ChangeType.CALENDAR,
                )
            )

            assert len(computed) == 1
            assert len(app.pricing_engine.get_prices(listing.id, affected)) == 2
        finally:
            app.close()


class TestSyncFailureNotifies:
    def test_sync_result_failure_notifies_owner(self) -> None:
        app = build_application()
        try:
            uid = _register_user(app)
            listing_id = new_uuid()
            # Route a listing's sync failures to its owner (Requirement 12.1).
            app.register_listing_owner(listing_id, uid)

            app.bus.publish(
                SyncResult.failure(
                    listing_id=listing_id,
                    channel_type=ChannelType.AIRBNB,
                    detail="push failed",
                )
            )

            # The default in-memory email channel recorded a delivery to the user.
            email_channel = app.notification_service._channels[NotificationChannel.EMAIL]
            assert email_channel.count_for(uid) == 1
            assert app.notification_service.unresolved_sync_failures == 0
        finally:
            app.close()
