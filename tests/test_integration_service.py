"""Tests for the Integration / Channel Sync Service (task 12.1).

Covers channel connection with encrypted-at-rest credential storage
(Requirement 9.1), import of listings and bookings on connection establishment
(Requirement 9.2), inbound webhook acknowledgement + ``ListingDataChanged``
publication (Requirement 9.3), NEEDS_REAUTH on credential expiry/revocation with
user notification and paused sync (Requirement 9.4), and resume + drift
reconciliation on re-authorization (Requirement 9.5).

A lightweight in-memory mock adapter stands in for a real channel/PMS so the
tests exercise the service's lifecycle without external I/O.
"""

from __future__ import annotations

import datetime as dt

import pytest

from pricexpert.common import (
    ChannelType,
    ConnectionStatus,
    CurrencyCode,
    Date,
    DateRange,
    Money,
    new_uuid,
)
from pricexpert.events import ChangeType, EventBus, ListingDataChanged
from pricexpert.models import Booking, ExternalRef, Listing
from pricexpert.services.integration_service import (
    Acknowledgement,
    ChannelAdapter,
    ConnectionContext,
    ConnectionPausedError,
    CredentialExpiredError,
    CredentialVault,
    Credentials,
    IntegrationService,
    WebhookChange,
    WebhookError,
)

USD = CurrencyCode("USD")
TODAY = dt.date(2025, 6, 1)


def _clock():
    """A fixed clock so expiry logic is deterministic in tests."""
    return dt.datetime(2025, 6, 1, 12, 0, tzinfo=dt.timezone.utc)


class MockChannelAdapter(ChannelAdapter):
    """In-memory adapter producing canonical listings/bookings for tests."""

    def __init__(self, channel_type: ChannelType = ChannelType.AIRBNB) -> None:
        self._channel_type = channel_type
        self.external_id = "ext-listing-1"
        # Counts how many times each pull is invoked (to assert reconciliation).
        self.listing_calls = 0
        self.booking_calls = 0

    @property
    def channel_type(self) -> ChannelType:
        return self._channel_type

    def fetch_listings(self, ctx: ConnectionContext):
        self.listing_calls += 1
        return [
            Listing(
                owner_id=ctx.user_id,
                title="Beach House",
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

    def fetch_bookings(self, ctx: ConnectionContext, date_range: DateRange):
        self.booking_calls += 1
        listing = self._listing_id_for(ctx)
        return [
            Booking(
                listing_id=listing,
                channel_type=self._channel_type,
                check_in=date_range.start,
                check_out=date_range.start + dt.timedelta(days=2),
                nightly_rate=Money("150", USD),
                total_amount=Money("300", USD),
            )
        ]

    def _listing_id_for(self, ctx: ConnectionContext):
        return new_uuid()

    def parse_webhook(self, payload) -> WebhookChange:
        if not isinstance(payload, dict) or "external_id" not in payload:
            raise WebhookError("missing external_id")
        start = payload.get("start", TODAY)
        end = payload.get("end", TODAY + dt.timedelta(days=3))
        return WebhookChange(
            external_id=payload["external_id"],
            affected_range=DateRange(start=start, end=end),
            change_type=payload.get("change_type", ChangeType.BOOKING),
            credential_revoked=payload.get("revoked", False),
        )


def make_service(notifier=None, bus=None):
    svc = IntegrationService(event_bus=bus, notifier=notifier, clock=_clock)
    adapter = MockChannelAdapter()
    svc.register_adapter(adapter)
    return svc, adapter


def valid_credentials(expires_at=None):
    return Credentials(secret="token-abc", account_id="acct-1", expires_at=expires_at)


# ---------------------------------------------------------------------------
# Credential vault (Requirement 9.1 - encrypted at rest)
# ---------------------------------------------------------------------------
class TestCredentialVault:
    def test_seal_open_roundtrip(self) -> None:
        vault = CredentialVault()
        creds = valid_credentials()
        token = vault.seal(creds)
        assert vault.open(token) == creds

    def test_ciphertext_does_not_contain_plaintext_secret(self) -> None:
        vault = CredentialVault()
        token = vault.seal(valid_credentials())
        assert b"token-abc" not in token

    def test_tampered_blob_is_rejected(self) -> None:
        vault = CredentialVault()
        token = bytearray(vault.seal(valid_credentials()))
        token[-1] ^= 0x01
        with pytest.raises(Exception):
            vault.open(bytes(token))


# ---------------------------------------------------------------------------
# connect_channel (Requirements 9.1, 9.2)
# ---------------------------------------------------------------------------
class TestConnectChannel:
    def test_connect_establishes_and_imports(self) -> None:
        svc, adapter = make_service()
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        assert conn.status is ConnectionStatus.CONNECTED
        # Requirement 9.2: listings and bookings imported on establishment.
        assert len(svc.get_imported_listings(conn.id)) == 1
        assert len(svc.get_synced_bookings(conn.id)) == 1
        assert adapter.listing_calls == 1
        assert adapter.booking_calls == 1

    def test_credentials_stored_encrypted_not_plaintext(self) -> None:
        svc, _ = make_service()
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        blob = svc._credentials[conn.id]
        assert isinstance(blob, bytes)
        assert b"token-abc" not in blob

    def test_connect_with_expired_credentials_rejected(self) -> None:
        svc, _ = make_service()
        expired = valid_credentials(expires_at=dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc))
        with pytest.raises(CredentialExpiredError):
            svc.connect_channel(new_uuid(), ChannelType.AIRBNB, expired)

    def test_connect_without_adapter_rejected(self) -> None:
        svc = IntegrationService(clock=_clock)
        from pricexpert.services.integration_service import AdapterNotRegisteredError

        with pytest.raises(AdapterNotRegisteredError):
            svc.connect_channel(new_uuid(), ChannelType.VRBO, valid_credentials())


# ---------------------------------------------------------------------------
# handle_webhook (Requirement 9.3)
# ---------------------------------------------------------------------------
class TestHandleWebhook:
    def test_valid_webhook_publishes_listing_data_changed(self) -> None:
        bus = EventBus()
        received: list[ListingDataChanged] = []
        bus.subscribe(ListingDataChanged, received.append)
        svc, adapter = make_service(bus=bus)
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())

        ack = svc.handle_webhook(
            ChannelType.AIRBNB, {"external_id": adapter.external_id}
        )
        assert isinstance(ack, Acknowledgement)
        assert ack.accepted
        assert ack.published_event_id is not None
        assert len(received) == 1
        assert received[0].connection_id == conn.id
        assert received[0].channel_type is ChannelType.AIRBNB

    def test_malformed_webhook_is_acknowledged_not_accepted(self) -> None:
        svc, _ = make_service()
        svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        ack = svc.handle_webhook(ChannelType.AIRBNB, {"bad": "payload"})
        assert not ack.accepted
        assert ack.published_event_id is None

    def test_webhook_for_unmapped_listing_acknowledged_without_publish(self) -> None:
        bus = EventBus()
        received: list[ListingDataChanged] = []
        bus.subscribe(ListingDataChanged, received.append)
        svc, _ = make_service(bus=bus)
        svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        ack = svc.handle_webhook(ChannelType.AIRBNB, {"external_id": "unknown"})
        assert ack.accepted
        assert ack.published_event_id is None
        assert received == []


# ---------------------------------------------------------------------------
# NEEDS_REAUTH on expiry / revocation (Requirement 9.4)
# ---------------------------------------------------------------------------
class TestNeedsReauth:
    def test_expired_credentials_pause_sync_and_notify(self) -> None:
        notifications: list[tuple] = []
        svc, _ = make_service(notifier=lambda uid, msg: notifications.append((uid, msg)))
        # Credentials valid at connect, expire shortly after.
        creds = valid_credentials(
            expires_at=dt.datetime(2025, 6, 1, 13, 0, tzinfo=dt.timezone.utc)
        )
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, creds)

        # Advance the clock past expiry by swapping the service clock.
        svc._clock = lambda: dt.datetime(2025, 6, 2, tzinfo=dt.timezone.utc)
        with pytest.raises(CredentialExpiredError):
            svc.sync_bookings(conn.id, DateRange(start=TODAY, end=TODAY))

        refreshed = svc.get_connection(conn.id)
        assert refreshed.status is ConnectionStatus.NEEDS_REAUTH
        assert refreshed.is_paused
        assert notifications  # the user was notified

    def test_revocation_webhook_marks_needs_reauth(self) -> None:
        notifications: list[tuple] = []
        svc, adapter = make_service(
            notifier=lambda uid, msg: notifications.append((uid, msg))
        )
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        ack = svc.handle_webhook(
            ChannelType.AIRBNB, {"external_id": adapter.external_id, "revoked": True}
        )
        assert ack.accepted
        assert svc.get_connection(conn.id).status is ConnectionStatus.NEEDS_REAUTH
        assert notifications

    def test_sync_on_paused_connection_raises(self) -> None:
        svc, _ = make_service()
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        svc.mark_needs_reauth(conn.id, reason="manual")
        with pytest.raises(ConnectionPausedError):
            svc.import_listings(conn.id)
        with pytest.raises(ConnectionPausedError):
            svc.sync_bookings(conn.id, DateRange(start=TODAY, end=TODAY))


# ---------------------------------------------------------------------------
# Re-authorization + reconciliation (Requirement 9.5)
# ---------------------------------------------------------------------------
class TestReauthorize:
    def test_reauthorize_resumes_and_reconciles(self) -> None:
        bus = EventBus()
        received: list[ListingDataChanged] = []
        bus.subscribe(ListingDataChanged, received.append)
        svc, adapter = make_service(bus=bus)
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())

        svc.mark_needs_reauth(conn.id, reason="expired")

        # A webhook arriving while paused is buffered, not published.
        svc.handle_webhook(ChannelType.AIRBNB, {"external_id": adapter.external_id})
        assert received == []

        result = svc.reauthorize(conn.id, valid_credentials())
        assert svc.get_connection(conn.id).status is ConnectionStatus.CONNECTED
        # Reconciliation re-imported and re-synced from the channel.
        assert result.listings_imported == 1
        assert result.bookings_synced == 1
        # The buffered drift change was replayed.
        assert result.replayed_changes == 1
        assert len(received) == 1

    def test_reauthorize_with_expired_credentials_rejected(self) -> None:
        svc, _ = make_service()
        conn = svc.connect_channel(new_uuid(), ChannelType.AIRBNB, valid_credentials())
        svc.mark_needs_reauth(conn.id, reason="expired")
        expired = valid_credentials(
            expires_at=dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)
        )
        with pytest.raises(CredentialExpiredError):
            svc.reauthorize(conn.id, expired)
        # Still paused after a failed re-auth.
        assert svc.get_connection(conn.id).status is ConnectionStatus.NEEDS_REAUTH
