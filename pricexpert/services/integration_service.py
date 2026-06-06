"""Integration / Channel Sync Service (task 12.1).

Implements the inbound half of the design's ``IntegrationService`` interface --
the bidirectional bridge between PriceXpert and external channels/PMS:

- :meth:`IntegrationService.connect_channel` -- establish a channel connection
  with valid credentials and store those credentials *encrypted at rest*
  (Requirement 9.1). Establishing a connection immediately imports the
  connection's listings, bookings, and calendar availability into PriceXpert's
  canonical model (Requirement 9.2).
- :meth:`IntegrationService.import_listings` -- pull listings from a connection
  into the canonical :class:`~pricexpert.models.Listing` model (Requirement 9.2).
- :meth:`IntegrationService.sync_bookings` -- pull bookings/availability for a
  date range into the canonical :class:`~pricexpert.models.Booking` model
  (Requirement 9.2).
- :meth:`IntegrationService.handle_webhook` -- acknowledge an inbound webhook and
  publish a :class:`~pricexpert.events.ListingDataChanged` event so the pricing
  pipeline recomputes the affected dates (Requirement 9.3).
- :meth:`IntegrationService.mark_needs_reauth` -- when a credential expires or is
  revoked, mark the connection ``NEEDS_REAUTH``, pause its sync operations, and
  notify the user (Requirement 9.4).
- :meth:`IntegrationService.reauthorize` -- when the user re-authorizes a
  ``NEEDS_REAUTH`` connection, resume sync and reconcile drifted state by
  re-importing and replaying changes buffered while paused (Requirement 9.5).

Outbound price push (``pushPrices``, Requirement 10.x / task 12.2):

- :meth:`IntegrationService.push_prices` -- push a listing's nightly prices to
  the connected channel. Pushes are *idempotent*: repeating an identical set of
  :class:`~pricexpert.models.NightlyPrice` values produces the same channel state
  with no duplicate side effects (Requirement 10.2). A failed push is retried
  with exponential backoff and, on terminal failure, queued for later retry and
  reported via a :class:`~pricexpert.events.SyncResult` failure event
  (Requirement 10.3). Internal recommended prices are never mutated by a push, so
  they remain authoritative within PriceXpert while a channel push is failing
  (Requirement 10.4).
- Auto-sync: when constructed with an :class:`~pricexpert.events.EventBus`, the
  service subscribes to :class:`~pricexpert.events.PricesComputed` and pushes the
  listing's prices to its connected channel *iff* auto-sync is enabled for the
  owning user (Requirement 10.1). Auto-sync is gated by an injectable predicate
  (typically backed by the user's ``AccountSettings.autoSyncEnabled``) and the
  prices are fetched through an injectable price-provider callback.
- Reconnection replay: when a paused connection is re-authorized (or
  :meth:`IntegrationService.replay_latest_prices` is called), the latest known
  prices for the connection's listings are re-pushed to reconcile channel state
  after failures (Requirement 10.5).

The outbound path is layered cleanly on top of the inbound connection lifecycle,
credential vault, and adapter registry: channels expose a single
:meth:`ChannelAdapter.push_prices` hook (a no-op by default) without reworking
any of the inbound contract.

Channel-adapter abstraction
---------------------------
Heterogeneous external platforms are hidden behind the :class:`ChannelAdapter`
abstraction. Each adapter translates a single :class:`~pricexpert.common.ChannelType`'s
data into PriceXpert's canonical model. The service owns the connection
lifecycle, the encrypted credential vault, and event publication; adapters stay
thin and stateless, receiving a :class:`ConnectionContext` (which carries the
*decrypted* credentials transiently) for each call. Tests supply mock adapters.

Credential storage
-------------------
Credentials are never stored in plaintext. The service holds a
:class:`CredentialVault` that encrypts each connection's credentials at rest
using an authenticated symmetric stream cipher (an HMAC-SHA256 keystream XOR
plus an HMAC integrity tag). Plaintext credentials exist only transiently inside
a :class:`ConnectionContext` while an adapter call is in flight; the
:class:`ChannelConnection` records returned to callers carry no secret material.

This module depends only on shared value types (:mod:`pricexpert.common`), the
canonical models (:class:`~pricexpert.models.Listing`,
:class:`~pricexpert.models.Booking`), and the event backbone
(:mod:`pricexpert.events`). It imports no sibling services, so it can be wired up
later without circular dependencies.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from pricexpert.common import (
    UUID,
    ChannelType,
    ConnectionStatus,
    Date,
    DateRange,
    new_uuid,
)
from pricexpert.events import (
    ChangeType,
    EventBus,
    ListingDataChanged,
    PricesComputed,
    SyncOutcome,
    SyncResult,
)
from pricexpert.models import Booking, Listing, NightlyPrice

# Default forward window (in days) used to import bookings/availability when a
# connection is established and no explicit range is supplied. One year keeps the
# pricing horizon (1..365 dates) covered.
_DEFAULT_SYNC_DAYS = 365

# Outbound price-push retry defaults (Requirement 10.3): start at 1 second and
# double on each failure, capped at 300 seconds, for up to 5 attempts total.
_DEFAULT_RETRY_BASE_SECONDS = 1.0
_DEFAULT_RETRY_FACTOR = 2.0
_DEFAULT_RETRY_MAX_SECONDS = 300.0
_DEFAULT_RETRY_MAX_ATTEMPTS = 5


def _utc_now() -> _dt.datetime:
    """Return the current time as a timezone-aware UTC timestamp."""
    return _dt.datetime.now(_dt.timezone.utc)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class IntegrationError(Exception):
    """Base class for Integration Service errors."""


class AdapterNotRegisteredError(IntegrationError):
    """Raised when no adapter is registered for a requested channel type."""


class ConnectionNotFoundError(IntegrationError):
    """Raised when a connection id does not correspond to a known connection."""


class CredentialError(IntegrationError):
    """Base class for credential problems (invalid, expired, or revoked)."""


class CredentialExpiredError(CredentialError):
    """Raised when credentials have expired (design Error Scenario 4 / Req 9.4)."""


class CredentialRevokedError(CredentialError):
    """Raised when credentials have been revoked by the channel (Req 9.4)."""


class ConnectionPausedError(IntegrationError):
    """Raised when a sync operation is attempted on a paused connection.

    A connection is paused while it is ``NEEDS_REAUTH``; affected sync operations
    are suspended until the user re-authorizes (Requirement 9.4).
    """


class WebhookError(IntegrationError):
    """Raised when an inbound webhook payload cannot be parsed."""


class PushError(IntegrationError):
    """Raised by a :class:`ChannelAdapter` when an outbound price push fails.

    Adapters may raise this (or any exception) from
    :meth:`ChannelAdapter.push_prices` to signal a transient failure; the service
    catches it, retries with exponential backoff, and emits a
    :class:`~pricexpert.events.SyncResult` failure on terminal failure
    (Requirement 10.3).
    """


# ---------------------------------------------------------------------------
# Credentials and encrypted-at-rest vault
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Credentials:
    """Channel/PMS access credentials supplied by a host.

    ``secret`` is the sensitive token/API key. ``account_id`` is the external
    account identifier the credentials authenticate. ``expires_at`` is an optional
    expiry timestamp used to detect credential expiry (Requirement 9.4).

    Instances are only held transiently: the service serializes them, encrypts
    the bytes via :class:`CredentialVault`, and discards the plaintext.
    """

    secret: str
    account_id: str = ""
    expires_at: Optional[_dt.datetime] = None

    def __post_init__(self) -> None:
        if not isinstance(self.secret, str) or not self.secret.strip():
            raise CredentialError("credential secret must be a non-empty string")

    def is_expired(self, now: Optional[_dt.datetime] = None) -> bool:
        """Return ``True`` if the credentials have an expiry that is in the past."""
        if self.expires_at is None:
            return False
        return (now or _utc_now()) >= self.expires_at

    # -- (de)serialization used only by the vault ---------------------------
    def _to_bytes(self) -> bytes:
        payload = {
            "secret": self.secret,
            "account_id": self.account_id,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def _from_bytes(cls, raw: bytes) -> "Credentials":
        payload = json.loads(raw.decode("utf-8"))
        expires_raw = payload.get("expires_at")
        expires_at = (
            _dt.datetime.fromisoformat(expires_raw) if expires_raw else None
        )
        return cls(
            secret=payload["secret"],
            account_id=payload.get("account_id", ""),
            expires_at=expires_at,
        )


class CredentialVault:
    """Encrypts and decrypts channel credentials for storage at rest.

    Confidentiality is provided by an HMAC-SHA256 keystream XOR (a stream
    cipher), and integrity/authenticity by an HMAC-SHA256 tag over the nonce and
    ciphertext. This is a self-contained symmetric at-rest encryption wrapper
    suitable for the in-memory implementation -- credentials are never persisted
    or held in plaintext form.

    The key is generated randomly per vault instance unless one is supplied,
    which keeps a single process's stored credentials decryptable across the
    connection lifecycle (connect -> sync -> reconcile) without exposing them.
    """

    _NONCE_LEN = 16
    _TAG_LEN = 32

    def __init__(self, key: Optional[bytes] = None) -> None:
        if key is None:
            key = os.urandom(32)
        if not isinstance(key, (bytes, bytearray)) or len(key) < 16:
            raise CredentialError("vault key must be at least 16 bytes")
        self._key = bytes(key)

    def _keystream(self, nonce: bytes, length: int) -> bytes:
        out = bytearray()
        counter = 0
        while len(out) < length:
            block = hmac.new(
                self._key, nonce + counter.to_bytes(8, "big"), hashlib.sha256
            ).digest()
            out.extend(block)
            counter += 1
        return bytes(out[:length])

    def encrypt(self, plaintext: bytes) -> bytes:
        """Return an authenticated ciphertext blob (nonce || tag || ciphertext)."""
        nonce = os.urandom(self._NONCE_LEN)
        keystream = self._keystream(nonce, len(plaintext))
        ciphertext = bytes(b ^ k for b, k in zip(plaintext, keystream))
        tag = hmac.new(self._key, nonce + ciphertext, hashlib.sha256).digest()
        return nonce + tag + ciphertext

    def decrypt(self, token: bytes) -> bytes:
        """Verify and decrypt a blob produced by :meth:`encrypt`."""
        if len(token) < self._NONCE_LEN + self._TAG_LEN:
            raise CredentialError("stored credential blob is malformed")
        nonce = token[: self._NONCE_LEN]
        tag = token[self._NONCE_LEN : self._NONCE_LEN + self._TAG_LEN]
        ciphertext = token[self._NONCE_LEN + self._TAG_LEN :]
        expected = hmac.new(self._key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise CredentialError("stored credential failed integrity check")
        keystream = self._keystream(nonce, len(ciphertext))
        return bytes(b ^ k for b, k in zip(ciphertext, keystream))

    # -- typed convenience wrappers -----------------------------------------
    def seal(self, credentials: Credentials) -> bytes:
        """Encrypt ``credentials`` into an at-rest blob."""
        return self.encrypt(credentials._to_bytes())

    def open(self, token: bytes) -> Credentials:
        """Decrypt a blob back into :class:`Credentials`."""
        return Credentials._from_bytes(self.decrypt(token))


# ---------------------------------------------------------------------------
# Adapter abstraction and DTOs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConnectionContext:
    """Per-call context handed to a :class:`ChannelAdapter`.

    Carries the connection identity and the *decrypted* credentials. The context
    is constructed transiently for the duration of an adapter call and never
    stored, so plaintext credentials do not outlive the call.
    """

    connection_id: UUID
    user_id: UUID
    channel_type: ChannelType
    credentials: Credentials


@dataclass(frozen=True)
class WebhookChange:
    """Normalized result of parsing an inbound webhook payload.

    Adapters translate a channel-specific payload into this canonical shape so
    the service can map it to a listing and publish a
    :class:`~pricexpert.events.ListingDataChanged` event.
    """

    external_id: str
    affected_range: DateRange
    change_type: ChangeType = ChangeType.CALENDAR
    #: Set when the webhook signals that the channel revoked the connection's
    #: credentials; the service responds by marking the connection NEEDS_REAUTH.
    credential_revoked: bool = False


@dataclass(frozen=True)
class Acknowledgement:
    """Returned from :meth:`IntegrationService.handle_webhook`.

    ``accepted`` indicates whether the webhook was processed; ``published_event_id``
    is the id of the :class:`~pricexpert.events.ListingDataChanged` event when one
    was published (``None`` otherwise, e.g. for a paused connection or unmapped
    listing).
    """

    accepted: bool
    detail: str = ""
    published_event_id: Optional[UUID] = None
    connection_id: Optional[UUID] = None


class ChannelAdapter(ABC):
    """Translates one channel/PMS's data into PriceXpert's canonical model.

    Adapters are thin and stateless: the service owns connections, credentials,
    and event publication and passes a :class:`ConnectionContext` per call. A
    future task can add a ``push_prices(ctx, prices)`` method here to support
    outbound sync (Requirement 10.x) without disturbing the inbound contract.
    """

    @property
    @abstractmethod
    def channel_type(self) -> ChannelType:
        """The single channel type this adapter handles."""

    def verify_credentials(self, credentials: Credentials) -> None:
        """Validate credentials, raising a :class:`CredentialError` if unusable.

        The default implementation accepts any well-formed credentials. Expiry is
        detected by the service (which owns the authoritative clock), so adapters
        need not re-check it here; override to perform a real auth handshake.
        """
        return None

    @abstractmethod
    def fetch_listings(self, ctx: ConnectionContext) -> Sequence[Listing]:
        """Return the connection's listings in canonical form."""

    @abstractmethod
    def fetch_bookings(
        self, ctx: ConnectionContext, date_range: DateRange
    ) -> Sequence[Booking]:
        """Return the connection's bookings/availability for ``date_range``."""

    @abstractmethod
    def parse_webhook(self, payload: object) -> WebhookChange:
        """Translate a channel-specific webhook payload into a :class:`WebhookChange`.

        Implementations should raise :class:`WebhookError` for malformed payloads.
        """

    def push_prices(
        self,
        ctx: ConnectionContext,
        listing_id: UUID,
        prices: Sequence[NightlyPrice],
    ) -> None:
        """Push a listing's canonical nightly prices to the external channel.

        This is the outbound counterpart to the inbound fetch/parse methods. The
        default implementation is a **no-op**: channels that do not support
        outbound price sync accept the push without side effects, so existing
        inbound-only adapters keep working unchanged.

        Override this to perform a real push. Implementations SHOULD be idempotent
        with respect to ``(listing_id, date, price)`` -- the service additionally
        deduplicates identical pushes -- and SHOULD raise :class:`PushError` (or
        any exception) to signal a transient failure so the service retries with
        exponential backoff (Requirement 10.3).
        """
        return None


# ---------------------------------------------------------------------------
# Connection record and reconciliation result
# ---------------------------------------------------------------------------
@dataclass
class ChannelConnection:
    """A host's connection to an external channel/PMS.

    Carries no secret material -- credentials live encrypted in the
    :class:`CredentialVault`, keyed by :attr:`id`.
    """

    user_id: UUID
    channel_type: ChannelType
    id: UUID = field(default_factory=new_uuid)
    status: ConnectionStatus = ConnectionStatus.CONNECTED
    created_at: _dt.datetime = field(default_factory=_utc_now)
    updated_at: _dt.datetime = field(default_factory=_utc_now)
    last_imported_at: Optional[_dt.datetime] = None
    last_synced_at: Optional[_dt.datetime] = None
    reauth_reason: Optional[str] = None

    @property
    def is_paused(self) -> bool:
        """``True`` while sync is suspended (the connection is NEEDS_REAUTH)."""
        return self.status is ConnectionStatus.NEEDS_REAUTH


@dataclass(frozen=True)
class ReconciliationResult:
    """Summary of a :meth:`IntegrationService.reauthorize` reconciliation pass."""

    connection_id: UUID
    listings_imported: int
    bookings_synced: int
    replayed_changes: int
    published_event_ids: Tuple[UUID, ...]
    #: Number of listings whose latest prices were re-pushed to reconcile channel
    #: state after reconnection (Requirement 10.5).
    replayed_pushes: int = 0


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential-backoff schedule for failed outbound price pushes.

    The delay applied after the ``n``-th failed attempt (1-indexed) is
    ``min(base_seconds * factor**(n-1), max_seconds)``. With the defaults this is
    1s, 2s, 4s, 8s, ... capped at 300s, for up to :attr:`max_attempts` attempts
    (Requirement 10.3).
    """

    base_seconds: float = _DEFAULT_RETRY_BASE_SECONDS
    factor: float = _DEFAULT_RETRY_FACTOR
    max_seconds: float = _DEFAULT_RETRY_MAX_SECONDS
    max_attempts: int = _DEFAULT_RETRY_MAX_ATTEMPTS

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise IntegrationError("RetryPolicy.max_attempts must be >= 1")
        if self.base_seconds < 0 or self.max_seconds < 0:
            raise IntegrationError("RetryPolicy delays must be non-negative")
        if self.factor < 1:
            raise IntegrationError("RetryPolicy.factor must be >= 1")

    def delay_for(self, attempt: int) -> float:
        """Return the backoff delay (seconds) to wait after a failed ``attempt``."""
        delay = self.base_seconds * (self.factor ** max(0, attempt - 1))
        return min(delay, self.max_seconds)


@dataclass(frozen=True)
class PendingPush:
    """A price push that failed terminally and is queued for later retry.

    Held per ``(connection_id, listing_id)`` so a reconnection can replay the
    latest prices to reconcile channel state (Requirement 10.5).
    """

    connection_id: UUID
    listing_id: UUID
    prices: Tuple[NightlyPrice, ...]
    attempts: int
    queued_at: _dt.datetime = field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class IntegrationService:
    """Connects channels/PMS, imports data, and handles inbound webhooks.

    The service keeps in-memory state: registered adapters (one per channel
    type), the connection records, an encrypted credential vault, the imported
    canonical listings/bookings per connection, an external-id index used to map
    webhooks to listings, and a per-connection buffer of changes that arrived
    while the connection was paused (used to reconcile drift on re-auth).
    """

    def __init__(
        self,
        *,
        event_bus: Optional[EventBus] = None,
        vault: Optional[CredentialVault] = None,
        notifier: Optional[Callable[[UUID, str], None]] = None,
        clock: Callable[[], _dt.datetime] = _utc_now,
        auto_sync_enabled: Optional[Callable[[UUID], bool]] = None,
        price_provider: Optional[
            Callable[[UUID, DateRange], Sequence[NightlyPrice]]
        ] = None,
        retry_policy: Optional[RetryPolicy] = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._bus = event_bus
        self._vault = vault if vault is not None else CredentialVault()
        self._notifier = notifier
        self._clock = clock

        # Outbound price-push collaborators (Requirement 10.x).
        # Auto-sync gate: given an owning user id, returns whether prices should be
        # pushed automatically. Defaults to enabled, mirroring AccountSettings'
        # ``autoSyncEnabled`` default; inject a settings-backed predicate to honor
        # per-user configuration (Requirement 10.1).
        self._auto_sync_enabled = (
            auto_sync_enabled if auto_sync_enabled is not None else (lambda _user_id: True)
        )
        # Price provider: looks up the computed NightlyPrice records for a listing
        # and date range when a PricesComputed event fires. PricesComputed carries
        # only ids/ranges, so the service fetches the concrete prices here.
        self._price_provider = price_provider
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleeper = sleeper

        self._adapters: Dict[ChannelType, ChannelAdapter] = {}
        self._connections: Dict[UUID, ChannelConnection] = {}
        # connection_id -> encrypted credential blob (never plaintext).
        self._credentials: Dict[UUID, bytes] = {}
        # connection_id -> imported canonical listings.
        self._listings: Dict[UUID, List[Listing]] = {}
        # connection_id -> synced canonical bookings.
        self._bookings: Dict[UUID, List[Booking]] = {}
        # (channel_type, external_id) -> (connection_id, listing_id).
        self._external_index: Dict[Tuple[ChannelType, str], Tuple[UUID, UUID]] = {}
        # connection_id -> last date range synced (for reconciliation defaults).
        self._last_sync_range: Dict[UUID, DateRange] = {}
        # connection_id -> changes buffered while paused (drift to reconcile).
        self._drift: Dict[UUID, List[WebhookChange]] = {}
        # listing_id -> connection_id that owns it (for outbound price push).
        self._listing_connections: Dict[UUID, UUID] = {}
        # (connection_id, listing_id) -> digest of the last successfully pushed
        # price set (idempotency / dedupe, Requirement 10.2).
        self._pushed_hashes: Dict[Tuple[UUID, UUID], str] = {}
        # listing_id -> (connection_id, latest prices) for reconnection replay.
        self._latest_prices: Dict[UUID, Tuple[UUID, List[NightlyPrice]]] = {}
        # (connection_id, listing_id) -> pushes that failed terminally and are
        # queued for retry/replay (Requirement 10.3 / 10.5).
        self._pending_pushes: Dict[Tuple[UUID, UUID], PendingPush] = {}

        # Auto-sync (Requirement 10.1): react to PricesComputed on the bus. The
        # handle is retained so the subscription can be torn down via close().
        self._prices_subscription = None
        if self._bus is not None:
            self._prices_subscription = self._bus.subscribe(
                PricesComputed, self._on_prices_computed
            )

    # -- adapter registry ---------------------------------------------------
    def register_adapter(self, adapter: ChannelAdapter) -> None:
        """Register a :class:`ChannelAdapter` for its channel type."""
        if not isinstance(adapter, ChannelAdapter):
            raise TypeError(
                f"adapter must be a ChannelAdapter, got {type(adapter).__name__}"
            )
        self._adapters[adapter.channel_type] = adapter

    def _adapter_for(self, channel_type: ChannelType) -> ChannelAdapter:
        adapter = self._adapters.get(channel_type)
        if adapter is None:
            raise AdapterNotRegisteredError(
                f"no adapter registered for channel {channel_type}"
            )
        return adapter

    # -- connection lookup --------------------------------------------------
    def get_connection(self, connection_id: UUID) -> ChannelConnection:
        """Return the connection record for ``connection_id``."""
        connection = self._connections.get(connection_id)
        if connection is None:
            raise ConnectionNotFoundError(f"unknown connection {connection_id}")
        return connection

    def _context(self, connection: ChannelConnection) -> ConnectionContext:
        """Build a transient context with decrypted credentials for adapter calls."""
        token = self._credentials.get(connection.id)
        if token is None:
            raise CredentialError(
                f"no stored credentials for connection {connection.id}"
            )
        credentials = self._vault.open(token)
        return ConnectionContext(
            connection_id=connection.id,
            user_id=connection.user_id,
            channel_type=connection.channel_type,
            credentials=credentials,
        )

    # -- connect (Requirements 9.1, 9.2) ------------------------------------
    def connect_channel(
        self,
        user_id: UUID,
        channel_type: ChannelType,
        credentials: Credentials,
        *,
        sync_range: Optional[DateRange] = None,
    ) -> ChannelConnection:
        """Establish a connection and import its data.

        Validates credentials via the channel adapter, stores them encrypted at
        rest (Requirement 9.1), then imports the connection's listings and
        bookings/availability into the canonical model (Requirement 9.2).

        Raises:
            AdapterNotRegisteredError: if no adapter handles ``channel_type``.
            CredentialError: if the credentials are invalid or already expired.
        """
        if not isinstance(credentials, Credentials):
            raise CredentialError("credentials must be a Credentials instance")
        adapter = self._adapter_for(channel_type)

        # Reject connecting with expired/invalid credentials up front.
        if credentials.is_expired(self._clock()):
            raise CredentialExpiredError("cannot connect with expired credentials")
        adapter.verify_credentials(credentials)

        connection = ChannelConnection(user_id=user_id, channel_type=channel_type)
        # Store credentials ENCRYPTED at rest; the plaintext is not retained.
        self._credentials[connection.id] = self._vault.seal(credentials)
        self._connections[connection.id] = connection
        self._listings[connection.id] = []
        self._bookings[connection.id] = []
        self._drift[connection.id] = []

        # Requirement 9.2: importing on establishment.
        self.import_listings(connection.id)
        self.sync_bookings(
            connection.id, sync_range if sync_range is not None else self._default_range()
        )
        return connection

    def _default_range(self) -> DateRange:
        today = self._clock().date()
        return DateRange(start=today, end=today + _dt.timedelta(days=_DEFAULT_SYNC_DAYS - 1))

    # -- import / sync (Requirement 9.2) ------------------------------------
    def import_listings(self, connection_id: UUID) -> List[Listing]:
        """Import the connection's listings into the canonical model.

        Raises:
            ConnectionPausedError: if the connection is paused (NEEDS_REAUTH).
        """
        connection = self.get_connection(connection_id)
        self._ensure_active(connection)
        self._ensure_credentials_fresh(connection)

        adapter = self._adapter_for(connection.channel_type)
        listings = list(adapter.fetch_listings(self._context(connection)))
        self._listings[connection_id] = listings

        # Rebuild the external-id index for this connection so inbound webhooks
        # can be mapped to canonical listings.
        self._index_listings(connection, listings)

        connection.last_imported_at = self._clock()
        connection.updated_at = connection.last_imported_at
        return listings

    def _index_listings(
        self, connection: ChannelConnection, listings: Sequence[Listing]
    ) -> None:
        # Drop any prior entries for this connection before reindexing.
        stale = [
            key
            for key, (conn_id, _listing_id) in self._external_index.items()
            if conn_id == connection.id
        ]
        for key in stale:
            del self._external_index[key]
        # Drop prior listing->connection entries owned by this connection too.
        stale_listings = [
            listing_id
            for listing_id, conn_id in self._listing_connections.items()
            if conn_id == connection.id
        ]
        for listing_id in stale_listings:
            del self._listing_connections[listing_id]
        for listing in listings:
            # Map the listing to its owning connection for outbound price push.
            self._listing_connections[listing.id] = connection.id
            for ref in listing.external_refs:
                self._external_index[(ref.channel_type, ref.external_id)] = (
                    connection.id,
                    listing.id,
                )

    def sync_bookings(
        self, connection_id: UUID, date_range: DateRange
    ) -> List[Booking]:
        """Import the connection's bookings/availability for ``date_range``.

        Raises:
            ConnectionPausedError: if the connection is paused (NEEDS_REAUTH).
        """
        if not isinstance(date_range, DateRange):
            raise IntegrationError("date_range must be a DateRange")
        connection = self.get_connection(connection_id)
        self._ensure_active(connection)
        self._ensure_credentials_fresh(connection)

        adapter = self._adapter_for(connection.channel_type)
        bookings = list(adapter.fetch_bookings(self._context(connection), date_range))
        self._bookings[connection_id] = bookings
        self._last_sync_range[connection_id] = date_range

        connection.last_synced_at = self._clock()
        connection.updated_at = connection.last_synced_at
        return bookings

    def get_imported_listings(self, connection_id: UUID) -> List[Listing]:
        """Return the listings most recently imported for ``connection_id``."""
        self.get_connection(connection_id)
        return list(self._listings.get(connection_id, []))

    def get_synced_bookings(self, connection_id: UUID) -> List[Booking]:
        """Return the bookings most recently synced for ``connection_id``."""
        self.get_connection(connection_id)
        return list(self._bookings.get(connection_id, []))

    # -- webhook handling (Requirement 9.3) ---------------------------------
    def handle_webhook(
        self, channel_type: ChannelType, payload: object
    ) -> Acknowledgement:
        """Acknowledge an inbound webhook and publish ``ListingDataChanged``.

        For a valid webhook that maps to a known listing on an active connection,
        a :class:`~pricexpert.events.ListingDataChanged` event is published so the
        pricing pipeline recomputes the affected dates (Requirement 9.3).

        Special cases:
          * A malformed payload is acknowledged as not accepted.
          * A credential-revocation webhook marks the connection NEEDS_REAUTH
            (Requirement 9.4) and publishes no data-change event.
          * A webhook for a paused connection is acknowledged and its change is
            buffered as drift to be replayed on re-auth (Requirement 9.5); no
            event is published while paused.
        """
        adapter = self._adapter_for(channel_type)
        try:
            change = adapter.parse_webhook(payload)
        except WebhookError as exc:
            return Acknowledgement(accepted=False, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - normalize adapter parse failures
            return Acknowledgement(
                accepted=False, detail=f"could not parse webhook: {exc}"
            )

        mapping = self._external_index.get((channel_type, change.external_id))
        if mapping is None:
            # Acknowledged so the channel does not retry, but nothing to publish.
            return Acknowledgement(
                accepted=True,
                detail=f"no listing mapped to external id {change.external_id!r}",
            )
        connection_id, listing_id = mapping
        connection = self._connections.get(connection_id)
        if connection is None:
            return Acknowledgement(
                accepted=True, detail="connection no longer exists"
            )

        # Channel signalled that credentials were revoked.
        if change.credential_revoked:
            self.mark_needs_reauth(connection_id, reason="credentials revoked by channel")
            return Acknowledgement(
                accepted=True,
                detail="connection marked NEEDS_REAUTH",
                connection_id=connection_id,
            )

        # Paused connection: buffer the change as drift, do not publish.
        if connection.is_paused:
            self._drift.setdefault(connection_id, []).append(change)
            return Acknowledgement(
                accepted=True,
                detail="connection paused; change buffered for reconciliation",
                connection_id=connection_id,
            )

        event = ListingDataChanged(
            listing_id=listing_id,
            affected_range=change.affected_range,
            change_type=change.change_type,
            channel_type=channel_type,
            connection_id=connection_id,
        )
        self._publish(event)
        return Acknowledgement(
            accepted=True,
            detail="ListingDataChanged published",
            published_event_id=event.event_id,
            connection_id=connection_id,
        )

    # -- credential expiry / re-auth (Requirements 9.4, 9.5) ----------------
    def mark_needs_reauth(
        self, connection_id: UUID, *, reason: str = "credentials expired"
    ) -> ChannelConnection:
        """Mark a connection NEEDS_REAUTH, pause its sync, and notify the user.

        Idempotent: re-marking an already-paused connection refreshes the reason
        without re-notifying spuriously beyond a single notification per call.
        """
        connection = self.get_connection(connection_id)
        connection.status = ConnectionStatus.NEEDS_REAUTH
        connection.reauth_reason = reason
        connection.updated_at = self._clock()
        self._notify(
            connection.user_id,
            f"Channel connection {connection_id} needs re-authorization: {reason}",
        )
        return connection

    def reauthorize(
        self,
        connection_id: UUID,
        credentials: Credentials,
        *,
        sync_range: Optional[DateRange] = None,
    ) -> ReconciliationResult:
        """Re-authorize a NEEDS_REAUTH connection, resume sync, and reconcile drift.

        Validates and stores the new credentials encrypted, returns the
        connection to ``CONNECTED``, re-imports listings and re-syncs bookings to
        pick up drifted state, and replays any changes buffered while the
        connection was paused as :class:`~pricexpert.events.ListingDataChanged`
        events (Requirement 9.5).

        Raises:
            CredentialError: if the new credentials are invalid or expired.
        """
        if not isinstance(credentials, Credentials):
            raise CredentialError("credentials must be a Credentials instance")
        connection = self.get_connection(connection_id)
        adapter = self._adapter_for(connection.channel_type)

        if credentials.is_expired(self._clock()):
            raise CredentialExpiredError("cannot re-authorize with expired credentials")
        adapter.verify_credentials(credentials)

        # Store the refreshed credentials encrypted and resume the connection.
        self._credentials[connection_id] = self._vault.seal(credentials)
        connection.status = ConnectionStatus.CONNECTED
        connection.reauth_reason = None
        connection.updated_at = self._clock()

        # Reconcile drifted state: re-import and re-sync from the channel.
        listings = self.import_listings(connection_id)
        reconcile_range = (
            sync_range
            if sync_range is not None
            else self._last_sync_range.get(connection_id, self._default_range())
        )
        bookings = self.sync_bookings(connection_id, reconcile_range)

        # Replay changes buffered while paused so downstream pricing catches up.
        buffered = self._drift.get(connection_id, [])
        published: List[UUID] = []
        for change in buffered:
            mapping = self._external_index.get(
                (connection.channel_type, change.external_id)
            )
            if mapping is None:
                continue
            _conn_id, listing_id = mapping
            event = ListingDataChanged(
                listing_id=listing_id,
                affected_range=change.affected_range,
                change_type=change.change_type,
                channel_type=connection.channel_type,
                connection_id=connection_id,
            )
            self._publish(event)
            published.append(event.event_id)
        self._drift[connection_id] = []

        # Reconnection replay (Requirement 10.5): re-push the latest known prices
        # for this connection's listings to reconcile channel state after the
        # outage. Forces the push so it happens even if the price set is unchanged.
        replayed_results = self.replay_latest_prices(connection_id)

        return ReconciliationResult(
            connection_id=connection_id,
            listings_imported=len(listings),
            bookings_synced=len(bookings),
            replayed_changes=len(published),
            published_event_ids=tuple(published),
            replayed_pushes=len(replayed_results),
        )

    # -- outbound price push (Requirements 10.1-10.5) -----------------------
    def push_prices(
        self,
        listing_id: UUID,
        prices: Sequence[NightlyPrice],
        *,
        force: bool = False,
    ) -> SyncResult:
        """Push a listing's nightly prices to its connected channel.

        Idempotent (Requirement 10.2): pushing an identical set of
        :class:`~pricexpert.models.NightlyPrice` values more than once produces
        the same channel state and performs no duplicate side effect -- the
        repeat is short-circuited to a no-op success. On failure the push is
        retried with exponential backoff (Requirement 10.3); after the attempts
        are exhausted the push is queued for later replay and a
        :class:`~pricexpert.events.SyncResult` failure event is emitted. The
        internal recommended prices are never mutated here, so they stay
        authoritative within PriceXpert while a push is failing (Requirement 10.4).

        Args:
            listing_id: The canonical listing whose prices to push.
            prices: The nightly prices to push (any iterable of
                :class:`~pricexpert.models.NightlyPrice`).
            force: When ``True``, bypass the idempotency dedupe and push even if
                the price set is unchanged (used by reconnection replay).

        Returns:
            A :class:`~pricexpert.events.SyncResult` describing the outcome.

        Raises:
            ConnectionNotFoundError: if no connection owns ``listing_id``.
            ConnectionPausedError: if the owning connection is paused
                (NEEDS_REAUTH); the latest prices are replayed on re-auth instead.
        """
        prices = self._coerce_prices(listing_id, prices)
        connection = self._connection_for_listing(listing_id)
        if connection.is_paused:
            # Remember the prices so they replay on reconnection (Req 10.5), then
            # refuse the push while paused (consistent with import/sync).
            self._latest_prices[listing_id] = (connection.id, list(prices))
            raise ConnectionPausedError(
                f"connection {connection.id} is {connection.status.value}; "
                "prices will be replayed on re-authorization"
            )
        return self._attempt_push(connection, listing_id, prices, force=force)

    def replay_latest_prices(self, connection_id: UUID) -> List[SyncResult]:
        """Re-push the latest known prices for every listing on ``connection_id``.

        Used to reconcile channel state after a connection is restored following
        failures (Requirement 10.5). Pushes are forced so reconciliation happens
        even when the price set is unchanged since the last successful push.
        Returns one :class:`~pricexpert.events.SyncResult` per replayed listing.
        """
        connection = self.get_connection(connection_id)
        self._ensure_active(connection)
        results: List[SyncResult] = []
        for listing_id, (conn_id, prices) in list(self._latest_prices.items()):
            if conn_id != connection_id or not prices:
                continue
            results.append(
                self._attempt_push(connection, listing_id, list(prices), force=True)
            )
        return results

    def pending_pushes(self) -> List[PendingPush]:
        """Return the price pushes currently queued for retry (Requirement 10.3)."""
        return list(self._pending_pushes.values())

    def close(self) -> None:
        """Tear down the PricesComputed subscription, if any."""
        if self._prices_subscription is not None:
            self._prices_subscription.unsubscribe()
            self._prices_subscription = None

    def _on_prices_computed(self, event: PricesComputed) -> None:
        """Auto-sync handler: push prices when a computation completes (Req 10.1)."""
        listing_id = event.listing_id
        connection_id = self._listing_connections.get(listing_id)
        if connection_id is None:
            return  # listing is not connected to any channel; nothing to push.
        connection = self._connections.get(connection_id)
        if connection is None or connection.is_paused:
            return  # paused/unknown: prices are replayed on reconnection (Req 10.5).
        # Requirement 10.1: only push WHERE auto-sync is enabled for the user.
        if not self._auto_sync_enabled(connection.user_id):
            return
        if self._price_provider is None:
            return  # no way to fetch the concrete prices for this event.
        prices = self._coerce_prices(
            listing_id, self._price_provider(listing_id, event.affected_range)
        )
        if not prices:
            return
        self._attempt_push(connection, listing_id, prices, force=False)

    def _attempt_push(
        self,
        connection: ChannelConnection,
        listing_id: UUID,
        prices: List[NightlyPrice],
        *,
        force: bool,
    ) -> SyncResult:
        """Push with idempotent dedupe and exponential-backoff retry."""
        key = (connection.id, listing_id)
        digest = self._price_digest(listing_id, prices)
        # Always remember the latest prices so a reconnection can replay them.
        self._latest_prices[listing_id] = (connection.id, list(prices))

        # Idempotency / dedupe (Requirement 10.2): an identical set already pushed
        # successfully yields the same channel state with no duplicate side effect.
        if not force and self._pushed_hashes.get(key) == digest:
            result = SyncResult.success(
                listing_id=listing_id,
                channel_type=connection.channel_type,
                detail="identical price set already in sync; no-op",
                connection_id=connection.id,
            )
            self._publish_sync(result)
            return result

        adapter = self._adapter_for(connection.channel_type)
        policy = self._retry_policy
        last_exc: Optional[BaseException] = None
        for attempt in range(1, policy.max_attempts + 1):
            try:
                adapter.push_prices(self._context(connection), listing_id, list(prices))
            except Exception as exc:  # noqa: BLE001 - any adapter failure is retryable
                last_exc = exc
                if attempt < policy.max_attempts:
                    self._sleeper(policy.delay_for(attempt))
                    continue
                break
            else:
                # Success: record digest for idempotency, clear any queued retry.
                self._pushed_hashes[key] = digest
                self._pending_pushes.pop(key, None)
                result = SyncResult.success(
                    listing_id=listing_id,
                    channel_type=connection.channel_type,
                    detail=f"pushed {len(prices)} nightly price(s)",
                    connection_id=connection.id,
                )
                self._publish_sync(result)
                return result

        # Terminal failure (Requirement 10.3): queue for retry and emit failure.
        self._pending_pushes[key] = PendingPush(
            connection_id=connection.id,
            listing_id=listing_id,
            prices=tuple(prices),
            attempts=policy.max_attempts,
        )
        result = SyncResult.failure(
            listing_id=listing_id,
            channel_type=connection.channel_type,
            detail=(
                f"push failed after {policy.max_attempts} attempt(s): {last_exc}"
            ),
            connection_id=connection.id,
        )
        self._publish_sync(result)
        return result

    def _connection_for_listing(self, listing_id: UUID) -> ChannelConnection:
        connection_id = self._listing_connections.get(listing_id)
        if connection_id is None:
            raise ConnectionNotFoundError(
                f"no connection owns listing {listing_id}"
            )
        return self.get_connection(connection_id)

    @staticmethod
    def _coerce_prices(
        listing_id: UUID, prices: Sequence[NightlyPrice]
    ) -> List[NightlyPrice]:
        """Validate and materialize the price set for ``listing_id``."""
        materialized = list(prices)
        for price in materialized:
            if not isinstance(price, NightlyPrice):
                raise IntegrationError(
                    "prices must be NightlyPrice instances, "
                    f"got {type(price).__name__}"
                )
            if price.listing_id != listing_id:
                raise IntegrationError(
                    f"price for listing {price.listing_id} does not belong to "
                    f"listing {listing_id}"
                )
        return materialized

    @staticmethod
    def _price_digest(listing_id: UUID, prices: Sequence[NightlyPrice]) -> str:
        """Return a stable hash over the (listing, date, price) push payload.

        Order-independent: prices are sorted by date so that the same set of
        nightly prices always hashes identically regardless of iteration order
        (Requirement 10.2).
        """
        items = sorted(
            (price.date.isoformat(), str(price.final_price)) for price in prices
        )
        payload = json.dumps(
            [str(listing_id), items], separators=(",", ":"), sort_keys=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _publish_sync(self, result: SyncResult) -> None:
        if self._bus is not None:
            self._bus.publish(result)

    # -- internal helpers ---------------------------------------------------
    def _ensure_active(self, connection: ChannelConnection) -> None:
        if connection.is_paused:
            raise ConnectionPausedError(
                f"connection {connection.id} is {connection.status.value}; "
                "re-authorize before syncing"
            )

    def _ensure_credentials_fresh(self, connection: ChannelConnection) -> None:
        """Detect credential expiry and pause the connection if expired (Req 9.4)."""
        token = self._credentials.get(connection.id)
        if token is None:
            raise CredentialError(
                f"no stored credentials for connection {connection.id}"
            )
        credentials = self._vault.open(token)
        if credentials.is_expired(self._clock()):
            self.mark_needs_reauth(connection.id, reason="credentials expired")
            raise CredentialExpiredError(
                f"credentials for connection {connection.id} have expired"
            )

    def _publish(self, event: ListingDataChanged) -> None:
        if self._bus is not None:
            self._bus.publish(event)

    def _notify(self, user_id: UUID, message: str) -> None:
        if self._notifier is not None:
            self._notifier(user_id, message)


__all__ = [
    "IntegrationService",
    "ChannelAdapter",
    "ConnectionContext",
    "ChannelConnection",
    "Credentials",
    "CredentialVault",
    "WebhookChange",
    "Acknowledgement",
    "ReconciliationResult",
    "RetryPolicy",
    "PendingPush",
    "IntegrationError",
    "AdapterNotRegisteredError",
    "ConnectionNotFoundError",
    "CredentialError",
    "CredentialExpiredError",
    "CredentialRevokedError",
    "ConnectionPausedError",
    "WebhookError",
    "PushError",
]
