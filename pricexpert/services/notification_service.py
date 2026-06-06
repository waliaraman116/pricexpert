"""Notification Service (task 14.1).

Implements Component 9 from the design: delivers alerts for sync failures (and,
more generally, price changes and market shifts) to users via pluggable delivery
channels (email/push), honoring each user's per-channel and frequency
preferences.

The service is wired to the event-driven backbone: it takes an
:class:`~pricexpert.events.EventBus` as a constructor dependency and subscribes
to :class:`~pricexpert.events.SyncResult` events, reacting only to *failures*
(Requirement 12.1). Because a ``SyncResult`` identifies a connection/listing
rather than a user, the service resolves the owning user via an injectable
``user_resolver`` and/or the lightweight ownership registries
(:meth:`register_connection_owner`, :meth:`register_listing_owner`) so it stays
decoupled from the Integration Service (built in a later task).

Requirements traceability:

- **12.1** -- a ``SyncResult`` *failure* for a user's connection triggers a
  notification delivered to that user.
- **12.2** -- notifications are delivered only through the channels enabled in
  the user's :class:`NotificationPreferences`.
- **12.3** -- when a user's frequency preference is ``DIGEST``, notifications are
  aggregated into a single digest per rolling 24-hour window rather than being
  sent immediately.
- **12.4** -- updated preferences apply to every subsequent notification.

Delivery is performed through a pluggable :class:`DeliveryChannel` abstraction.
An :class:`InMemoryDeliveryChannel` provides mock, in-process delivery that
records what was sent, which is convenient for tests and local wiring; a real
email/push provider can be substituted without changing callers.

State is held in memory; the public contract is storage/transport agnostic so a
durable queue and real providers can be substituted later.
"""

from __future__ import annotations

import abc
import datetime as _datetime
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

from pricexpert.common import UUID, new_uuid, parse_uuid
from pricexpert.events import EventBus, SyncResult

# Accept either a parsed identifier or its string form at the service boundary.
IdLike = Union[UUID, str]

#: Length of the rolling digest window (Requirement 12.3): all notifications
#: buffered within 24 hours of the window's first item are aggregated into a
#: single digest, and at most one digest is emitted per window.
DEFAULT_DIGEST_WINDOW = _datetime.timedelta(hours=24)


def _now() -> _datetime.datetime:
    """Return the current time as a timezone-aware UTC timestamp."""
    return _datetime.datetime.now(_datetime.timezone.utc)


class NotificationChannel(str, Enum):
    """A transport over which a notification can be delivered."""

    EMAIL = "EMAIL"
    PUSH = "PUSH"


#: Deterministic delivery order so multi-channel fan-out is reproducible.
_CHANNEL_ORDER: Tuple[NotificationChannel, ...] = (
    NotificationChannel.EMAIL,
    NotificationChannel.PUSH,
)


class NotificationFrequency(str, Enum):
    """How often a user wants notifications delivered."""

    IMMEDIATE = "IMMEDIATE"
    DIGEST = "DIGEST"


class NotificationCategory(str, Enum):
    """What a notification is about (used for routing/labeling)."""

    SYNC_FAILURE = "SYNC_FAILURE"
    PRICE_CHANGE = "PRICE_CHANGE"
    MARKET_SHIFT = "MARKET_SHIFT"
    DIGEST = "DIGEST"
    GENERAL = "GENERAL"


class NotificationError(Exception):
    """Base class for Notification Service errors that are not input-validation
    failures (those raise :class:`ValueError`)."""


# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True)
class Notification:
    """An alert to deliver to a user.

    ``created_at`` defaults to the current UTC time and is used to order items
    within a digest. ``metadata`` carries structured context (e.g. the channel
    type and listing id behind a sync failure) without forcing it into the
    human-readable ``body``.
    """

    subject: str
    category: NotificationCategory = NotificationCategory.GENERAL
    body: str = ""
    listing_id: Optional[UUID] = None
    created_at: _datetime.datetime = field(default_factory=_now)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("notification subject must be a non-empty string")
        if not isinstance(self.category, NotificationCategory):
            raise ValueError("category must be a NotificationCategory")


@dataclass(frozen=True, kw_only=True)
class NotificationPreferences:
    """Per-user delivery preferences.

    ``enabled_channels`` is the set of channels the user accepts (Requirement
    12.2); ``frequency`` selects immediate vs. digest delivery (Requirement
    12.3). By default both channels are enabled and delivery is immediate.
    """

    user_id: UUID
    enabled_channels: FrozenSet[NotificationChannel] = field(
        default_factory=lambda: frozenset(NotificationChannel)
    )
    frequency: NotificationFrequency = NotificationFrequency.IMMEDIATE

    def __post_init__(self) -> None:
        object.__setattr__(self, "user_id", parse_uuid(self.user_id))
        channels = frozenset(self.enabled_channels)
        for ch in channels:
            if not isinstance(ch, NotificationChannel):
                raise ValueError(
                    f"enabled_channels must contain NotificationChannel values, "
                    f"got {ch!r}"
                )
        object.__setattr__(self, "enabled_channels", channels)
        if not isinstance(self.frequency, NotificationFrequency):
            raise ValueError("frequency must be a NotificationFrequency")

    def is_channel_enabled(self, channel: NotificationChannel) -> bool:
        """Return whether ``channel`` is enabled for the user."""
        return channel in self.enabled_channels

    @classmethod
    def default(cls, user_id: IdLike) -> "NotificationPreferences":
        """Return the default preferences (all channels, immediate) for a user."""
        return cls(user_id=parse_uuid(user_id))


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of a :meth:`NotificationService.send_notification` call.

    - ``delivered_channels`` -- the channels the notification was actually
      delivered through (empty when deferred or suppressed).
    - ``deferred`` -- ``True`` when the notification was buffered into a digest
      rather than sent immediately (Requirement 12.3).
    - ``suppressed`` -- ``True`` when no channels are enabled, so nothing was
      (or will be) delivered.
    - ``notification_count`` -- how many source notifications this result
      represents (``> 1`` for a flushed digest).
    """

    user_id: UUID
    delivered_channels: Tuple[NotificationChannel, ...] = ()
    deferred: bool = False
    suppressed: bool = False
    notification_count: int = 1

    @property
    def delivered(self) -> bool:
        """``True`` if at least one channel received the notification."""
        return bool(self.delivered_channels)


# ---------------------------------------------------------------------------
# Pluggable delivery channels
# ---------------------------------------------------------------------------
class DeliveryChannel(abc.ABC):
    """Abstract transport for delivering a :class:`Notification`.

    Concrete implementations adapt a single :class:`NotificationChannel` (e.g.
    email or push) to an external provider. ``deliver`` returns ``True`` on
    success and ``False`` on a (non-raising) delivery failure.
    """

    channel: NotificationChannel

    @abc.abstractmethod
    def deliver(self, *, recipient: UUID, notification: Notification) -> bool:
        """Deliver ``notification`` to ``recipient``; return success."""
        raise NotImplementedError


@dataclass
class DeliveredMessage:
    """A record of one delivery, captured by :class:`InMemoryDeliveryChannel`."""

    recipient: UUID
    notification: Notification
    channel: NotificationChannel


class InMemoryDeliveryChannel(DeliveryChannel):
    """In-process mock channel that records every delivery.

    Useful for tests and local wiring. Set ``available=False`` to simulate a
    transport that fails (``deliver`` returns ``False`` without recording).
    """

    def __init__(
        self, channel: NotificationChannel, *, available: bool = True
    ) -> None:
        if not isinstance(channel, NotificationChannel):
            raise ValueError("channel must be a NotificationChannel")
        self.channel = channel
        self.available = available
        self.delivered: List[DeliveredMessage] = []

    def deliver(self, *, recipient: UUID, notification: Notification) -> bool:
        if not self.available:
            return False
        self.delivered.append(
            DeliveredMessage(
                recipient=recipient, notification=notification, channel=self.channel
            )
        )
        return True

    def count_for(self, recipient: IdLike) -> int:
        """Return how many messages were delivered to ``recipient``."""
        rid = parse_uuid(recipient)
        return sum(1 for m in self.delivered if m.recipient == rid)


# Resolves the owning user for an incoming SyncResult event. May return ``None``
# when the user cannot be determined.
SyncUserResolver = Callable[[SyncResult], Optional[IdLike]]


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class NotificationService:
    """Delivers notifications, honoring per-user channel and digest preferences.

    The service subscribes to :class:`SyncResult` events on the injected
    :class:`EventBus` and reacts to failures by notifying the affected user
    (Requirement 12.1). Delivery channels are supplied as a mapping from
    :class:`NotificationChannel` to :class:`DeliveryChannel`; if none is given,
    in-memory email and push channels are created by default.
    """

    def __init__(
        self,
        event_bus: EventBus,
        *,
        channels: Optional[Mapping[NotificationChannel, DeliveryChannel]] = None,
        user_resolver: Optional[SyncUserResolver] = None,
        clock: Optional[Callable[[], _datetime.datetime]] = None,
        digest_window: _datetime.timedelta = DEFAULT_DIGEST_WINDOW,
    ) -> None:
        if event_bus is None:
            raise ValueError("event_bus dependency is required")
        if not isinstance(digest_window, _datetime.timedelta) or (
            digest_window <= _datetime.timedelta(0)
        ):
            raise ValueError("digest_window must be a positive timedelta")

        self._bus = event_bus
        self._now = clock if clock is not None else _now
        self._digest_window = digest_window
        self._user_resolver = user_resolver

        # Default to in-memory email + push channels when none are provided.
        if channels is None:
            self._channels: Dict[NotificationChannel, DeliveryChannel] = {
                ch: InMemoryDeliveryChannel(ch) for ch in _CHANNEL_ORDER
            }
        else:
            self._channels = dict(channels)

        # Per-user preferences (default applied lazily on first read).
        self._preferences: Dict[UUID, NotificationPreferences] = {}

        # Digest state: per-user buffer of pending notifications and the start of
        # the currently open rolling window.
        self._digest_buffers: Dict[UUID, List[Notification]] = {}
        self._window_start: Dict[UUID, _datetime.datetime] = {}

        # Lightweight ownership registries used to resolve a SyncResult to a
        # user when no explicit resolver is supplied.
        self._connection_owner: Dict[UUID, UUID] = {}
        self._listing_owner: Dict[UUID, UUID] = {}

        # Observability: sync failures that could not be mapped to a user.
        self.unresolved_sync_failures: int = 0

        # Subscribe to channel-sync outcomes (Requirement 12.1).
        self._subscription = self._bus.subscribe(SyncResult, self._on_sync_result)

    # ------------------------------------------------------------------
    # Ownership registration (decouples from the Integration Service)
    # ------------------------------------------------------------------
    def register_connection_owner(
        self, connection_id: IdLike, user_id: IdLike
    ) -> None:
        """Map a channel connection to the user that owns it.

        Used to resolve a :class:`SyncResult` (which carries a connection id) to
        the user who should be notified (Requirement 12.1)."""
        self._connection_owner[parse_uuid(connection_id)] = parse_uuid(user_id)

    def register_listing_owner(self, listing_id: IdLike, user_id: IdLike) -> None:
        """Map a listing to the user that owns it (fallback user resolution)."""
        self._listing_owner[parse_uuid(listing_id)] = parse_uuid(user_id)

    # ------------------------------------------------------------------
    # Preferences (Requirements 12.2, 12.3, 12.4)
    # ------------------------------------------------------------------
    def get_preferences(self, user_id: IdLike) -> NotificationPreferences:
        """Return the user's preferences, or the defaults if none are stored."""
        uid = parse_uuid(user_id)
        prefs = self._preferences.get(uid)
        if prefs is None:
            return NotificationPreferences.default(uid)
        return prefs

    def update_preferences(
        self,
        user_id: IdLike,
        preferences: Optional[NotificationPreferences] = None,
        *,
        enabled_channels: Optional[Iterable[NotificationChannel]] = None,
        frequency: Optional[NotificationFrequency] = None,
    ) -> NotificationPreferences:
        """Update and return a user's notification preferences.

        Two call styles are supported: pass a full
        :class:`NotificationPreferences` (its ``user_id`` is forced to match), or
        pass individual keyword overrides merged onto the user's current
        preferences. Updates take effect for every subsequent notification
        (Requirement 12.4).
        """
        uid = parse_uuid(user_id)

        if preferences is not None:
            if not isinstance(preferences, NotificationPreferences):
                raise ValueError(
                    "preferences must be a NotificationPreferences instance"
                )
            if enabled_channels is not None or frequency is not None:
                raise ValueError(
                    "provide either a full NotificationPreferences or keyword "
                    "overrides, not both"
                )
            updated = NotificationPreferences(
                user_id=uid,
                enabled_channels=preferences.enabled_channels,
                frequency=preferences.frequency,
            )
        else:
            current = self.get_preferences(uid)
            updated = NotificationPreferences(
                user_id=uid,
                enabled_channels=(
                    current.enabled_channels
                    if enabled_channels is None
                    else frozenset(enabled_channels)
                ),
                frequency=(
                    current.frequency if frequency is None else frequency
                ),
            )

        self._preferences[uid] = updated
        return updated

    # ------------------------------------------------------------------
    # Sending (Requirements 12.2, 12.3)
    # ------------------------------------------------------------------
    def send_notification(
        self, user_id: IdLike, notification: Notification
    ) -> DeliveryResult:
        """Deliver (or buffer) a notification according to the user's preferences.

        With ``IMMEDIATE`` frequency the notification is delivered now through
        each enabled channel (Requirement 12.2). With ``DIGEST`` frequency it is
        added to the user's rolling 24-hour digest window instead of being sent
        immediately (Requirement 12.3); call :meth:`flush_due_digests` (or
        :meth:`flush_all_digests`) to emit the aggregated digest.
        """
        if not isinstance(notification, Notification):
            raise ValueError("notification must be a Notification")
        uid = parse_uuid(user_id)
        prefs = self.get_preferences(uid)

        if prefs.frequency is NotificationFrequency.DIGEST:
            return self._buffer_for_digest(uid, notification, prefs)
        return self._deliver_immediately(uid, notification, prefs)

    def _deliver_immediately(
        self,
        uid: UUID,
        notification: Notification,
        prefs: NotificationPreferences,
    ) -> DeliveryResult:
        delivered = self._deliver(uid, notification, prefs)
        return DeliveryResult(
            user_id=uid,
            delivered_channels=delivered,
            deferred=False,
            suppressed=not prefs.enabled_channels,
            notification_count=1,
        )

    def _deliver(
        self,
        uid: UUID,
        notification: Notification,
        prefs: NotificationPreferences,
    ) -> Tuple[NotificationChannel, ...]:
        """Fan out a notification to every enabled, registered channel.

        Only channels that are both enabled in ``prefs`` and backed by a
        registered :class:`DeliveryChannel` receive the notification, in a
        deterministic order (Requirement 12.2).
        """
        delivered: List[NotificationChannel] = []
        for channel in _CHANNEL_ORDER:
            if channel not in prefs.enabled_channels:
                continue
            impl = self._channels.get(channel)
            if impl is None:
                continue
            if impl.deliver(recipient=uid, notification=notification):
                delivered.append(channel)
        return tuple(delivered)

    # ------------------------------------------------------------------
    # Digest aggregation (Requirement 12.3)
    # ------------------------------------------------------------------
    def _buffer_for_digest(
        self,
        uid: UUID,
        notification: Notification,
        prefs: NotificationPreferences,
    ) -> DeliveryResult:
        now = self._now()
        # If a previous window has already elapsed, emit it before opening a new
        # one, guaranteeing at most one digest per rolling window.
        self._flush_user_if_elapsed(uid, now, prefs)

        if uid not in self._window_start:
            self._window_start[uid] = now
        self._digest_buffers.setdefault(uid, []).append(notification)

        return DeliveryResult(
            user_id=uid,
            delivered_channels=(),
            deferred=True,
            suppressed=not prefs.enabled_channels,
            notification_count=1,
        )

    def _flush_user_if_elapsed(
        self,
        uid: UUID,
        now: _datetime.datetime,
        prefs: NotificationPreferences,
    ) -> Optional[DeliveryResult]:
        start = self._window_start.get(uid)
        if start is not None and (now - start) >= self._digest_window:
            return self._flush_user(uid, prefs)
        return None

    def _flush_user(
        self, uid: UUID, prefs: NotificationPreferences
    ) -> Optional[DeliveryResult]:
        items = self._digest_buffers.pop(uid, [])
        self._window_start.pop(uid, None)
        if not items:
            return None
        digest = self._build_digest(items)
        delivered = self._deliver(uid, digest, prefs)
        return DeliveryResult(
            user_id=uid,
            delivered_channels=delivered,
            deferred=False,
            suppressed=not prefs.enabled_channels,
            notification_count=len(items),
        )

    @staticmethod
    def _build_digest(items: List[Notification]) -> Notification:
        """Aggregate buffered notifications into a single digest notification."""
        ordered = sorted(items, key=lambda n: n.created_at)
        count = len(ordered)
        subject = f"PriceXpert digest: {count} update" + ("s" if count != 1 else "")
        lines = [f"- {n.subject}" for n in ordered]
        body = "\n".join(lines)
        return Notification(
            subject=subject,
            category=NotificationCategory.DIGEST,
            body=body,
            created_at=ordered[-1].created_at,
            metadata={"item_count": count},
        )

    def flush_due_digests(
        self, now: Optional[_datetime.datetime] = None
    ) -> List[DeliveryResult]:
        """Emit digests for every user whose rolling window has elapsed.

        Returns one :class:`DeliveryResult` per user actually flushed (in
        deterministic, id-sorted order)."""
        moment = now if now is not None else self._now()
        results: List[DeliveryResult] = []
        for uid in sorted(self._window_start.keys(), key=str):
            prefs = self.get_preferences(uid)
            result = self._flush_user_if_elapsed(uid, moment, prefs)
            if result is not None:
                results.append(result)
        return results

    def flush_all_digests(self) -> List[DeliveryResult]:
        """Immediately emit a digest for every user with buffered notifications.

        Useful for shutdown/forced delivery regardless of window elapse."""
        results: List[DeliveryResult] = []
        for uid in sorted(list(self._digest_buffers.keys()), key=str):
            prefs = self.get_preferences(uid)
            result = self._flush_user(uid, prefs)
            if result is not None:
                results.append(result)
        return results

    def pending_digest_count(self, user_id: IdLike) -> int:
        """Return how many notifications are buffered in a user's open digest."""
        uid = parse_uuid(user_id)
        return len(self._digest_buffers.get(uid, []))

    # ------------------------------------------------------------------
    # Event handling (Requirement 12.1)
    # ------------------------------------------------------------------
    def _on_sync_result(self, event: SyncResult) -> None:
        """Handle a ``SyncResult``; notify the owning user on failure (12.1)."""
        if not isinstance(event, SyncResult) or not event.failed:
            return
        uid = self._resolve_user(event)
        if uid is None:
            # Cannot determine the recipient; record for observability and skip
            # rather than delivering to the wrong (or no) user.
            self.unresolved_sync_failures += 1
            return
        detail = event.detail or "an outbound price sync failed"
        notification = Notification(
            subject=f"Channel sync failed for {event.channel_type.value}",
            category=NotificationCategory.SYNC_FAILURE,
            body=detail,
            listing_id=event.listing_id,
            metadata={
                "channel_type": event.channel_type.value,
                "listing_id": str(event.listing_id),
                "connection_id": (
                    str(event.connection_id)
                    if event.connection_id is not None
                    else None
                ),
            },
        )
        self.send_notification(uid, notification)

    def _resolve_user(self, event: SyncResult) -> Optional[UUID]:
        """Resolve the user a ``SyncResult`` pertains to, or ``None``."""
        if self._user_resolver is not None:
            resolved = self._user_resolver(event)
            if resolved is not None:
                try:
                    return parse_uuid(resolved)
                except Exception:  # noqa: BLE001 - tolerate a bad resolver result
                    return None
        if event.connection_id is not None:
            owner = self._connection_owner.get(event.connection_id)
            if owner is not None:
                return owner
        return self._listing_owner.get(event.listing_id)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Unsubscribe from the event bus. Idempotent."""
        if self._subscription is not None:
            self._subscription.unsubscribe()

    def __enter__(self) -> "NotificationService":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


__all__ = [
    "NotificationService",
    "Notification",
    "NotificationPreferences",
    "NotificationChannel",
    "NotificationFrequency",
    "NotificationCategory",
    "DeliveryResult",
    "DeliveryChannel",
    "InMemoryDeliveryChannel",
    "DeliveredMessage",
    "NotificationError",
    "SyncUserResolver",
    "DEFAULT_DIGEST_WINDOW",
]
