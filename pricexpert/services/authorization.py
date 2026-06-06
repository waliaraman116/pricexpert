"""Authorization scoping and audit logging (task 15.1).

Implements the cross-cutting security concerns from the design's *Security
Considerations* section -- **authorization** ("all API access is scoped by user
... cross-tenant access to listings, bookings, or analytics is rejected at the
gateway and service layers") and **auditability** ("price overrides and rule
changes are logged with actor and timestamp for traceability").

Requirements traceability:

- **14.1** -- :meth:`AuthorizationService.authorize` scopes every resource
  access to the requesting (owning) user: a request is granted only when the
  authenticated actor is the resource owner.
- **14.2** -- a request for a listing, booking, or analytics resource owned by a
  *different* user is rejected with :class:`AccessDeniedError`. Requests with no
  authenticated actor are rejected with :class:`UnauthenticatedError`.
- **14.3** -- :class:`AuditLog` records the actor identity, the affected
  resource id, the change type, and a UTC timestamp for **price overrides** and
  **rule changes**; entries are retained append-only and cannot be modified or
  deleted through the public surface.

Design intent
-------------
This module is deliberately self-contained and dependency-free (it imports only
shared value types from :mod:`pricexpert.common`). It is the reusable
authorization/audit layer that *other* services call -- the Pricing Engine logs
manual overrides (Requirement 3.4), the Rules Service logs rule-set changes, and
the Portfolio/Analytics services scope reads to the owning user. Keeping it free
of sibling-service imports avoids circular dependencies and lets it be wired in
anywhere.

The store is in-process and in-memory. The audit log's public contract is
*append-and-read only*: there is no method to mutate or remove an entry, and the
returned entries are immutable, frozen records. This models the design's
tamper-resistant audit trail for end users.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from pricexpert.common import UUID, new_uuid, parse_uuid
from pricexpert.common.identifiers import InvalidUUIDError

# Accept either a parsed identifier or its string form at the service boundary.
IdLike = Union[UUID, str]


def _utc_now() -> _dt.datetime:
    """Return the current time as a timezone-aware UTC timestamp."""
    return _dt.datetime.now(_dt.timezone.utc)


# ---------------------------------------------------------------------------
# Resource taxonomy
# ---------------------------------------------------------------------------
class ResourceType(str, Enum):
    """Kinds of owned resource an authorization check can guard.

    Requirement 14.2 calls out listings, bookings, and analytics explicitly;
    rule sets and individual prices are included so the same check protects every
    owned resource uniformly (Requirement 14.1).
    """

    LISTING = "LISTING"
    BOOKING = "BOOKING"
    ANALYTICS = "ANALYTICS"
    RULE_SET = "RULE_SET"
    PRICE = "PRICE"
    RESOURCE = "RESOURCE"  # generic fallback


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class AuthorizationError(Exception):
    """Base class for authorization failures."""


class UnauthenticatedError(AuthorizationError):
    """Raised when a request carries no usable authenticated actor.

    A request must identify *who* is asking before access can be scoped to an
    owner (Requirement 14.1). A missing, empty, or unparseable actor id is
    treated as unauthenticated rather than silently denied.
    """

    def __init__(self, detail: str = "request is not authenticated") -> None:
        super().__init__(detail)


class AccessDeniedError(AuthorizationError):
    """Raised when an authenticated actor requests a resource they do not own.

    Enforces Requirement 14.2: cross-tenant access to a listing, booking, or
    analytics resource (and, by extension, any owned resource) is rejected.
    """

    def __init__(
        self,
        actor_id: UUID,
        owner_id: UUID,
        *,
        resource_type: ResourceType = ResourceType.RESOURCE,
        resource_id: Optional[UUID] = None,
    ) -> None:
        target = f" {resource_id!s}" if resource_id is not None else ""
        super().__init__(
            f"actor {actor_id!s} is not authorized to access "
            f"{resource_type.value.lower()}{target} owned by {owner_id!s}"
        )
        self.actor_id = actor_id
        self.owner_id = owner_id
        self.resource_type = resource_type
        self.resource_id = resource_id


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
class AuditChangeType(str, Enum):
    """The auditable mutations tracked for traceability (Requirement 14.3)."""

    #: A manual nightly-price override was recorded, changed, or cleared
    #: (Requirements 3.4, 14.3).
    PRICE_OVERRIDE = "PRICE_OVERRIDE"
    #: A pricing rule set was created or updated (Requirement 14.3).
    RULE_CHANGE = "RULE_CHANGE"


@dataclass(frozen=True, kw_only=True)
class AuditEntry:
    """An immutable audit record.

    Captures *who* made a change (:attr:`actor_id`), *what* was affected
    (:attr:`resource_id`), the kind of change (:attr:`change_type`), and *when*
    it happened (:attr:`timestamp`, always timezone-aware UTC), satisfying
    Requirement 14.3. ``frozen=True`` makes a recorded entry unmodifiable.
    """

    actor_id: UUID
    resource_id: UUID
    change_type: AuditChangeType
    timestamp: _dt.datetime
    id: UUID = field(default_factory=new_uuid)
    detail: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the entry."""
        return {
            "id": str(self.id),
            "actorId": str(self.actor_id),
            "resourceId": str(self.resource_id),
            "changeType": self.change_type.value,
            "timestamp": self.timestamp.isoformat(),
            "detail": self.detail,
            "metadata": dict(self.metadata),
        }


class AuditLog:
    """Append-only, tamper-resistant audit trail for overrides and rule changes.

    The log is *append-and-read only*: it exposes methods to record an entry and
    to read entries back, but **no** public method mutates or removes a recorded
    entry, and reads return immutable :class:`AuditEntry` records in defensive
    copies. This models the design's requirement that the audit trail be retained
    and not modifiable by end users (Requirement 14.3).

    A ``clock`` may be injected for deterministic tests; it must return a
    timezone-aware UTC :class:`datetime.datetime`.
    """

    def __init__(self, *, clock: Callable[[], _dt.datetime] = _utc_now) -> None:
        self._clock = clock
        # Private storage; never handed out by reference so callers cannot
        # mutate, reorder, or delete recorded history.
        self._entries: List[AuditEntry] = []

    # -- recording ----------------------------------------------------------
    def record(
        self,
        actor_id: IdLike,
        resource_id: IdLike,
        change_type: AuditChangeType,
        *,
        detail: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> AuditEntry:
        """Append an audit entry and return it.

        The actor and resource ids are normalized to :class:`UUID`. The timestamp
        is taken from the log's clock as timezone-aware UTC (Requirement 14.3). A
        missing/unparseable ``actor_id`` raises :class:`UnauthenticatedError`,
        because an unattributable change must not be silently recorded.
        """
        actor = _require_actor(actor_id)
        resource = _parse_owner(resource_id, field="resource_id")
        if not isinstance(change_type, AuditChangeType):
            raise AuthorizationError(
                "change_type must be an AuditChangeType"
            )
        entry = AuditEntry(
            actor_id=actor,
            resource_id=resource,
            change_type=change_type,
            timestamp=self._now(),
            detail=detail,
            # Freeze metadata into a plain dict copy so later caller mutation of
            # the passed mapping cannot alter the stored record.
            metadata=dict(metadata) if metadata else {},
        )
        self._entries.append(entry)
        return entry

    def record_price_override(
        self,
        actor_id: IdLike,
        resource_id: IdLike,
        *,
        detail: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> AuditEntry:
        """Record a manual price override (Requirements 3.4, 14.3).

        ``resource_id`` identifies the affected listing/price; callers may pass
        additional context (e.g. the date and new price) via ``metadata``.
        """
        return self.record(
            actor_id,
            resource_id,
            AuditChangeType.PRICE_OVERRIDE,
            detail=detail,
            metadata=metadata,
        )

    def record_rule_change(
        self,
        actor_id: IdLike,
        resource_id: IdLike,
        *,
        detail: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> AuditEntry:
        """Record a pricing rule-set change (Requirement 14.3).

        ``resource_id`` identifies the affected rule set (or its listing).
        """
        return self.record(
            actor_id,
            resource_id,
            AuditChangeType.RULE_CHANGE,
            detail=detail,
            metadata=metadata,
        )

    # -- reads --------------------------------------------------------------
    def entries(
        self,
        *,
        actor_id: Optional[IdLike] = None,
        resource_id: Optional[IdLike] = None,
        change_type: Optional[AuditChangeType] = None,
    ) -> Tuple[AuditEntry, ...]:
        """Return recorded entries (optionally filtered), oldest first.

        The result is an immutable tuple of frozen :class:`AuditEntry` records, so
        callers cannot use it to alter or remove history (Requirement 14.3).
        """
        actor = _parse_owner(actor_id, field="actor_id") if actor_id is not None else None
        resource = (
            _parse_owner(resource_id, field="resource_id")
            if resource_id is not None
            else None
        )
        result = [
            entry
            for entry in self._entries
            if (actor is None or entry.actor_id == actor)
            and (resource is None or entry.resource_id == resource)
            and (change_type is None or entry.change_type is change_type)
        ]
        return tuple(result)

    def __len__(self) -> int:
        """Number of entries retained in the log."""
        return len(self._entries)

    def __iter__(self):
        """Iterate over a snapshot of entries (oldest first)."""
        return iter(tuple(self._entries))

    # -- internals ----------------------------------------------------------
    def _now(self) -> _dt.datetime:
        ts = self._clock()
        if ts.tzinfo is None:
            # Normalize a naive clock to UTC so timestamps are unambiguous.
            return ts.replace(tzinfo=_dt.timezone.utc)
        return ts.astimezone(_dt.timezone.utc)


# ---------------------------------------------------------------------------
# Authorization service
# ---------------------------------------------------------------------------
class AuthorizationService:
    """Scopes resource access to the owning user and records audit events.

    The service answers a single, reusable question: *may this authenticated
    actor access a resource owned by this owner?* (Requirements 14.1, 14.2). It
    also exposes the :class:`AuditLog` and thin helpers so callers can log price
    overrides and rule changes in one place (Requirement 14.3).

    An :class:`AuditLog` may be injected to share one trail across services;
    otherwise the service creates its own.
    """

    def __init__(self, *, audit_log: Optional[AuditLog] = None) -> None:
        self._audit = audit_log if audit_log is not None else AuditLog()

    # -- audit access -------------------------------------------------------
    @property
    def audit_log(self) -> AuditLog:
        """The shared :class:`AuditLog` used for override/rule-change records."""
        return self._audit

    # -- authentication -----------------------------------------------------
    def require_authenticated(self, actor_id: Optional[IdLike]) -> UUID:
        """Return the authenticated actor's :class:`UUID` or reject the request.

        Raises :class:`UnauthenticatedError` if ``actor_id`` is ``None``, empty,
        or not a valid identifier (Requirement 14.1/14.2).
        """
        return _require_actor(actor_id)

    # -- authorization ------------------------------------------------------
    def is_authorized(self, actor_id: Optional[IdLike], owner_id: IdLike) -> bool:
        """Return whether ``actor_id`` owns the resource owned by ``owner_id``.

        Returns ``False`` (rather than raising) for an unauthenticated actor, so
        callers can use it in boolean contexts. Use :meth:`authorize` to enforce
        access with an exception.
        """
        try:
            actor = _require_actor(actor_id)
        except UnauthenticatedError:
            return False
        return actor == _parse_owner(owner_id, field="owner_id")

    def authorize(
        self,
        actor_id: Optional[IdLike],
        owner_id: IdLike,
        *,
        resource_type: ResourceType = ResourceType.RESOURCE,
        resource_id: Optional[IdLike] = None,
    ) -> UUID:
        """Authorize access to a resource owned by ``owner_id``.

        Returns the authenticated actor's :class:`UUID` when access is granted
        (i.e. the actor *is* the owner), scoping access to the requesting user
        (Requirement 14.1).

        Raises:
            UnauthenticatedError: if there is no usable authenticated actor.
            AccessDeniedError: if the actor is not the resource owner
                (Requirement 14.2).
        """
        actor = _require_actor(actor_id)
        owner = _parse_owner(owner_id, field="owner_id")
        rid = (
            _parse_owner(resource_id, field="resource_id")
            if resource_id is not None
            else None
        )
        if actor != owner:
            raise AccessDeniedError(
                actor,
                owner,
                resource_type=resource_type,
                resource_id=rid,
            )
        return actor

    def authorize_resource(
        self,
        actor_id: Optional[IdLike],
        resource: Any,
        *,
        resource_type: ResourceType = ResourceType.RESOURCE,
        owner_attr: str = "owner_id",
    ) -> UUID:
        """Authorize access to a ``resource`` exposing an owner attribute.

        Reads ``resource.owner_id`` (e.g. a :class:`~pricexpert.models.Listing`)
        and a best-effort ``resource.id`` to delegate to :meth:`authorize`. For
        resources without a direct owner (e.g. a
        :class:`~pricexpert.models.Booking`, which references its listing), the
        caller should resolve the owning user and use :meth:`authorize` or
        :meth:`authorize_booking` instead.
        """
        if not hasattr(resource, owner_attr):
            raise AuthorizationError(
                f"resource {type(resource).__name__} has no {owner_attr!r} to "
                "scope access by"
            )
        owner_id = getattr(resource, owner_attr)
        resource_id = getattr(resource, "id", None)
        return self.authorize(
            actor_id,
            owner_id,
            resource_type=resource_type,
            resource_id=resource_id,
        )

    # -- typed convenience wrappers (Requirement 14.2) ----------------------
    def authorize_listing(
        self,
        actor_id: Optional[IdLike],
        owner_id: IdLike,
        *,
        listing_id: Optional[IdLike] = None,
    ) -> UUID:
        """Authorize access to a listing owned by ``owner_id``."""
        return self.authorize(
            actor_id,
            owner_id,
            resource_type=ResourceType.LISTING,
            resource_id=listing_id,
        )

    def authorize_booking(
        self,
        actor_id: Optional[IdLike],
        owner_id: IdLike,
        *,
        booking_id: Optional[IdLike] = None,
    ) -> UUID:
        """Authorize access to a booking owned (via its listing) by ``owner_id``.

        A :class:`~pricexpert.models.Booking` references its listing rather than a
        user, so the caller resolves the owning user (the listing's ``owner_id``)
        and passes it here.
        """
        return self.authorize(
            actor_id,
            owner_id,
            resource_type=ResourceType.BOOKING,
            resource_id=booking_id,
        )

    def authorize_analytics(
        self,
        actor_id: Optional[IdLike],
        owner_id: IdLike,
    ) -> UUID:
        """Authorize access to a user's analytics resource.

        Analytics are scoped to their owning user; a request for another user's
        analytics is rejected (Requirement 14.2).
        """
        return self.authorize(
            actor_id,
            owner_id,
            resource_type=ResourceType.ANALYTICS,
        )

    # -- audit helpers (Requirement 14.3) -----------------------------------
    def log_price_override(
        self,
        actor_id: IdLike,
        resource_id: IdLike,
        *,
        detail: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> AuditEntry:
        """Record an audit entry for a manual price override (Req 3.4, 14.3)."""
        return self._audit.record_price_override(
            actor_id, resource_id, detail=detail, metadata=metadata
        )

    def log_rule_change(
        self,
        actor_id: IdLike,
        resource_id: IdLike,
        *,
        detail: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> AuditEntry:
        """Record an audit entry for a pricing rule-set change (Req 14.3)."""
        return self._audit.record_rule_change(
            actor_id, resource_id, detail=detail, metadata=metadata
        )


# ---------------------------------------------------------------------------
# Module-level id helpers
# ---------------------------------------------------------------------------
def _require_actor(actor_id: Optional[IdLike]) -> UUID:
    """Resolve an authenticated actor id or raise :class:`UnauthenticatedError`."""
    if actor_id is None:
        raise UnauthenticatedError("request has no authenticated actor")
    if isinstance(actor_id, str) and not actor_id.strip():
        raise UnauthenticatedError("request has an empty actor id")
    try:
        return parse_uuid(actor_id)
    except InvalidUUIDError as exc:
        raise UnauthenticatedError(f"actor id is not a valid identifier: {exc}") from exc


def _parse_owner(value: IdLike, *, field: str) -> UUID:
    """Parse an owner/resource id, raising :class:`AuthorizationError` on failure."""
    try:
        return parse_uuid(value)
    except InvalidUUIDError as exc:
        raise AuthorizationError(f"{field} is not a valid identifier: {exc}") from exc


__all__ = [
    "AuthorizationService",
    "AuditLog",
    "AuditEntry",
    "AuditChangeType",
    "ResourceType",
    "AuthorizationError",
    "UnauthenticatedError",
    "AccessDeniedError",
]
