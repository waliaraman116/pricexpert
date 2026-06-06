"""Account Service (task 3.1).

Implements Component 8 from the design: manages user accounts, profiles, and the
simple account-level settings consumed by other services. There is **no
subscription or billing** - account behavior is governed solely by an
``AccountSettings`` record (a ``maxListings`` cap plus feature toggles).

Requirements covered:

- **11.1** ``register_user`` creates a user record with status ``PENDING`` or
  ``ACTIVE`` when given a well-formed, unique email.
- **11.2** Registration with an email already in use is rejected.
- **11.3** The password hash is excluded from every response that returns user
  data: the user-returning methods emit :meth:`User.public_view` dicts, which
  never contain the hash.
- **11.4** ``update_account_settings`` validates that ``maxListings`` is a
  non-negative integer.
- **11.5** ``get_account_settings`` returns the user's ``maxListings`` value and
  feature toggles for other services.
- **11.6** ``is_feature_enabled`` exposes the toggles so feature-gated services
  can reject calls when a flag is ``false``.

The service uses an in-process, in-memory store. Persistence (the operational
relational DB from the design) is a later concern; the public contract here is
stable and storage-agnostic.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

from pricexpert.common import UUID, UserRole, UserStatus, new_uuid, parse_uuid
from pricexpert.models import AccountSettings, User
from pricexpert.models.validators import (
    ValidationError,
    normalize_email,
    validate_email_format,
    validate_email_unique,
    validate_non_empty_string,
)

#: Default account-level listing cap assigned to a newly registered user. This
#: is a plain operational default, not a billing/plan limit; callers can adjust
#: it via :meth:`AccountService.update_account_settings`.
DEFAULT_MAX_LISTINGS = 10

#: Statuses a user may be created with at registration time (Requirement 11.1).
_REGISTRABLE_STATUSES = (UserStatus.PENDING, UserStatus.ACTIVE)


class AccountError(Exception):
    """Base class for Account Service errors that are not input-validation
    failures (those raise :class:`ValidationError`)."""


class UserNotFoundError(AccountError):
    """Raised when a requested user does not exist."""

    def __init__(self, user_id: Union[str, UUID]) -> None:
        super().__init__(f"user {user_id!s} was not found")
        self.user_id = user_id


@dataclass(frozen=True, kw_only=True)
class Registration:
    """Input payload for :meth:`AccountService.register_user`.

    Mirrors the design's ``Registration`` input to ``registerUser``. ``status``
    defaults to ``PENDING`` and must be ``PENDING`` or ``ACTIVE``.
    """

    email: str
    display_name: str
    password_hash: str
    role: UserRole = UserRole.HOST
    status: UserStatus = UserStatus.PENDING


@dataclass(frozen=True, kw_only=True)
class ProfilePatch:
    """Partial update for :meth:`AccountService.update_profile`.

    Only the non-``None`` fields are applied. ``email`` changes are re-validated
    for format and uniqueness (Requirements 11.1, 11.2).
    """

    display_name: Optional[str] = None
    email: Optional[str] = None
    role: Optional[UserRole] = None
    status: Optional[UserStatus] = None


class AccountService:
    """Manages users, profiles, and account-level settings.

    All user-returning methods produce :meth:`User.public_view` dicts so the
    password hash is never exposed (Requirement 11.3). The canonical ``User``
    records (which carry the hash) are kept internal.
    """

    def __init__(self, *, default_max_listings: int = DEFAULT_MAX_LISTINGS) -> None:
        # Validate the configured default up front so a misconfiguration fails
        # loudly rather than when the first user registers.
        from pricexpert.models.validators import validate_non_negative_int

        self._default_max_listings = validate_non_negative_int(
            default_max_listings, field="maxListings"
        )
        self._users: Dict[UUID, User] = {}
        self._settings: Dict[UUID, AccountSettings] = {}
        # Maps a normalized email -> owning user id, for O(1) uniqueness checks.
        self._email_index: Dict[str, UUID] = {}

    # ------------------------------------------------------------------
    # Registration (Requirements 11.1, 11.2, 11.3)
    # ------------------------------------------------------------------
    def register_user(self, registration: Registration) -> Dict[str, Any]:
        """Register a new user and return their public (hash-free) view.

        Raises :class:`ValidationError` if the email is malformed or already in
        use, or if a non-registrable status is supplied.
        """
        if not isinstance(registration, Registration):
            raise ValidationError(
                "registration must be a Registration", field="registration"
            )
        if registration.status not in _REGISTRABLE_STATUSES:
            raise ValidationError(
                "registration status must be PENDING or ACTIVE, "
                f"got {registration.status}",
                field="status",
            )

        # Validate format, then uniqueness against all known emails (11.1/11.2).
        normalized_email = validate_email_format(registration.email)
        validate_email_unique(normalized_email, self._email_index.keys())

        user = User(
            email=normalized_email,
            display_name=registration.display_name,
            password_hash=registration.password_hash,
            role=registration.role,
            status=registration.status,
        )

        # Commit the user and seed default account settings atomically.
        self._users[user.id] = user
        self._email_index[user.email] = user.id
        self._settings[user.id] = AccountSettings(
            user_id=user.id, max_listings=self._default_max_listings
        )
        return user.public_view()

    # ------------------------------------------------------------------
    # Reads (Requirement 11.3)
    # ------------------------------------------------------------------
    def get_user(self, user_id: Union[str, UUID]) -> Dict[str, Any]:
        """Return the user's public (hash-free) view, or raise
        :class:`UserNotFoundError`."""
        return self._require_user(user_id).public_view()

    # ------------------------------------------------------------------
    # Profile updates (Requirements 11.1, 11.2, 11.3)
    # ------------------------------------------------------------------
    def update_profile(
        self, user_id: Union[str, UUID], patch: ProfilePatch
    ) -> Dict[str, Any]:
        """Apply a partial profile update and return the updated public view.

        An email change is re-validated for format and uniqueness (excluding the
        user's own current email). Invalid input raises :class:`ValidationError`
        and leaves the stored record unchanged.
        """
        if not isinstance(patch, ProfilePatch):
            raise ValidationError("patch must be a ProfilePatch", field="patch")

        current = self._require_user(user_id)
        changes: Dict[str, Any] = {}

        if patch.display_name is not None:
            changes["display_name"] = validate_non_empty_string(
                patch.display_name, field="displayName", max_length=200
            )

        new_email: Optional[str] = None
        if patch.email is not None:
            new_email = validate_email_format(patch.email)
            if new_email != current.email:
                # Uniqueness must ignore the user's own current address.
                others = (
                    email
                    for email in self._email_index
                    if email != current.email
                )
                validate_email_unique(new_email, others)
                changes["email"] = new_email

        if patch.role is not None:
            if not isinstance(patch.role, UserRole):
                raise ValidationError("role must be a UserRole", field="role")
            changes["role"] = patch.role

        if patch.status is not None:
            if not isinstance(patch.status, UserStatus):
                raise ValidationError("status must be a UserStatus", field="status")
            changes["status"] = patch.status

        if not changes:
            # Nothing to do; return the current view unchanged.
            return current.public_view()

        updated = dataclasses.replace(current, **changes)

        # Commit: refresh the email index only if the address actually changed.
        self._users[updated.id] = updated
        if "email" in changes:
            del self._email_index[current.email]
            self._email_index[updated.email] = updated.id
        return updated.public_view()

    # ------------------------------------------------------------------
    # Account settings (Requirements 11.4, 11.5, 11.6)
    # ------------------------------------------------------------------
    def get_account_settings(self, user_id: Union[str, UUID]) -> AccountSettings:
        """Return the user's :class:`AccountSettings` (maxListings + toggles).

        Other services call this to read the listing cap and feature flags
        (Requirement 11.5)."""
        uid = self._require_user(user_id).id
        return self._settings[uid]

    def update_account_settings(
        self,
        user_id: Union[str, UUID],
        settings: Optional[AccountSettings] = None,
        *,
        max_listings: Optional[int] = None,
        auto_sync_enabled: Optional[bool] = None,
        market_analytics_enabled: Optional[bool] = None,
        api_access_enabled: Optional[bool] = None,
    ) -> AccountSettings:
        """Update a user's account settings and return the stored result.

        Two call styles are supported:

        - Pass a full :class:`AccountSettings` instance as ``settings`` (its
          ``user_id`` is forced to match ``user_id``).
        - Pass individual keyword overrides, which are merged onto the user's
          current settings.

        ``maxListings`` is validated as a non-negative integer (Requirement
        11.4) via :class:`AccountSettings` construction; invalid values raise
        :class:`ValidationError` and leave the stored settings unchanged.
        """
        current = self.get_account_settings(user_id)
        uid = current.user_id

        if settings is not None:
            if not isinstance(settings, AccountSettings):
                raise ValidationError(
                    "settings must be an AccountSettings", field="settings"
                )
            if any(
                v is not None
                for v in (
                    max_listings,
                    auto_sync_enabled,
                    market_analytics_enabled,
                    api_access_enabled,
                )
            ):
                raise ValidationError(
                    "provide either a full AccountSettings or keyword overrides, "
                    "not both",
                    field="settings",
                )
            # Force ownership to the addressed user; re-construct so validation
            # (e.g. maxListings >= 0) runs against the canonical user id.
            updated = AccountSettings(
                user_id=uid,
                max_listings=settings.max_listings,
                auto_sync_enabled=settings.auto_sync_enabled,
                market_analytics_enabled=settings.market_analytics_enabled,
                api_access_enabled=settings.api_access_enabled,
            )
        else:
            updated = AccountSettings(
                user_id=uid,
                max_listings=(
                    current.max_listings if max_listings is None else max_listings
                ),
                auto_sync_enabled=(
                    current.auto_sync_enabled
                    if auto_sync_enabled is None
                    else auto_sync_enabled
                ),
                market_analytics_enabled=(
                    current.market_analytics_enabled
                    if market_analytics_enabled is None
                    else market_analytics_enabled
                ),
                api_access_enabled=(
                    current.api_access_enabled
                    if api_access_enabled is None
                    else api_access_enabled
                ),
            )

        self._settings[uid] = updated
        return updated

    def is_feature_enabled(
        self, user_id: Union[str, UUID], feature: str
    ) -> bool:
        """Return whether a named feature toggle is enabled for the user.

        Feature names: ``autoSync``, ``marketAnalytics``, ``apiAccess``. Lets
        feature-gated services enforce Requirement 11.6.
        """
        return self.get_account_settings(user_id).is_feature_enabled(feature)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _require_user(self, user_id: Union[str, UUID]) -> User:
        """Resolve ``user_id`` to a stored :class:`User` or raise
        :class:`UserNotFoundError`."""
        try:
            uid = parse_uuid(user_id)
        except Exception as exc:  # InvalidUUIDError and friends
            raise UserNotFoundError(user_id) from exc
        user = self._users.get(uid)
        if user is None:
            raise UserNotFoundError(user_id)
        return user


__all__ = [
    "AccountService",
    "Registration",
    "ProfilePatch",
    "AccountError",
    "UserNotFoundError",
    "DEFAULT_MAX_LISTINGS",
]
