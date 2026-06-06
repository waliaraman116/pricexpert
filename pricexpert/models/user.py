"""User account model.

Mirrors the design's ``User`` structure. The canonical record stores the
password hash, but :meth:`User.public_view` provides a representation that
excludes it so callers can satisfy Requirement 11.3 (the password hash is never
exposed via any API response).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

from pricexpert.common import UUID, UserRole, UserStatus, new_uuid
from pricexpert.models.validators import (
    validate_email_format,
    validate_email_unique,
    validate_non_empty_string,
)


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


@dataclass(frozen=True, kw_only=True)
class User:
    """A registered PriceXpert user.

    The ``email`` is normalized (trimmed, lower-cased) and validated for format
    on construction. Uniqueness is contextual and is checked separately via
    :meth:`ensure_unique` or :func:`validate_email_unique`, since it depends on
    the set of already-registered users.
    """

    email: str
    display_name: str
    password_hash: str
    role: UserRole = UserRole.HOST
    id: UUID = field(default_factory=new_uuid)
    created_at: _dt.datetime = field(default_factory=_utc_now)
    status: UserStatus = UserStatus.PENDING

    def __post_init__(self) -> None:
        normalized_email = validate_email_format(self.email)
        object.__setattr__(self, "email", normalized_email)
        validate_non_empty_string(self.display_name, field="displayName", max_length=200)
        if not isinstance(self.password_hash, str) or not self.password_hash:
            from pricexpert.models.validators import ValidationError

            raise ValidationError("passwordHash must be a non-empty string", field="passwordHash")
        if not isinstance(self.role, UserRole):
            from pricexpert.models.validators import ValidationError

            raise ValidationError("role must be a UserRole", field="role")
        if not isinstance(self.status, UserStatus):
            from pricexpert.models.validators import ValidationError

            raise ValidationError("status must be a UserStatus", field="status")

    def ensure_unique(self, existing_emails: Iterable[str]) -> None:
        """Raise :class:`ValidationError` if this user's email collides with one
        of ``existing_emails`` (Requirement 11.2)."""
        validate_email_unique(self.email, existing_emails)

    def public_view(self) -> Dict[str, Any]:
        """Return a dict representation that omits the password hash
        (Requirement 11.3)."""
        return {
            "id": str(self.id),
            "email": self.email,
            "displayName": self.display_name,
            "role": self.role.value,
            "createdAt": self.created_at.isoformat(),
            "status": self.status.value,
        }


__all__ = ["User"]
