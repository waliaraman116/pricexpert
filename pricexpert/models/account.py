"""Account settings model.

Mirrors the design's ``AccountSettings`` structure. These are simple
account-level settings only - there is **no subscription or billing**. The
``maxListings`` cap is validated as a non-negative integer (Requirement 11.4),
and the boolean feature toggles are exposed to other services (Requirement 11.5)
which reject feature-dependent requests when a toggle is ``false``
(Requirement 11.6).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pricexpert.common import UUID
from pricexpert.models.validators import ValidationError, validate_non_negative_int


@dataclass(frozen=True, kw_only=True)
class AccountSettings:
    """Simple account-level configuration for a user (not billing-gated)."""

    user_id: UUID
    max_listings: int
    auto_sync_enabled: bool = True
    market_analytics_enabled: bool = True
    api_access_enabled: bool = False

    def __post_init__(self) -> None:
        validate_non_negative_int(self.max_listings, field="maxListings")
        for name, value in (
            ("autoSyncEnabled", self.auto_sync_enabled),
            ("marketAnalyticsEnabled", self.market_analytics_enabled),
            ("apiAccessEnabled", self.api_access_enabled),
        ):
            if not isinstance(value, bool):
                raise ValidationError(f"{name} must be a boolean", field=name)

    def is_feature_enabled(self, feature: str) -> bool:
        """Return whether a named feature toggle is enabled.

        Supported feature names: ``autoSync``, ``marketAnalytics``,
        ``apiAccess``. Used by other services to enforce Requirement 11.6.
        """
        toggles = {
            "autoSync": self.auto_sync_enabled,
            "marketAnalytics": self.market_analytics_enabled,
            "apiAccess": self.api_access_enabled,
        }
        if feature not in toggles:
            raise ValidationError(f"unknown feature toggle {feature!r}", field="feature")
        return toggles[feature]


__all__ = ["AccountSettings"]
