"""Application, pricing-intelligence, and data-ingestion services.

The individual services (Account, Portfolio, Rules, Market Data, Forecasting,
Pricing Engine, Integration, Analytics, Notification) are implemented across the
plan's tasks. The Account Service (task 3.1) is the first to land here; the
remaining services are added in later tasks.
"""

from __future__ import annotations

from pricexpert.services.account_service import (
    DEFAULT_MAX_LISTINGS,
    AccountError,
    AccountService,
    ProfilePatch,
    Registration,
    UserNotFoundError,
)
from pricexpert.services.rules_service import (
    BULK_LISTINGS_MAX,
    BULK_LISTINGS_MIN,
    BulkResult,
    FieldError,
    ListingApplicationResult,
    ResolvedRuleSet,
    RuleSetNotFoundError,
    RuleSetValidationError,
    RulesService,
    RuleTemplate,
    ValidationResult,
)

__all__ = [
    "AccountService",
    "Registration",
    "ProfilePatch",
    "AccountError",
    "UserNotFoundError",
    "DEFAULT_MAX_LISTINGS",
    "RulesService",
    "ResolvedRuleSet",
    "RuleTemplate",
    "ListingApplicationResult",
    "BulkResult",
    "ValidationResult",
    "FieldError",
    "RuleSetValidationError",
    "RuleSetNotFoundError",
    "BULK_LISTINGS_MIN",
    "BULK_LISTINGS_MAX",
]


from pricexpert.services.market_data_service import (
    Benchmark,
    CompetitorRate,
    IngestionReport,
    InsufficientBenchmarkDataError,
    MarketDataError,
    MarketDataProvider,
    MarketDataService,
    MarketDataUnavailableError,
    MIN_BENCHMARK_SAMPLE,
    RawMarketSignal,
    UnknownListingError,
    UnsanctionedProviderError,
)

# Additively extend (or create) the package export list so this works alongside
# other services that may also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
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


from pricexpert.services.portfolio_service import (
    BASE_PRICE_MAX,
    BASE_PRICE_MIN,
    GROUP_NAME_MAX_LEN,
    GROUP_NAME_MIN_LEN,
    ListingDraft,
    ListingFilter,
    ListingGroup,
    ListingLimitExceededError,
    ListingNotFoundError,
    ListingPatch,
    Page,
    PortfolioError,
    PortfolioService,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
    "PortfolioService",
    "ListingDraft",
    "ListingPatch",
    "ListingFilter",
    "Page",
    "ListingGroup",
    "PortfolioError",
    "ListingNotFoundError",
    "ListingLimitExceededError",
    "BASE_PRICE_MIN",
    "BASE_PRICE_MAX",
    "GROUP_NAME_MIN_LEN",
    "GROUP_NAME_MAX_LEN",
]



from pricexpert.services.notification_service import (
    DEFAULT_DIGEST_WINDOW,
    DeliveredMessage,
    DeliveryChannel,
    DeliveryResult,
    InMemoryDeliveryChannel,
    Notification,
    NotificationCategory,
    NotificationChannel,
    NotificationError,
    NotificationFrequency,
    NotificationPreferences,
    NotificationService,
    SyncUserResolver,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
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



from pricexpert.services.forecasting_service import (
    DEFAULT_ELASTICITY,
    BookingHistoryProvider,
    ConfidenceLevel,
    DemandForecast,
    DemandPoint,
    ForecastError,
    ForecastingService,
    ForecastListingNotFoundError,
    ListingProvider,
    MIN_HISTORY_DAYS,
    PriceRecommendation,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
    "ForecastingService",
    "DemandForecast",
    "DemandPoint",
    "PriceRecommendation",
    "ConfidenceLevel",
    "ListingProvider",
    "BookingHistoryProvider",
    "ForecastError",
    "ForecastListingNotFoundError",
    "MIN_HISTORY_DAYS",
    "DEFAULT_ELASTICITY",
]



from pricexpert.services.integration_service import (
    Acknowledgement,
    AdapterNotRegisteredError,
    ChannelAdapter,
    ChannelConnection,
    ConnectionContext,
    ConnectionNotFoundError,
    ConnectionPausedError,
    CredentialError,
    CredentialExpiredError,
    CredentialRevokedError,
    Credentials,
    CredentialVault,
    IntegrationError,
    IntegrationService,
    PendingPush,
    PushError,
    ReconciliationResult,
    RetryPolicy,
    WebhookChange,
    WebhookError,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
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



from pricexpert.services.analytics_service import (
    AnalyticsDataSource,
    AnalyticsDisabledError,
    AnalyticsError,
    AnalyticsService,
    Grouping,
    InMemoryAnalyticsRepository,
    MarketDashboard,
    OccupancyPoint,
    OccupancySeries,
    PriceHistory,
    RevenueGroup,
    RevenueKPIs,
    RevenueReport,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
    "AnalyticsService",
    "AnalyticsDataSource",
    "InMemoryAnalyticsRepository",
    "Grouping",
    "MarketDashboard",
    "RevenueReport",
    "RevenueGroup",
    "RevenueKPIs",
    "OccupancySeries",
    "OccupancyPoint",
    "PriceHistory",
    "AnalyticsError",
    "AnalyticsDisabledError",
]



from pricexpert.services.authorization import (
    AccessDeniedError,
    AuditChangeType,
    AuditEntry,
    AuditLog,
    AuthorizationError,
    AuthorizationService,
    ResourceType,
    UnauthenticatedError,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
    "AuthorizationService",
    "AuditLog",
    "AuditEntry",
    "AuditChangeType",
    "ResourceType",
    "AuthorizationError",
    "UnauthenticatedError",
    "AccessDeniedError",
]



from pricexpert.services.pricing_engine import (
    DEFAULT_WEEKEND_DAYS,
    DemandUnavailableError,
    InvalidOverrideError,
    MalformedEventError,
    NightContext,
    NoPriceToExplainError,
    OVERRIDE_PRICE_MAX,
    OVERRIDE_PRICE_MIN,
    PricingDateRangeError,
    PricingEngine,
    PricingEngineError,
    RecomputeEventError,
    RuleApplicationResult,
    RuleApplicationStep,
    RuleSetUnavailableError,
    UnknownListingEventError,
    adjustment_factor,
    apply_rules,
    discount_factor,
    select_last_minute_rule,
    select_length_of_stay_rule,
    select_orphan_gap_rule,
)

# Additively extend the package export list so this works alongside the other
# services that also append their own exports.
try:  # pragma: no cover - defensive against concurrent edits
    __all__  # type: ignore[used-before-assignment]
except NameError:
    __all__ = []
__all__ += [
    "PricingEngine",
    "NightContext",
    "RuleApplicationStep",
    "RuleApplicationResult",
    "apply_rules",
    "adjustment_factor",
    "discount_factor",
    "select_length_of_stay_rule",
    "select_last_minute_rule",
    "select_orphan_gap_rule",
    "PricingEngineError",
    "PricingDateRangeError",
    "RuleSetUnavailableError",
    "DemandUnavailableError",
    "InvalidOverrideError",
    "NoPriceToExplainError",
    "RecomputeEventError",
    "MalformedEventError",
    "UnknownListingEventError",
    "DEFAULT_WEEKEND_DAYS",
    "OVERRIDE_PRICE_MIN",
    "OVERRIDE_PRICE_MAX",
]
