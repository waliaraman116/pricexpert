"""Pricing Rules Service: rule-set validation, persistence, and resolution.

This module implements task 5.1 of the PriceXpert plan: the parts of the design's
``PricingRulesService`` that store, validate, and resolve the deterministic,
user-controlled pricing rule sets that the Pricing Engine applies on top of demand
recommendations.

Implemented operations (design Component 4):

- :meth:`RulesService.create_rule_set` -- ``createRuleSet(listingId, ruleSet)``
- :meth:`RulesService.update_rule_set` -- ``updateRuleSet(ruleSetId, ruleSet)``
- :meth:`RulesService.get_active_rule_set` -- ``getActiveRuleSet(listingId)``
- :meth:`RulesService.validate_rule_set` -- ``validateRuleSet(ruleSet)``
- :meth:`RulesService.apply_template_to_portfolio` --
  ``applyTemplateToPortfolio(userId, templateId, listingIds)`` (task 5.2)

Requirements traceability:

- **6.1** -- ``minPrice``/``maxPrice`` are each ``> 0``, within the configured
  bounds ``[1, 1,000,000]``, and ``minPrice <= maxPrice``.
- **6.2** -- every adjustment/discount percentage is within ``[-90%, +500%]``.
- **6.3** -- an invalid submission is rejected with a field-level error naming the
  offending field and the violated bound; the previously active rule set is
  retained unchanged.
- **6.4** -- a saved, valid rule set is resolved and made available to the Pricing
  Engine (see :meth:`RulesService.get_resolved_active_rule_set`).
- **6.5** -- overlapping seasonal rule date ranges are resolved with deterministic
  *last-defined-wins* precedence (see :class:`ResolvedRuleSet`).

The configured numeric bounds live in :mod:`pricexpert.models.validators`
(``PRICE_BOUND_MIN``/``PRICE_BOUND_MAX`` and ``PERCENTAGE_MIN``/``PERCENTAGE_MAX``)
so the rule-set bounds are defined in exactly one place and reused here rather
than re-declared.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple, Union

from pricexpert.common import UUID, CurrencyCode, Date, Money, new_uuid, parse_date, parse_uuid
from pricexpert.models import (
    GapRule,
    LeadTimeRule,
    LosRule,
    RuleSet,
    SeasonalRule,
    ValidationError,
    validate_percentage,
    validate_price_order,
    validate_price_within_bounds,
)

# Accept either a parsed identifier or its string form at the service boundary.
IdLike = Union[UUID, str]


# ---------------------------------------------------------------------------
# Validation result types (design: ValidationResult)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FieldError:
    """A single field-level validation failure (Requirement 6.3).

    ``field`` names the offending rule-set field, ``message`` is a human-readable
    description, and ``bound`` records the violated bound where one applies (e.g.
    ``"[1, 1000000]"`` or ``"minPrice <= maxPrice"``).
    """

    field: str
    message: str
    bound: Optional[str] = None

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        suffix = f" (bound: {self.bound})" if self.bound else ""
        return f"{self.field}: {self.message}{suffix}"


@dataclass(frozen=True)
class ValidationResult:
    """The outcome of validating a rule set.

    ``is_valid`` is ``True`` only when ``errors`` is empty. Field-level errors are
    collected (rather than raised one at a time) so callers can surface every
    problem at once per Requirement 6.3.
    """

    errors: Tuple[FieldError, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def __bool__(self) -> bool:
        return self.is_valid


# ---------------------------------------------------------------------------
# Service-level exceptions
# ---------------------------------------------------------------------------
class RuleSetValidationError(ValidationError):
    """Raised when a create/update is rejected because validation failed.

    Carries the full :class:`ValidationResult` so callers can present every
    field-level error. The previously active rule set is left unchanged
    (Requirement 6.3).
    """

    def __init__(self, result: ValidationResult) -> None:
        first = result.errors[0] if result.errors else None
        message = "; ".join(str(e) for e in result.errors) or "rule set is invalid"
        super().__init__(
            message,
            field=first.field if first else None,
            bound=first.bound if first else None,
        )
        self.result = result


class RuleSetNotFoundError(LookupError):
    """Raised when no rule set exists for the requested listing or rule-set id."""


# ---------------------------------------------------------------------------
# Resolved rule set (deterministic seasonal overlap resolution)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResolvedRuleSet:
    """An active rule set together with deterministic overlap resolution.

    The Pricing Engine consumes this (Requirement 6.4). Seasonal rule ranges may
    overlap; :meth:`seasonal_adjustment_for` resolves a date to a single seasonal
    rule using *last-defined-wins* precedence (Requirement 6.5): among all
    seasonal rules whose inclusive ``[start_date, end_date]`` range contains the
    date, the one appearing latest in the rule set's definition order wins. The
    result is deterministic for identical inputs.
    """

    rule_set: RuleSet

    def seasonal_adjustment_for(self, date: Date) -> Optional[SeasonalRule]:
        """Return the winning :class:`SeasonalRule` for ``date``, or ``None``.

        Iterates in definition order and keeps the last match, so a later-defined
        rule deterministically overrides an earlier overlapping one.
        """
        target = parse_date(date)
        winner: Optional[SeasonalRule] = None
        for rule in self.rule_set.seasonal_adjustments:
            if rule.start_date <= target <= rule.end_date:
                winner = rule
        return winner

    def resolved_seasonal_adjustments(self) -> Tuple[SeasonalRule, ...]:
        """Return seasonal rules in their deterministic precedence order.

        Definition order *is* the precedence order (last-defined-wins), so this
        simply exposes the stored tuple. Provided as an explicit, named contract
        for the Pricing Engine rather than having it reach into the rule set.
        """
        return self.rule_set.seasonal_adjustments


# ---------------------------------------------------------------------------
# Rule templates and bulk-application result types (Requirements 7.6, 7.7)
# ---------------------------------------------------------------------------
#: Inclusive bounds on the number of listings a single bulk template
#: application may target (Requirement 7.6).
BULK_LISTINGS_MIN = 1
BULK_LISTINGS_MAX = 1000


@dataclass(frozen=True, kw_only=True)
class RuleTemplate:
    """A reusable, listing-agnostic rule set that can be applied across listings.

    A template carries the same pricing constraints as a :class:`RuleSet` but is
    not bound to any single listing. Applying it to a listing materializes a
    concrete :class:`RuleSet` for that listing via :meth:`to_rule_set`. The
    template's own monetary fields share a single currency (enforced when the
    template is materialized into a ``RuleSet``); a target listing whose currency
    differs is reported as a per-listing failure during bulk application rather
    than silently mixing currencies (Requirement 13.x).
    """

    min_price: Money
    max_price: Money
    id: UUID = field(default_factory=new_uuid)
    name: str = ""
    base_price_override: Optional[Money] = None
    weekend_adjustment_pct: Decimal = Decimal("0")
    seasonal_adjustments: Tuple[SeasonalRule, ...] = ()
    last_minute_discounts: Tuple[LeadTimeRule, ...] = ()
    orphan_gap_rules: Tuple[GapRule, ...] = ()
    length_of_stay_rules: Tuple[LosRule, ...] = ()

    @property
    def currency(self) -> CurrencyCode:
        """The single currency the template's monetary bounds are expressed in."""
        return self.min_price.currency

    def to_rule_set(self, listing_id: "IdLike") -> RuleSet:
        """Materialize a concrete :class:`RuleSet` for ``listing_id``.

        Construction runs the model's structural validation (positivity,
        ordering, single-currency, percentage bounds); a malformed template
        therefore raises :class:`ValidationError` here.
        """
        return RuleSet(
            listing_id=parse_uuid(listing_id),
            min_price=self.min_price,
            max_price=self.max_price,
            base_price_override=self.base_price_override,
            weekend_adjustment_pct=self.weekend_adjustment_pct,
            seasonal_adjustments=self.seasonal_adjustments,
            last_minute_discounts=self.last_minute_discounts,
            orphan_gap_rules=self.orphan_gap_rules,
            length_of_stay_rules=self.length_of_stay_rules,
        )

    @classmethod
    def from_rule_set(cls, rule_set: RuleSet, *, name: str = "") -> "RuleTemplate":
        """Build a reusable template from an existing rule set.

        The source rule set's listing association and identity are dropped; only
        its reusable pricing constraints are retained.
        """
        if not isinstance(rule_set, RuleSet):
            raise ValidationError(
                f"expected a RuleSet, got {type(rule_set).__name__}", field="ruleSet"
            )
        return cls(
            name=name,
            min_price=rule_set.min_price,
            max_price=rule_set.max_price,
            base_price_override=rule_set.base_price_override,
            weekend_adjustment_pct=rule_set.weekend_adjustment_pct,
            seasonal_adjustments=rule_set.seasonal_adjustments,
            last_minute_discounts=rule_set.last_minute_discounts,
            orphan_gap_rules=rule_set.orphan_gap_rules,
            length_of_stay_rules=rule_set.length_of_stay_rules,
        )


@dataclass(frozen=True)
class ListingApplicationResult:
    """The outcome of applying a template to a single listing (Requirement 7.6).

    Exactly one of ``rule_set`` (on success) or ``error`` (on failure) is
    populated. ``field_errors`` carries the structured field-level reasons when
    the failure came from rule-set validation (Requirement 7.7).
    """

    listing_id: UUID
    succeeded: bool
    rule_set: Optional[RuleSet] = None
    error: Optional[str] = None
    field_errors: Tuple[FieldError, ...] = ()

    @classmethod
    def success(cls, listing_id: UUID, rule_set: RuleSet) -> "ListingApplicationResult":
        return cls(listing_id=listing_id, succeeded=True, rule_set=rule_set)

    @classmethod
    def failure(
        cls,
        listing_id: UUID,
        error: str,
        field_errors: Tuple[FieldError, ...] = (),
    ) -> "ListingApplicationResult":
        return cls(
            listing_id=listing_id,
            succeeded=False,
            error=error,
            field_errors=field_errors,
        )


@dataclass(frozen=True)
class BulkResult:
    """Per-listing results of a bulk template application (Requirements 7.6, 7.7).

    ``results`` preserves the order of the requested listing ids. The convenience
    properties partition the results into the listings that succeeded (whose
    changes were committed) and those that failed (which were skipped without
    affecting the others).
    """

    user_id: UUID
    template_id: UUID
    results: Tuple[ListingApplicationResult, ...]

    @property
    def succeeded(self) -> Tuple[ListingApplicationResult, ...]:
        return tuple(r for r in self.results if r.succeeded)

    @property
    def failed(self) -> Tuple[ListingApplicationResult, ...]:
        return tuple(r for r in self.results if not r.succeeded)

    @property
    def success_count(self) -> int:
        return len(self.succeeded)

    @property
    def failure_count(self) -> int:
        return len(self.failed)

    @property
    def all_succeeded(self) -> bool:
        return all(r.succeeded for r in self.results)

    def __len__(self) -> int:  # pragma: no cover - convenience
        return len(self.results)


# ---------------------------------------------------------------------------
# Rules Service
# ---------------------------------------------------------------------------
class RulesService:
    """Stores, validates, and resolves user-controlled pricing rule sets.

    State is held in memory: rule sets are keyed by their id, and each listing
    maps to the id of its currently active rule set. The service is the authority
    for the *configured* numeric bounds (price ``[1, 1,000,000]``; percentages
    ``[-90%, +500%]``); the :class:`~pricexpert.models.RuleSet` model enforces
    structural invariants (positivity, ordering, single currency) at construction.
    """

    def __init__(self, portfolio_service=None) -> None:
        self._rule_sets: Dict[UUID, RuleSet] = {}
        self._active_by_listing: Dict[UUID, UUID] = {}
        # Reusable rule templates keyed by id (Requirements 7.6, 7.7).
        self._templates: Dict[UUID, "RuleTemplate"] = {}
        # Optional Portfolio Service dependency. When supplied, bulk template
        # application validates listing ownership and currency consistency
        # against the canonical listing records; when ``None`` those checks are
        # skipped and template rules are applied to the supplied ids as given.
        self._portfolio = portfolio_service

    # -- validation (Requirements 6.1, 6.2) ------------------------------
    def validate_rule_set(self, rule_set: RuleSet) -> ValidationResult:
        """Validate a rule set against the configured bounds.

        Collects every field-level failure into a :class:`ValidationResult`
        (Requirement 6.3) covering: ``minPrice``/``maxPrice`` within
        ``[1, 1,000,000]`` and ordered (Requirement 6.1); and every adjustment and
        discount percentage within ``[-90%, +500%]`` (Requirement 6.2).
        """
        if not isinstance(rule_set, RuleSet):
            return ValidationResult(
                (
                    FieldError(
                        "ruleSet",
                        f"expected a RuleSet, got {type(rule_set).__name__}",
                    ),
                )
            )

        errors: List[FieldError] = []

        # Requirement 6.1: configured price bounds [1, 1,000,000].
        for value, name in ((rule_set.min_price, "minPrice"), (rule_set.max_price, "maxPrice")):
            try:
                validate_price_within_bounds(value, field=name)
            except ValidationError as exc:
                errors.append(FieldError(exc.field or name, str(exc.args[0]), exc.bound))

        # Requirement 6.1: ordering minPrice <= maxPrice.
        try:
            validate_price_order(rule_set.min_price, rule_set.max_price)
        except ValidationError as exc:
            errors.append(FieldError(exc.field or "minPrice", str(exc.args[0]), exc.bound))

        # Requirement 6.2: percentage bounds for every adjustment/discount.
        errors.extend(self._validate_percentages(rule_set))

        return ValidationResult(tuple(errors))

    @staticmethod
    def _validate_percentages(rule_set: RuleSet) -> List[FieldError]:
        """Validate every adjustment/discount percentage (Requirement 6.2)."""
        errors: List[FieldError] = []

        def check(value, field_name: str) -> None:
            try:
                validate_percentage(value, field=field_name)
            except ValidationError as exc:
                errors.append(FieldError(exc.field or field_name, str(exc.args[0]), exc.bound))

        check(rule_set.weekend_adjustment_pct, "weekendAdjustmentPct")
        for i, rule in enumerate(rule_set.seasonal_adjustments):
            check(rule.adjustment_pct, f"seasonalAdjustments[{i}].adjustmentPct")
        for i, rule in enumerate(rule_set.last_minute_discounts):
            check(rule.discount_pct, f"lastMinuteDiscounts[{i}].discountPct")
        for i, rule in enumerate(rule_set.orphan_gap_rules):
            check(rule.discount_pct, f"orphanGapRules[{i}].discountPct")
        for i, rule in enumerate(rule_set.length_of_stay_rules):
            check(rule.discount_pct, f"lengthOfStayRules[{i}].discountPct")
        return errors

    # -- create (Requirements 6.1-6.4) -----------------------------------
    def create_rule_set(self, listing_id: IdLike, rule_set: RuleSet) -> RuleSet:
        """Validate and persist a new rule set, making it the listing's active set.

        On validation failure raises :class:`RuleSetValidationError` and leaves any
        previously active rule set for the listing unchanged (Requirement 6.3). On
        success the stored rule set becomes the active set for ``listing_id`` and is
        returned (Requirement 6.4).
        """
        listing = parse_uuid(listing_id)
        prepared = self._prepare_for_listing(rule_set, listing)
        self._reject_if_invalid(prepared)

        self._rule_sets[prepared.id] = prepared
        self._active_by_listing[listing] = prepared.id
        return prepared

    # -- update (Requirements 6.1-6.4) -----------------------------------
    def update_rule_set(self, rule_set_id: IdLike, rule_set: RuleSet) -> RuleSet:
        """Validate and persist an update to an existing rule set.

        The updated rule set keeps the identity ``rule_set_id`` and refreshes its
        ``updated_at`` timestamp. On validation failure raises
        :class:`RuleSetValidationError` and retains the previously active rule set
        unchanged (Requirement 6.3). Raises :class:`RuleSetNotFoundError` if no rule
        set with ``rule_set_id`` exists.
        """
        target = parse_uuid(rule_set_id)
        if target not in self._rule_sets:
            raise RuleSetNotFoundError(f"no rule set with id {target}")

        existing = self._rule_sets[target]
        # Preserve identity and the listing association of the rule set being
        # updated, and stamp a fresh updated_at.
        prepared = dataclasses.replace(
            rule_set,
            id=target,
            listing_id=existing.listing_id,
            updated_at=_dt.datetime.now(_dt.timezone.utc),
        )
        self._reject_if_invalid(prepared)

        self._rule_sets[target] = prepared
        # Keep this listing's active pointer aimed at the updated set.
        self._active_by_listing[prepared.listing_id] = target
        return prepared

    # -- read (Requirements 6.4, 6.5) ------------------------------------
    def get_active_rule_set(self, listing_id: IdLike) -> RuleSet:
        """Return the currently active rule set for ``listing_id``.

        Raises :class:`RuleSetNotFoundError` if the listing has no active rule set.
        """
        listing = parse_uuid(listing_id)
        active_id = self._active_by_listing.get(listing)
        if active_id is None:
            raise RuleSetNotFoundError(f"no active rule set for listing {listing}")
        return self._rule_sets[active_id]

    def get_resolved_active_rule_set(self, listing_id: IdLike) -> ResolvedRuleSet:
        """Return the active rule set wrapped for the Pricing Engine.

        The returned :class:`ResolvedRuleSet` resolves overlapping seasonal rules
        deterministically with last-defined-wins precedence (Requirements 6.4, 6.5).
        """
        return ResolvedRuleSet(self.get_active_rule_set(listing_id))

    # -- templates & bulk application (Requirements 7.6, 7.7) ------------
    def register_template(self, template: RuleTemplate) -> RuleTemplate:
        """Store a reusable :class:`RuleTemplate` and return it.

        The template is keyed by its ``id`` so it can later be applied across a
        portfolio via :meth:`apply_template_to_portfolio`.
        """
        if not isinstance(template, RuleTemplate):
            raise ValidationError(
                f"expected a RuleTemplate, got {type(template).__name__}",
                field="template",
            )
        self._templates[template.id] = template
        return template

    def get_template(self, template_id: IdLike) -> RuleTemplate:
        """Return a stored template or raise :class:`RuleSetNotFoundError`."""
        tid = parse_uuid(template_id)
        template = self._templates.get(tid)
        if template is None:
            raise RuleSetNotFoundError(f"no rule template with id {tid}")
        return template

    def apply_template_to_portfolio(
        self,
        user_id: IdLike,
        template: Union[RuleTemplate, IdLike],
        listing_ids: Sequence[IdLike],
    ) -> BulkResult:
        """Apply a rule template to 1..1,000 listings, isolating per-listing failures.

        For each listing the template is materialized into a concrete
        :class:`RuleSet` and validated/committed via :meth:`create_rule_set`. A
        listing that fails (invalid id, not owned by the user, currency mismatch,
        or rule-set validation failure) is recorded as a failure with a reason and
        skipped; it never prevents the remaining listings from being applied, and
        the successful listings' changes are committed (Requirements 7.6, 7.7).

        Args:
            user_id: the owner the bulk operation is scoped to.
            template: a :class:`RuleTemplate` instance or the id of a
                previously :meth:`register_template`-ed template.
            listing_ids: 1..1,000 listing ids to apply the template to.

        Returns:
            A :class:`BulkResult` with one :class:`ListingApplicationResult` per
            requested listing, in request order.

        Raises:
            ValidationError: if ``listing_ids`` is empty or has more than 1,000
                entries (the request itself is malformed, Requirement 7.6), or if
                the supplied ``user_id`` is not a valid identifier.
            RuleSetNotFoundError: if ``template`` is an id with no registered
                template.
        """
        owner = parse_uuid(user_id)
        resolved_template = self._resolve_template(template)

        ids = list(listing_ids)
        if not (BULK_LISTINGS_MIN <= len(ids) <= BULK_LISTINGS_MAX):
            raise ValidationError(
                f"a bulk template application must target between "
                f"{BULK_LISTINGS_MIN} and {BULK_LISTINGS_MAX} listings, "
                f"got {len(ids)}",
                field="listingIds",
                bound=f"[{BULK_LISTINGS_MIN}, {BULK_LISTINGS_MAX}]",
            )

        results: List[ListingApplicationResult] = []
        for raw in ids:
            results.append(self._apply_template_to_listing(owner, resolved_template, raw))

        return BulkResult(
            user_id=owner,
            template_id=resolved_template.id,
            results=tuple(results),
        )

    def _resolve_template(
        self, template: Union[RuleTemplate, IdLike]
    ) -> RuleTemplate:
        """Accept either a :class:`RuleTemplate` or the id of a stored one."""
        if isinstance(template, RuleTemplate):
            return template
        return self.get_template(template)

    def _apply_template_to_listing(
        self, owner: UUID, template: RuleTemplate, raw_listing_id: IdLike
    ) -> ListingApplicationResult:
        """Apply ``template`` to one listing, capturing any failure as a result.

        This never raises for a per-listing problem: every failure mode is turned
        into a :class:`ListingApplicationResult` failure so that one bad listing
        cannot abort the rest of the batch (Requirement 7.7).
        """
        # Resolve the id first so we can report a stable listing_id even on
        # malformed input.
        try:
            listing = parse_uuid(raw_listing_id)
        except Exception as exc:
            # The id itself is unusable; report it against the raw value.
            return ListingApplicationResult.failure(
                raw_listing_id,  # type: ignore[arg-type]
                f"invalid listing id: {exc}",
            )

        # Optional ownership + currency checks against the Portfolio Service.
        if self._portfolio is not None:
            ownership_error = self._check_listing_against_portfolio(
                owner, listing, template
            )
            if ownership_error is not None:
                return ownership_error

        # Materialize and commit; both construction and create_rule_set validate.
        try:
            candidate = template.to_rule_set(listing)
            stored = self.create_rule_set(listing, candidate)
        except RuleSetValidationError as exc:
            return ListingApplicationResult.failure(
                listing, str(exc), exc.result.errors
            )
        except ValidationError as exc:
            field_errors = (FieldError(exc.field or "ruleSet", str(exc.args[0]), exc.bound),)
            return ListingApplicationResult.failure(listing, str(exc), field_errors)
        except Exception as exc:  # defensive: any unexpected per-listing failure
            return ListingApplicationResult.failure(
                listing, f"failed to apply template: {exc}"
            )

        return ListingApplicationResult.success(listing, stored)

    def _check_listing_against_portfolio(
        self, owner: UUID, listing: UUID, template: RuleTemplate
    ) -> Optional[ListingApplicationResult]:
        """Validate listing existence, ownership, and currency via Portfolio.

        Returns a failure :class:`ListingApplicationResult` when a check fails, or
        ``None`` when the listing is eligible. Used only when a Portfolio Service
        dependency was injected.
        """
        try:
            record = self._portfolio.get_listing(listing)
        except Exception as exc:
            return ListingApplicationResult.failure(
                listing, f"listing not found: {exc}"
            )

        owner_id = getattr(record, "owner_id", None)
        if owner_id is not None and owner_id != owner:
            return ListingApplicationResult.failure(
                listing, "listing is not owned by the requesting user"
            )

        listing_currency = getattr(record, "currency", None)
        if listing_currency is not None and listing_currency != template.currency:
            return ListingApplicationResult.failure(
                listing,
                f"listing currency {listing_currency} does not match template "
                f"currency {template.currency}",
                (
                    FieldError(
                        "currency",
                        "template currency must match the listing currency",
                    ),
                ),
            )
        return None

    # -- internals -------------------------------------------------------
    def _prepare_for_listing(self, rule_set: RuleSet, listing: UUID) -> RuleSet:
        """Return ``rule_set`` bound to ``listing``.

        If the submitted rule set already targets ``listing`` it is returned
        unchanged; otherwise it is rebound so the persisted record and the active
        pointer stay consistent.
        """
        if rule_set.listing_id == listing:
            return rule_set
        return dataclasses.replace(rule_set, listing_id=listing)

    def _reject_if_invalid(self, rule_set: RuleSet) -> None:
        result = self.validate_rule_set(rule_set)
        if not result.is_valid:
            # Prior active rule set is left untouched (Requirement 6.3).
            raise RuleSetValidationError(result)


__all__ = [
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
