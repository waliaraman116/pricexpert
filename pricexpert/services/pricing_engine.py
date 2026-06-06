"""Pricing Engine Service (task 8.1: deterministic rule-application core).

This module implements Component 5 from the design (``PricingEngine``). Task 8.1
delivers only the *deterministic rule-application engine*: the pure computation
that takes a demand-driven base price plus a listing's resolved rule set and a
per-night context, applies the configured adjustments and discounts in a fixed,
deterministic order, and clamps the result into the rule set's ``[minPrice,
maxPrice]`` bounds -- all entirely within the listing's single currency.

What this task implements
-------------------------
- :func:`apply_rules` / :meth:`PricingEngine.apply_rules` -- the pure, deterministic
  core. Given a base :class:`~pricexpert.common.Money`, a
  :class:`~pricexpert.services.rules_service.ResolvedRuleSet`, and a
  :class:`NightContext`, it returns a :class:`RuleApplicationResult` carrying the
  final clamped price together with an ordered trace of the steps that produced
  it (so explainability can be layered on later without recomputation).

Requirements traceability
--------------------------
- **6.6** -- a configured weekend adjustment is applied to nights that fall on a
  configured weekend day.
- **6.7** -- a configured last-minute discount is applied to nights whose
  days-to-arrival is within the rule's ``withinDays`` threshold.
- **6.8** -- a configured orphan-gap discount is applied to vacant gaps whose
  length is ``<= maxGapNights``.
- **6.9** -- a configured length-of-stay discount is applied to stays whose night
  count is ``>= minNights``.
- **6.10** -- when several adjustments/discounts apply to the same night they are
  applied *multiplicatively* in the deterministic order: seasonal adjustment,
  then weekend adjustment, then length-of-stay discount, then last-minute
  discount, then orphan-gap discount.
- **6.11** -- the per-night result is clamped to ``[minPrice, maxPrice]`` inclusive.
- **13.2 / 13.3** -- every comparison and adjustment is performed within the
  listing's single currency; a base price in a different currency is rejected.

Determinism (Requirements 1.3, 1.4)
-----------------------------------
The computation contains no randomness or wall-clock reads: the night context
supplies all per-date facts (days-to-arrival, gap length, stay length), seasonal
overlaps are resolved by the rule set's deterministic last-defined-wins policy,
and when more than one discount of a kind could match, a single rule is chosen by
a documented, deterministic selection policy. Identical inputs therefore always
yield an identical :class:`RuleApplicationResult`.

Extensibility (later sequential tasks share this module)
--------------------------------------------------------
Tasks 8.2 (``computePrices`` orchestration), 9.1/9.2 (manual overrides and
``explainPrice``), and 10.1 (``recomputeAffected``) are added to the *same*
``PricingEngine`` class. To make that possible without rewrites:

- :class:`PricingEngine` accepts (optional) collaborators -- a rules service, a
  forecasting service, and an event bus -- in its constructor and stores them for
  later methods, while the task 8.1 core does not depend on any instance state.
- The rule-application core is also exposed as the free function
  :func:`apply_rules` so it can be reused/tested in isolation.
- The ordered :class:`RuleApplicationStep` trace is exactly the raw material
  ``explainPrice`` (task 9.2) needs to build a :class:`PriceExplanation`.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from pricexpert.common import (
    MAX_RANGE_DAYS,
    UUID,
    CurrencyCode,
    CurrencyMismatchError,
    Date,
    DateRange,
    InvalidMoneyError,
    Money,
    Numeric,
    PriceSource,
    parse_date,
    parse_uuid,
)
from pricexpert.events import PricesComputed, PricingEvent
from pricexpert.models import (
    ExplanationStep,
    GapRule,
    LeadTimeRule,
    LosRule,
    NightlyPrice,
    PriceExplanation,
    SeasonalRule,
)
from pricexpert.services.authorization import AuditLog
from pricexpert.services.rules_service import ResolvedRuleSet, RuleSetNotFoundError

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
#: Days of the week treated as "weekend nights" by default, using Python's
#: ``date.weekday()`` convention (Monday=0 .. Sunday=6). Friday(4) and
#: Saturday(5) are the typical high-demand short-term-rental weekend nights and
#: match the day-of-week lift used by the Forecasting Service. A caller may
#: override this per night via :attr:`NightContext.weekend_days` or per engine
#: via the constructor.
DEFAULT_WEEKEND_DAYS: FrozenSet[int] = frozenset({4, 5})

#: Stable identifiers for the kinds of rule-application step, in their fixed
#: precedence order (Requirement 6.10), plus the terminal clamp.
STEP_SEASONAL = "seasonal"
STEP_WEEKEND = "weekend"
STEP_LENGTH_OF_STAY = "length_of_stay"
STEP_LAST_MINUTE = "last_minute"
STEP_ORPHAN_GAP = "orphan_gap"
STEP_CLAMP = "clamp"

#: Inclusive bounds a manual override price must fall within (Requirements 3.1,
#: 3.5). A user-set override is intentionally *not* constrained by the active
#: rule set's ``[minPrice, maxPrice]`` -- it is the host's final say -- but it
#: must still be a sane, positive monetary amount.
OVERRIDE_PRICE_MIN: Decimal = Decimal("0.01")
OVERRIDE_PRICE_MAX: Decimal = Decimal("999999.99")


# ---------------------------------------------------------------------------
# Factor helpers
# ---------------------------------------------------------------------------
def _to_decimal_pct(pct) -> Decimal:
    return pct if isinstance(pct, Decimal) else Decimal(str(pct))


def adjustment_factor(pct) -> Decimal:
    """Return the multiplicative factor for an *adjustment* percentage.

    An adjustment of ``+15%`` scales the price by ``1.15`` and ``-10%`` by
    ``0.90`` (factor = ``1 + pct/100``). Used for seasonal and weekend
    adjustments (Requirements 6.6, 6.10).
    """
    return Decimal(1) + _to_decimal_pct(pct) / Decimal(100)


def discount_factor(pct) -> Decimal:
    """Return the multiplicative factor for a *discount* percentage.

    A discount of ``10%`` scales the price by ``0.90`` (factor = ``1 - pct/100``).
    Used for length-of-stay, last-minute, and orphan-gap discounts (Requirements
    6.7-6.10).
    """
    return Decimal(1) - _to_decimal_pct(pct) / Decimal(100)


# ---------------------------------------------------------------------------
# Per-night context
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NightContext:
    """The per-night facts the rule engine needs to decide rule applicability.

    All values are supplied by the caller (task 8.2 will derive them from the
    listing's calendar, bookings, and the computation's reference date), which
    keeps :func:`apply_rules` pure and deterministic.

    Attributes:
        date: the night being priced. Its weekday drives weekend applicability
            (Requirement 6.6).
        days_to_arrival: whole days between the computation's reference date and
            this night, used for last-minute discounts (Requirement 6.7). ``None``
            (or a negative value) means "not a candidate for last-minute".
        gap_length_nights: the length, in nights, of the vacant gap this night
            belongs to, used for orphan-gap discounts (Requirement 6.8). ``None``
            means "not part of a measured gap".
        stay_length_nights: the night count of the stay this night belongs to,
            used for length-of-stay discounts (Requirement 6.9). ``None`` means
            "no stay length known".
        weekend_days: optional override of the weekend day set for this night;
            when ``None`` the engine's configured default is used.
    """

    date: Date
    days_to_arrival: Optional[int] = None
    gap_length_nights: Optional[int] = None
    stay_length_nights: Optional[int] = None
    weekend_days: Optional[FrozenSet[int]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", parse_date(self.date))
        if self.weekend_days is not None:
            object.__setattr__(self, "weekend_days", frozenset(self.weekend_days))


# ---------------------------------------------------------------------------
# Result types (ordered derivation trace + final price)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RuleApplicationStep:
    """One step in the deterministic derivation of a night's price.

    The steps form an ordered, chained trace: each step's :attr:`price_before`
    equals the previous step's :attr:`price_after`, and the final step's
    :attr:`price_after` is the night's final clamped price. This is exactly the
    structure ``explainPrice`` (task 9.2) turns into a
    :class:`~pricexpert.models.PriceExplanation`.

    Attributes:
        kind: one of the ``STEP_*`` constants identifying the rule kind (or the
            terminal clamp).
        description: a short human-readable summary of what was applied.
        factor: the multiplicative factor applied at this step, or ``None`` for
            the clamp step (which is not a multiplication).
        price_before: the price entering this step.
        price_after: the price leaving this step.
        rule: the concrete rule object that was applied (``SeasonalRule``,
            ``LeadTimeRule``, ``GapRule`` or ``LosRule``), or ``None`` for the
            weekend adjustment (which lives on the rule set) and the clamp.
    """

    kind: str
    description: str
    factor: Optional[Decimal]
    price_before: Money
    price_after: Money
    rule: Optional[object] = None


@dataclass(frozen=True)
class RuleApplicationResult:
    """The outcome of applying a rule set to a single night.

    Attributes:
        base_price: the demand-driven base price the rules were applied to.
        final_price: the final price after all adjustments/discounts and the
            ``[minPrice, maxPrice]`` clamp (Requirement 6.11).
        pre_clamp_price: the price after all adjustments/discounts but *before*
            clamping; useful for explanation and diagnostics.
        steps: the ordered, chained derivation trace (may be empty when no rule
            applied and no clamping was needed).
        applied_rule_ids: identifiers of the rules that affected this night. The
            component rules (seasonal/lead-time/gap/LOS) have no ids of their own,
            so this carries the rule set's id once when at least one adjustment or
            discount was applied -- the identifier task 8.2 records on the
            ``NightlyPrice`` (Requirement 1.5).
    """

    base_price: Money
    final_price: Money
    pre_clamp_price: Money
    steps: Tuple[RuleApplicationStep, ...]
    applied_rule_ids: Tuple[UUID, ...] = ()

    @property
    def changed(self) -> bool:
        """``True`` if the final price differs from the base price."""
        return self.final_price != self.base_price


@dataclass(frozen=True)
class _PriceDerivation:
    """The derivation trace retained alongside a persisted ``NightlyPrice``.

    Task 9.2 (``explainPrice``) must be able to reconstruct *how* a stored price
    was reached without recomputing it. ``compute_prices`` and ``set_override``
    therefore stash this lightweight record next to the price (keyed by
    ``(listing, date)``) via :meth:`PricingEngine._persist`, capturing exactly the
    raw material :meth:`PricingEngine.explain_price` turns into an ordered
    :class:`~pricexpert.models.PriceExplanation`:

    Attributes:
        source: the source of the persisted price (``AUTO`` or ``MANUAL_OVERRIDE``)
            so the explanation can reflect a manual override as the final price.
        base_price: the recommended base price the derivation started from
            (Requirement 4.1's first step).
        demand_index: the Demand_Index recorded for the date (surfaced in the
            opening explanation step for context).
        low_confidence: ``True`` when the underlying recommendation was produced
            with degraded inputs, which adds a low-confidence step (Requirement
            4.3).
        rule_steps: the ordered, chained rule-application steps produced by
            :func:`apply_rules` (empty for a manual override).
        final_price: the final price the trace must end on -- equal to the stored
            ``NightlyPrice.final_price`` (Requirement 4.2).
    """

    source: PriceSource
    base_price: Money
    demand_index: Decimal
    low_confidence: bool
    rule_steps: Tuple[RuleApplicationStep, ...]
    final_price: Money


# ---------------------------------------------------------------------------
# Deterministic rule selection helpers
# ---------------------------------------------------------------------------
def select_length_of_stay_rule(
    rules: Sequence[LosRule], stay_length_nights: Optional[int]
) -> Optional[LosRule]:
    """Pick the length-of-stay rule that applies to a stay, deterministically.

    A rule applies when ``stay_length_nights >= rule.min_nights`` (Requirement
    6.9). When several rules qualify the most specific tier -- the one with the
    largest ``min_nights`` -- is chosen; ties are broken by last-defined-wins
    (definition order), so the result is deterministic.
    """
    if stay_length_nights is None:
        return None
    best: Optional[LosRule] = None
    for rule in rules:
        if stay_length_nights >= rule.min_nights:
            if best is None or rule.min_nights >= best.min_nights:
                best = rule
    return best


def select_last_minute_rule(
    rules: Sequence[LeadTimeRule], days_to_arrival: Optional[int]
) -> Optional[LeadTimeRule]:
    """Pick the last-minute rule that applies to a night, deterministically.

    A rule applies when ``0 <= days_to_arrival <= rule.within_days`` (Requirement
    6.7). When several rules qualify the tightest window -- the one with the
    smallest ``within_days`` -- is chosen; ties are broken by last-defined-wins,
    so the result is deterministic.
    """
    if days_to_arrival is None or days_to_arrival < 0:
        return None
    best: Optional[LeadTimeRule] = None
    for rule in rules:
        if days_to_arrival <= rule.within_days:
            if best is None or rule.within_days <= best.within_days:
                best = rule
    return best


def select_orphan_gap_rule(
    rules: Sequence[GapRule], gap_length_nights: Optional[int]
) -> Optional[GapRule]:
    """Pick the orphan-gap rule that applies to a night, deterministically.

    A rule applies when the night's gap is non-empty and ``gap_length_nights <=
    rule.max_gap_nights`` (Requirement 6.8). When several rules qualify the
    tightest -- the one with the smallest ``max_gap_nights`` -- is chosen; ties
    are broken by last-defined-wins, so the result is deterministic.
    """
    if gap_length_nights is None or gap_length_nights < 1:
        return None
    best: Optional[GapRule] = None
    for rule in rules:
        if gap_length_nights <= rule.max_gap_nights:
            if best is None or rule.max_gap_nights <= best.max_gap_nights:
                best = rule
    return best


# ---------------------------------------------------------------------------
# Core rule-application function (pure, deterministic)
# ---------------------------------------------------------------------------
def apply_rules(
    base_price: Money,
    resolved_rule_set: ResolvedRuleSet,
    context: NightContext,
    *,
    weekend_days: FrozenSet[int] = DEFAULT_WEEKEND_DAYS,
) -> RuleApplicationResult:
    """Apply a listing's rule set to one night's base price, deterministically.

    Adjustments and discounts are applied multiplicatively in the fixed order
    mandated by Requirement 6.10 -- seasonal, weekend, length-of-stay,
    last-minute, orphan-gap -- and the result is then clamped to the rule set's
    ``[minPrice, maxPrice]`` bounds (Requirement 6.11). Every operation runs in
    the listing's single currency (Requirements 13.2, 13.3); a ``base_price`` in
    a different currency is rejected with :class:`CurrencyMismatchError`.

    Args:
        base_price: the demand-driven base price for the night, expressed in the
            listing's currency.
        resolved_rule_set: the active rule set wrapped for deterministic seasonal
            overlap resolution.
        context: the per-night facts (date, days-to-arrival, gap length, stay
            length) that determine which rules apply.
        weekend_days: the day-of-week set treated as weekend nights, unless the
            context overrides it.

    Returns:
        A :class:`RuleApplicationResult` with the final clamped price and the
        ordered derivation trace.
    """
    if not isinstance(resolved_rule_set, ResolvedRuleSet):
        raise TypeError("resolved_rule_set must be a ResolvedRuleSet")
    if not isinstance(base_price, Money):
        raise TypeError("base_price must be a Money value")

    rule_set = resolved_rule_set.rule_set
    # Currency consistency (Requirements 13.2, 13.3): refuse to mix currencies.
    if base_price.currency != rule_set.currency:
        raise CurrencyMismatchError(
            f"base price currency {base_price.currency} does not match the rule "
            f"set currency {rule_set.currency}"
        )

    effective_weekend = context.weekend_days if context.weekend_days is not None else weekend_days

    steps: List[RuleApplicationStep] = []
    any_rule_applied = False
    current = base_price

    # 1. Seasonal adjustment (deterministic last-defined-wins via the resolver).
    seasonal: Optional[SeasonalRule] = resolved_rule_set.seasonal_adjustment_for(context.date)
    if seasonal is not None:
        factor = adjustment_factor(seasonal.adjustment_pct)
        after = current.scale(factor)
        steps.append(
            RuleApplicationStep(
                kind=STEP_SEASONAL,
                description=(
                    f"Seasonal adjustment {seasonal.adjustment_pct}% for "
                    f"{seasonal.start_date.isoformat()}..{seasonal.end_date.isoformat()}"
                ),
                factor=factor,
                price_before=current,
                price_after=after,
                rule=seasonal,
            )
        )
        current = after
        any_rule_applied = True

    # 2. Weekend adjustment (only when configured, i.e. a non-zero percentage).
    if context.date.weekday() in effective_weekend and rule_set.weekend_adjustment_pct != 0:
        factor = adjustment_factor(rule_set.weekend_adjustment_pct)
        after = current.scale(factor)
        steps.append(
            RuleApplicationStep(
                kind=STEP_WEEKEND,
                description=f"Weekend adjustment {rule_set.weekend_adjustment_pct}%",
                factor=factor,
                price_before=current,
                price_after=after,
                rule=None,
            )
        )
        current = after
        any_rule_applied = True

    # 3. Length-of-stay discount.
    los = select_length_of_stay_rule(rule_set.length_of_stay_rules, context.stay_length_nights)
    if los is not None:
        factor = discount_factor(los.discount_pct)
        after = current.scale(factor)
        steps.append(
            RuleApplicationStep(
                kind=STEP_LENGTH_OF_STAY,
                description=(
                    f"Length-of-stay discount {los.discount_pct}% for stays of "
                    f"{los.min_nights}+ nights"
                ),
                factor=factor,
                price_before=current,
                price_after=after,
                rule=los,
            )
        )
        current = after
        any_rule_applied = True

    # 4. Last-minute discount.
    last_minute = select_last_minute_rule(
        rule_set.last_minute_discounts, context.days_to_arrival
    )
    if last_minute is not None:
        factor = discount_factor(last_minute.discount_pct)
        after = current.scale(factor)
        steps.append(
            RuleApplicationStep(
                kind=STEP_LAST_MINUTE,
                description=(
                    f"Last-minute discount {last_minute.discount_pct}% within "
                    f"{last_minute.within_days} days of arrival"
                ),
                factor=factor,
                price_before=current,
                price_after=after,
                rule=last_minute,
            )
        )
        current = after
        any_rule_applied = True

    # 5. Orphan-gap discount.
    gap = select_orphan_gap_rule(rule_set.orphan_gap_rules, context.gap_length_nights)
    if gap is not None:
        factor = discount_factor(gap.discount_pct)
        after = current.scale(factor)
        steps.append(
            RuleApplicationStep(
                kind=STEP_ORPHAN_GAP,
                description=(
                    f"Orphan-gap discount {gap.discount_pct}% for gaps of up to "
                    f"{gap.max_gap_nights} nights"
                ),
                factor=factor,
                price_before=current,
                price_after=after,
                rule=gap,
            )
        )
        current = after
        any_rule_applied = True

    pre_clamp = current

    # Final clamp to [minPrice, maxPrice] (Requirement 6.11).
    clamped = current.clamp(rule_set.min_price, rule_set.max_price)
    if clamped != current:
        steps.append(
            RuleApplicationStep(
                kind=STEP_CLAMP,
                description=(
                    f"Clamp to [{rule_set.min_price.amount}, {rule_set.max_price.amount}]"
                ),
                factor=None,
                price_before=current,
                price_after=clamped,
                rule=None,
            )
        )

    applied_rule_ids: Tuple[UUID, ...] = (rule_set.id,) if any_rule_applied else ()

    return RuleApplicationResult(
        base_price=base_price,
        final_price=clamped,
        pre_clamp_price=pre_clamp,
        steps=tuple(steps),
        applied_rule_ids=applied_rule_ids,
    )


# ---------------------------------------------------------------------------
# Orchestration types and errors (task 8.2: computePrices)
# ---------------------------------------------------------------------------
#: Accept either a parsed identifier or its string form at the service boundary.
IdLike = "UUID | str"

#: A clock returns "today" as a :class:`Date`; injected for deterministic tests.
ClockLike = Callable[[], Date]


class PricingEngineError(Exception):
    """Base class for Pricing Engine orchestration errors (task 8.2).

    ``computePrices`` rejects a request -- producing **no** ``NightlyPrice`` -- by
    raising one of the subclasses below, each mapping to a specific acceptance
    criterion. Catching :class:`PricingEngineError` therefore catches every
    "request rejected" outcome the engine defines.
    """


class PricingDateRangeError(PricingEngineError):
    """Raised when ``computePrices`` is given an invalid date range (Requirement 1.7).

    The request is rejected and no ``NightlyPrice`` is produced. Note that a range
    whose end precedes its start cannot even be constructed (``DateRange`` enforces
    ``end >= start`` and raises :class:`~pricexpert.common.InvalidDateRangeError`);
    this error covers the remaining invalid case -- a span outside ``1..365``.
    """


class RuleSetUnavailableError(PricingEngineError):
    """Raised when no valid active rule set exists for the listing (Requirement 1.8).

    Covers both "no active rule set for the listing" and an active rule set whose
    ``minPrice`` exceeds its ``maxPrice``. The computation is rejected and no
    ``NightlyPrice`` is produced.
    """


class DemandUnavailableError(PricingEngineError):
    """Raised when the demand forecast / Demand_Index is unavailable (Requirement 1.9).

    No AUTO-source ``NightlyPrice`` is produced; the caller receives a clear
    indication that the demand input was unavailable.
    """


class InvalidOverrideError(PricingEngineError):
    """Raised when a manual override price is rejected (Requirement 3.5).

    A manual override must be a numeric monetary amount within the inclusive
    range ``[0.01, 999,999.99]``. When the submitted value is non-numeric or
    falls outside those bounds the override is rejected, the previously effective
    ``NightlyPrice`` for the date is left unchanged, and this error is raised to
    indicate the override price is invalid.
    """


class NoPriceToExplainError(PricingEngineError):
    """Raised when ``explainPrice`` is asked about a date with no Final_Price (Requirement 4.5).

    When the listing/date has no persisted ``NightlyPrice`` (no ``Final_Price``
    has ever been computed or overridden for it), there is nothing to explain. The
    request is rejected with this error and **no** partial
    :class:`~pricexpert.models.PriceExplanation` is returned.
    """


class RecomputeEventError(PricingEngineError):
    """Base class for a rejected incremental-recomputation event (Requirement 2.3).

    ``recomputeAffected`` rejects an event -- leaving **all** previously computed
    prices unchanged -- by raising one of the subclasses below. The offending
    event is attached as :attr:`event` so callers (and the error indication) can
    identify exactly which event was rejected.
    """

    def __init__(self, message: str, *, event: object = None) -> None:
        super().__init__(message)
        #: The event that was rejected, for identification (Requirement 2.3).
        self.event = event


class MalformedEventError(RecomputeEventError):
    """Raised when ``recomputeAffected`` receives a malformed event (Requirement 2.3).

    Covers an object that is not a :class:`~pricexpert.events.PricingEvent`, an
    event whose ``affected_range`` is not a valid :class:`~pricexpert.common.DateRange`
    or spans outside ``1..365`` dates, or an event whose ``listing_id`` is not a
    valid identifier. The event is rejected and no prices are changed.
    """


class UnknownListingEventError(RecomputeEventError):
    """Raised when a recomputation event references an unknown listing (Requirement 2.3).

    The listing cannot be priced because it has no resolvable active rule set
    (it does not exist, or no rules were ever configured for it). The event is
    rejected and all previously computed prices are left unchanged.
    """


# ---------------------------------------------------------------------------
# Pricing Engine
# ---------------------------------------------------------------------------
class PricingEngine:
    """Authoritative producer of recommended nightly prices (design Component 5).

    Task 8.1 implements the deterministic rule-application core exposed via
    :meth:`apply_rules`, and task 8.2 adds the :meth:`compute_prices`
    orchestration (the design's ``computePrices``) on top of it. The remaining
    entry points -- manual-override handling and ``explainPrice`` (tasks
    9.1/9.2) and ``recomputeAffected`` (task 10.1) -- are layered onto this class
    by later tasks, reusing the in-memory price store and the :meth:`_persist`
    write seam without changing this class's shape.

    Args:
        rules_service: the Pricing Rules Service used to resolve a listing's
            active rule set (``getResolvedActiveRuleSet``).
        forecasting_service: the Demand Forecasting Service used to obtain the
            demand-driven base price recommendation (``recommendBasePrice``).
        event_bus: the event bus on which ``PricesComputed`` is published.
        weekend_days: the default day-of-week set treated as weekend nights.
        clock: a callable returning "today" as a :class:`Date`, used to derive
            each night's days-to-arrival. Injectable for deterministic tests;
            defaults to :func:`datetime.date.today`.
    """

    def __init__(
        self,
        *,
        rules_service=None,
        forecasting_service=None,
        event_bus=None,
        weekend_days: FrozenSet[int] = DEFAULT_WEEKEND_DAYS,
        clock: Optional[ClockLike] = None,
        audit_log: Optional[AuditLog] = None,
        authorization_service=None,
    ) -> None:
        self._rules_service = rules_service
        self._forecasting_service = forecasting_service
        self._event_bus = event_bus
        self._weekend_days: FrozenSet[int] = frozenset(weekend_days)
        self._clock: ClockLike = clock or _dt.date.today
        # Audit trail for manual-override changes (Requirement 3.4). Callers may
        # inject a shared :class:`~pricexpert.services.authorization.AuditLog`
        # (or an ``AuthorizationService`` whose audit log is reused) so override
        # changes land in the same tamper-resistant trail as rule changes; when
        # neither is supplied the engine keeps its own log so actor + timestamp
        # are always recorded.
        self._authorization = authorization_service
        if audit_log is not None:
            self._audit: AuditLog = audit_log
        elif authorization_service is not None:
            self._audit = authorization_service.audit_log
        else:
            self._audit = AuditLog()
        # In-memory store of the latest computed NightlyPrice per (listing, date).
        # This is the persistence seam later sequential tasks build on: task 9.1
        # (manual overrides) and task 10.1 (incremental recompute, latest-wins)
        # refine how records are written via :meth:`_persist`, while the
        # integration price-provider and ``explainPrice`` read records back via
        # :meth:`get_price` / :meth:`get_prices` -- so neither ``compute_prices``
        # nor its callers need to be rewritten.
        self._prices: Dict[Tuple[UUID, Date], NightlyPrice] = {}
        # Derivation traces retained in lockstep with ``_prices`` so
        # :meth:`explain_price` (task 9.2) can rebuild a ``PriceExplanation``
        # without recomputing. :meth:`_persist` keeps this map consistent with
        # the effective price for each ``(listing, date)`` key.
        self._traces: Dict[Tuple[UUID, Date], _PriceDerivation] = {}
        # Registry of dates with an in-effect MANUAL_OVERRIDE. While a key is
        # present here, :meth:`_persist` preserves the override against AUTO
        # recomputation (Requirement 3.2); clearing the override removes the key
        # so AUTO resumes on the next computation (Requirement 3.3).
        self._overrides: Dict[Tuple[UUID, Date], NightlyPrice] = {}

    @property
    def weekend_days(self) -> FrozenSet[int]:
        """The default set of weekend day-of-week values for this engine."""
        return self._weekend_days

    @property
    def audit_log(self) -> AuditLog:
        """The audit trail recording manual-override changes (Requirement 3.4)."""
        return self._audit

    def apply_rules(
        self,
        base_price: Money,
        resolved_rule_set: ResolvedRuleSet,
        context: NightContext,
    ) -> RuleApplicationResult:
        """Apply a rule set to one night's base price (see :func:`apply_rules`).

        Delegates to the module-level :func:`apply_rules`, supplying this engine's
        configured default weekend-day set (which the context may still override).
        """
        return apply_rules(
            base_price,
            resolved_rule_set,
            context,
            weekend_days=self._weekend_days,
        )

    # ------------------------------------------------------------------
    # computePrices orchestration (task 8.2)
    # ------------------------------------------------------------------
    def compute_prices(
        self, listing_id: "IdLike", date_range: DateRange
    ) -> List[NightlyPrice]:
        """Compute one AUTO ``NightlyPrice`` per date over ``date_range``.

        Orchestrates the full price computation for a listing (design Component 5,
        ``computePrices``): it resolves the listing's active rule set and its
        demand-driven base-price recommendations, applies the deterministic rule
        engine (:meth:`apply_rules`) to each night, records the result, persists
        the records, and publishes a ``PricesComputed`` event.

        For each date the produced :class:`~pricexpert.models.NightlyPrice` carries
        the recommended base price and Demand_Index from the forecast and the
        identifiers of the rules that affected the night (Requirement 1.5), with
        source ``AUTO`` and a ``finalPrice`` clamped within the rule set's
        ``[minPrice, maxPrice]`` bounds (Requirement 1.2, enforced by the rule
        engine). Exactly one record is produced per date in the range
        (Requirement 1.1), and the rule engine's fixed precedence order makes the
        result deterministic for identical inputs (Requirements 1.3, 1.4).

        On success a :class:`~pricexpert.events.PricesComputed` event for the
        listing and date range is published (Requirement 1.6).

        Args:
            listing_id: the listing to price (id or its string form).
            date_range: an inclusive 1..365-date range to compute prices for.

        Returns:
            The produced ``NightlyPrice`` records in ascending date order.

        Raises:
            PricingDateRangeError: if the range span is outside ``1..365``
                (Requirement 1.7); no ``NightlyPrice`` is produced.
            RuleSetUnavailableError: if the listing has no active rule set, or its
                ``minPrice`` exceeds its ``maxPrice`` (Requirement 1.8); no
                ``NightlyPrice`` is produced.
            DemandUnavailableError: if the demand forecast / Demand_Index is
                unavailable (Requirement 1.9); no AUTO ``NightlyPrice`` is produced.
        """
        listing = parse_uuid(listing_id)

        # Requirement 1.7: reject an invalid date range before doing any work.
        self._validate_date_range(date_range)

        # Requirement 1.8: a valid active rule set must exist.
        resolved_rule_set = self._resolve_rule_set(listing)

        # Requirement 1.9: a per-date demand recommendation must be available.
        recommendations = self._resolve_demand(listing, date_range)
        recommendation_by_date = {rec.date: rec for rec in recommendations}

        today = self._clock()
        produced: List[NightlyPrice] = []
        for date in date_range.dates():
            recommendation = recommendation_by_date.get(date)
            if recommendation is None:
                # The forecast did not cover this date: treat the demand input as
                # unavailable rather than fabricating a price (Requirement 1.9).
                raise DemandUnavailableError(
                    f"no demand recommendation for listing {listing} on "
                    f"{date.isoformat()}"
                )

            price, derivation = self._compute_night(
                listing, date, recommendation, resolved_rule_set, today
            )
            # Persisting an AUTO price for a date that has an in-effect manual
            # override preserves the override unchanged (Requirement 3.2); in
            # that case the preserved override -- not the freshly computed AUTO
            # price -- is the effective record for the date.
            effective = self._persist(price, derivation)
            produced.append(effective)

        # Requirement 1.6: announce the completed computation.
        self._publish_prices_computed(listing, date_range, len(produced))
        return produced

    def _compute_night(
        self,
        listing: UUID,
        date: Date,
        recommendation,
        resolved_rule_set: ResolvedRuleSet,
        today: Date,
    ) -> Tuple[NightlyPrice, _PriceDerivation]:
        """Compute one AUTO ``NightlyPrice`` (and its derivation trace) for a date.

        Shared by :meth:`compute_prices` and :meth:`recompute_affected` so a date
        is priced identically however it is reached: the per-night context is
        derived from ``today`` (days-to-arrival), the rule engine is applied to the
        recommendation's base price using the supplied resolved rule set, and the
        ordered derivation trace is retained alongside the price so
        :meth:`explain_price` can rebuild a chained ``PriceExplanation`` -- with a
        low-confidence step when the recommendation was degraded (Req 4.3) --
        without recomputing.
        """
        context = NightContext(
            date=date,
            days_to_arrival=self._days_to_arrival(date, today),
        )
        result = self.apply_rules(
            recommendation.recommended_base_price, resolved_rule_set, context
        )
        price = NightlyPrice(
            listing_id=listing,
            date=date,
            final_price=result.final_price,
            recommended_base_price=recommendation.recommended_base_price,
            demand_index=recommendation.demand_index,
            source=PriceSource.AUTO,
            applied_rule_ids=result.applied_rule_ids,
        )
        derivation = _PriceDerivation(
            source=PriceSource.AUTO,
            base_price=recommendation.recommended_base_price,
            demand_index=recommendation.demand_index,
            low_confidence=self._is_low_confidence(recommendation),
            rule_steps=result.steps,
            final_price=result.final_price,
        )
        return price, derivation

    # ------------------------------------------------------------------
    # Incremental recomputation on change (task 10.1)
    # ------------------------------------------------------------------
    def recompute_affected(self, event: PricingEvent) -> List[NightlyPrice]:
        """Recompute only the dates affected by an event (design ``recomputeAffected``).

        Reacts to a booking, calendar, market-data, or rule-change
        :class:`~pricexpert.events.PricingEvent` by recomputing **only** the dates
        in the event's ``affected_range`` and leaving every other date untouched
        (Requirement 2.1). The listing's active rule set is resolved **once** at
        the start and reused as an immutable snapshot for every affected date, so a
        concurrent rule edit cannot change the rules mid-computation (Requirement
        2.4); the edit simply publishes a fresh event whose later result wins.

        Each affected date is priced through the same deterministic core as
        :meth:`compute_prices` and persisted with *latest-wins* semantics: the
        record with the latest ``computedAt`` is retained, and when two results
        carry identical ``computedAt`` timestamps a deterministic tie-break keeps
        exactly one so repeated evaluations converge on the same retained record
        (Requirements 2.5, 2.6). An in-effect ``MANUAL_OVERRIDE`` for an affected
        date is preserved across the recomputation (Requirement 3.2).

        On success a :class:`~pricexpert.events.PricesComputed` event is published
        for the affected listing and range.

        Args:
            event: the :class:`~pricexpert.events.PricingEvent` describing the
                change (listing, affected date range, and change type).

        Returns:
            The effective ``NightlyPrice`` records for the affected dates, in
            ascending date order (a preserved override for an overridden date,
            otherwise the retained latest-wins record).

        Raises:
            MalformedEventError: if ``event`` is not a well-formed
                :class:`~pricexpert.events.PricingEvent` (bad type, invalid
                ``affected_range``, or unusable ``listing_id``); all previously
                computed prices are left unchanged (Requirement 2.3).
            UnknownListingEventError: if the event references a listing with no
                resolvable active rule set (unknown/non-existent listing); all
                previously computed prices are left unchanged (Requirement 2.3).
            DemandUnavailableError: if the demand input for the affected dates is
                unavailable; no prices are changed.
        """
        # Requirement 2.3: validate the event up-front so a malformed event is
        # rejected before any state is touched and prior prices stay unchanged.
        self._validate_event(event)
        listing = parse_uuid(event.listing_id)
        affected_range = event.affected_range

        # Requirement 2.4: capture the resolved rule set ONCE as a snapshot and
        # reuse it for every affected date. Requirement 2.3: an event for a
        # listing with no resolvable active rule set is rejected as unknown.
        try:
            rule_set_snapshot = self._resolve_rule_set(listing)
        except RuleSetUnavailableError as exc:
            raise UnknownListingEventError(
                f"recomputation event rejected: listing {listing} has no active "
                f"rule set (unknown or non-existent listing)",
                event=event,
            ) from exc

        # Demand recommendations for the affected dates only (Requirement 2.1).
        recommendations = self._resolve_demand(listing, affected_range)
        recommendation_by_date = {rec.date: rec for rec in recommendations}

        today = self._clock()
        produced: List[NightlyPrice] = []
        # Requirement 2.1: iterate only the affected range; dates outside it are
        # never read or written here.
        for date in affected_range.dates():
            recommendation = recommendation_by_date.get(date)
            if recommendation is None:
                raise DemandUnavailableError(
                    f"no demand recommendation for listing {listing} on "
                    f"{date.isoformat()}"
                )
            price, derivation = self._compute_night(
                listing, date, recommendation, rule_set_snapshot, today
            )
            # Requirements 2.5/2.6: retain by latest computedAt with a
            # deterministic tie-break; an in-effect override is still preserved.
            effective = self._persist(price, derivation, latest_wins=True)
            produced.append(effective)

        self._publish_prices_computed(listing, affected_range, len(produced))
        return produced

    def subscribe_to_events(self, event_bus=None) -> "object":
        """Subscribe to :class:`~pricexpert.events.PricingEvent` to drive recompute.

        Wires this engine to an event bus so every published ``PricingEvent`` (and
        its subclasses, e.g. :class:`~pricexpert.events.ListingDataChanged`)
        triggers :meth:`recompute_affected` for the affected dates (Requirement
        2.1). A rejected event (malformed or unknown listing) is swallowed so it
        leaves prices unchanged without disrupting other subscribers (Requirement
        2.3).

        Args:
            event_bus: the bus to subscribe on; defaults to the bus injected at
                construction.

        Returns:
            The :class:`~pricexpert.events.Subscription` handle (call
            ``unsubscribe()`` to stop listening).

        Raises:
            PricingEngineError: if no event bus is available to subscribe to.
        """
        bus = event_bus if event_bus is not None else self._event_bus
        if bus is None:
            raise PricingEngineError(
                "no event bus is configured to subscribe to pricing events"
            )
        return bus.subscribe(PricingEvent, self._on_pricing_event)

    def _on_pricing_event(self, event: PricingEvent) -> None:
        """Bus handler: recompute affected dates, ignoring non-actionable events.

        A rejected/unactionable event (malformed, unknown listing, or unavailable
        demand) leaves prices unchanged (Requirement 2.3) and must not break bus
        dispatch for other subscribers, so those outcomes are swallowed here.
        """
        try:
            self.recompute_affected(event)
        except PricingEngineError:
            # The event is not actionable; prices are already left unchanged.
            return

    # ------------------------------------------------------------------
    # Manual override handling (task 9.1)
    # ------------------------------------------------------------------
    def set_override(
        self,
        listing_id: "IdLike",
        date: Date,
        price: "Money | Numeric",
        *,
        actor_id: "IdLike",
        currency: Optional[CurrencyCode] = None,
        demand_index: Optional[Decimal] = None,
        recommended_base_price: Optional[Money] = None,
    ) -> NightlyPrice:
        """Record a manual price override for a listing/date (Requirement 3.1).

        Sets the night's ``NightlyPrice`` to a host-chosen ``price`` with source
        ``MANUAL_OVERRIDE`` and marks the date as overridden so that subsequent
        automatic recomputations preserve it (Requirement 3.2). The change is
        recorded in the audit trail with the actor identity and a timestamp
        (Requirement 3.4).

        Unlike an AUTO price, a manual override is *not* clamped to the active
        rule set's ``[minPrice, maxPrice]`` bounds -- it is the host's final say --
        but it must be a numeric amount within ``[0.01, 999,999.99]`` inclusive.

        Args:
            listing_id: the listing being priced (id or its string form).
            date: the date to override.
            price: the override price, as a :class:`~pricexpert.common.Money` or a
                numeric amount (``int``/``str``/``Decimal``). When a bare numeric
                is given, ``currency`` (or the currency of the date's existing
                price) determines the currency.
            actor_id: the authenticated user recording the override; logged for
                auditability (Requirement 3.4). A missing/invalid actor is
                rejected and leaves the prior price unchanged.
            currency: the currency to use when ``price`` is a bare numeric and no
                prior price exists for the date.
            demand_index: optional Demand_Index to record on the override; defaults
                to the date's existing record's value, else ``0``.
            recommended_base_price: optional recommended base price to record;
                defaults to the date's existing record's value (when its currency
                matches), else the override price itself.

        Returns:
            The recorded ``MANUAL_OVERRIDE`` :class:`~pricexpert.models.NightlyPrice`.

        Raises:
            InvalidOverrideError: if ``price`` is non-numeric or outside
                ``[0.01, 999,999.99]`` (Requirement 3.5); the previously effective
                price for the date is retained unchanged.
            UnauthenticatedError: if ``actor_id`` is missing or not a valid
                identifier; the prior price is left unchanged (Requirement 3.4).
        """
        listing = parse_uuid(listing_id)
        day = parse_date(date)
        key = (listing, day)
        existing = self._prices.get(key)

        # Requirement 3.5: validate the override value first so an invalid
        # submission never mutates the store (the prior price is retained).
        money_price = self._coerce_override_price(price, currency, existing)
        if not (OVERRIDE_PRICE_MIN <= money_price.amount <= OVERRIDE_PRICE_MAX):
            raise InvalidOverrideError(
                f"override price {money_price.amount} is outside the allowed range "
                f"[{OVERRIDE_PRICE_MIN}, {OVERRIDE_PRICE_MAX}]"
            )

        # Carry the underlying recommendation context where it is compatible, so
        # the override record stays self-describing; otherwise fall back to the
        # override price/zero demand. All monetary fields stay in one currency.
        if recommended_base_price is None:
            if existing is not None and existing.recommended_base_price.currency == money_price.currency:
                recommended_base_price = existing.recommended_base_price
            else:
                recommended_base_price = money_price
        resolved_demand = (
            demand_index
            if demand_index is not None
            else (existing.demand_index if existing is not None else Decimal("0"))
        )

        override = NightlyPrice(
            listing_id=listing,
            date=day,
            final_price=money_price,
            recommended_base_price=recommended_base_price,
            demand_index=resolved_demand,
            source=PriceSource.MANUAL_OVERRIDE,
            applied_rule_ids=(),
        )

        # Requirement 3.4: log actor + timestamp before mutating the store. The
        # audit log rejects a missing/invalid actor (UnauthenticatedError), so an
        # unattributable override never alters the prior price.
        self._audit.record_price_override(
            actor_id,
            listing,
            detail=f"set manual override for {day.isoformat()}",
            metadata={
                "date": day.isoformat(),
                "price": str(money_price.amount),
                "currency": str(money_price.currency),
                "action": "set",
            },
        )

        # Mark the date as overridden (Requirement 3.2) and persist the record.
        self._overrides[key] = override
        override_derivation = _PriceDerivation(
            source=PriceSource.MANUAL_OVERRIDE,
            base_price=recommended_base_price,
            demand_index=resolved_demand,
            low_confidence=False,
            rule_steps=(),
            final_price=money_price,
        )
        self._persist(override, override_derivation)
        return override

    def clear_override(
        self,
        listing_id: "IdLike",
        date: Date,
        *,
        actor_id: "IdLike",
    ) -> bool:
        """Clear a manual override so AUTO pricing resumes (Requirement 3.3).

        Removes the in-effect override marker for the listing/date. After this the
        next :meth:`compute_prices` for the date produces an AUTO
        ``NightlyPrice`` again (it is no longer preserved). The change is recorded
        in the audit trail with actor and timestamp (Requirement 3.4).

        The previously recorded price record is left readable until the next
        computation overwrites it, so reads do not suddenly return ``None``.

        Args:
            listing_id: the listing being priced.
            date: the date whose override should be cleared.
            actor_id: the authenticated user clearing the override; logged for
                auditability. A missing/invalid actor is rejected.

        Returns:
            ``True`` if an override was in effect and has been cleared; ``False``
            if no override was in effect for the date.

        Raises:
            UnauthenticatedError: if ``actor_id`` is missing or not a valid
                identifier; no state is changed.
        """
        listing = parse_uuid(listing_id)
        day = parse_date(date)
        key = (listing, day)

        # Validate the actor and record the clear before mutating state so an
        # unattributable request changes nothing (Requirement 3.4).
        self._audit.record_price_override(
            actor_id,
            listing,
            detail=f"clear manual override for {day.isoformat()}",
            metadata={"date": day.isoformat(), "action": "clear"},
        )

        return self._overrides.pop(key, None) is not None

    def is_override_in_effect(self, listing_id: "IdLike", date: Date) -> bool:
        """Return whether a manual override is currently in effect for the date."""
        return (parse_uuid(listing_id), parse_date(date)) in self._overrides

    def _coerce_override_price(
        self,
        price: "Money | Numeric",
        currency: Optional[CurrencyCode],
        existing: Optional[NightlyPrice],
    ) -> Money:
        """Coerce an override input into :class:`Money`, rejecting bad values.

        Accepts a :class:`Money` as-is, or builds one from a numeric amount using
        the supplied ``currency`` (falling back to the date's existing price's
        currency). A non-numeric amount, an unparseable value, or a missing
        currency is surfaced as :class:`InvalidOverrideError` (Requirement 3.5).
        """
        if isinstance(price, Money):
            return price
        target_currency = currency
        if target_currency is None and existing is not None:
            target_currency = existing.final_price.currency
        if target_currency is None:
            raise InvalidOverrideError(
                "a currency is required to set a manual override when no price "
                "exists yet for the date"
            )
        if not isinstance(target_currency, CurrencyCode):
            raise InvalidOverrideError("override currency must be a CurrencyCode")
        try:
            return Money(price, target_currency)
        except InvalidMoneyError as exc:
            raise InvalidOverrideError(
                f"override price is not a valid monetary amount: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Price explainability (task 9.2: explainPrice)
    # ------------------------------------------------------------------
    def explain_price(self, listing_id: "IdLike", date: Date) -> PriceExplanation:
        """Explain how a listing/date's Final_Price was derived (design ``explainPrice``).

        Returns an ordered :class:`~pricexpert.models.PriceExplanation` for the
        date's persisted ``NightlyPrice``, reconstructed from the derivation trace
        retained at compute/override time -- so no recomputation is needed
        (Requirement 4.1). The trace:

        - starts from the recommended base price (its opening step);
        - includes a low-confidence step when the recommendation was produced with
          degraded inputs (Requirement 4.3);
        - includes one step per applied rule (and the clamp) for an AUTO price, or
          a single override step for a ``MANUAL_OVERRIDE`` date, so the explanation
          reflects the override as the final price;
        - is fully chained -- each step's ``priceBefore`` equals the previous
          step's ``priceAfter`` (Requirement 4.4); and
        - ends on a final step whose ``priceAfter`` equals the date's
          ``Final_Price`` within 0.01 currency units (Requirement 4.2).

        Args:
            listing_id: the listing whose price is being explained.
            date: the date to explain.

        Returns:
            An ordered, chained :class:`~pricexpert.models.PriceExplanation` with at
            least one step.

        Raises:
            NoPriceToExplainError: if the listing/date has no persisted
                ``NightlyPrice`` (no ``Final_Price`` exists); no partial
                explanation is returned (Requirement 4.5).
        """
        listing = parse_uuid(listing_id)
        day = parse_date(date)
        key = (listing, day)

        price = self._prices.get(key)
        if price is None:
            # Requirement 4.5: nothing to explain, and no partial result.
            raise NoPriceToExplainError(
                f"no price exists for listing {listing} on {day.isoformat()}; "
                f"there is no explanation available"
            )

        derivation = self._traces.get(key)
        steps = self._build_explanation_steps(price, derivation)
        return PriceExplanation(listing_id=listing, date=day, steps=tuple(steps))

    def _build_explanation_steps(
        self, price: NightlyPrice, derivation: Optional[_PriceDerivation]
    ) -> List[ExplanationStep]:
        """Build the ordered, chained explanation steps for a persisted price.

        The derivation trace is the primary source; when it is missing (e.g. a
        price stored by a path that did not retain a trace) a minimal but still
        valid chained explanation is produced from the ``NightlyPrice`` itself so
        Requirements 4.2/4.4 always hold.
        """
        final = price.final_price
        base = derivation.base_price if derivation is not None else price.recommended_base_price
        # Keep the opening step in the same currency as the final price; fall back
        # to the final price as the base if a stored base is in another currency.
        if base.currency != final.currency:
            base = price.recommended_base_price
            if base.currency != final.currency:
                base = final

        steps: List[ExplanationStep] = []

        # 1. Opening step: the recommended base price the derivation started from
        #    (Requirement 4.1). priceBefore == priceAfter (no change yet).
        steps.append(
            ExplanationStep(
                description=(
                    f"Recommended base price {base.amount} (Demand_Index "
                    f"{price.demand_index})"
                ),
                price_before=base,
                price_after=base,
            )
        )

        # 2. Low-confidence step when the recommendation was degraded (Req 4.3).
        if derivation is not None and derivation.low_confidence:
            steps.append(
                ExplanationStep(
                    description=(
                        "Recommendation produced with degraded inputs "
                        "(low confidence)"
                    ),
                    price_before=base,
                    price_after=base,
                )
            )

        if price.source is PriceSource.MANUAL_OVERRIDE:
            # A manual override replaces the computed price: the explanation
            # reflects the override as the final price (Requirement 4.2).
            if final != steps[-1].price_after:
                steps.append(
                    ExplanationStep(
                        description=f"Manual override set to {final.amount}",
                        price_before=steps[-1].price_after,
                        price_after=final,
                    )
                )
        elif derivation is not None:
            # 3. One step per applied rule, then the clamp -- already chained and
            #    quantized by the rule engine (Requirements 4.4, 6.10, 6.11).
            for rule_step in derivation.rule_steps:
                steps.append(
                    ExplanationStep(
                        description=rule_step.description,
                        price_before=rule_step.price_before,
                        price_after=rule_step.price_after,
                    )
                )

        # 4. Reconcile to the stored Final_Price when the steps so far do not
        #    already end on it (Requirement 4.2). This is a safety net for the
        #    trace-less fallback path; the normal AUTO/override paths already end
        #    on ``final``.
        if steps[-1].price_after != final:
            steps.append(
                ExplanationStep(
                    description="Final price",
                    price_before=steps[-1].price_after,
                    price_after=final,
                )
            )

        return steps

    @staticmethod
    def _is_low_confidence(recommendation) -> bool:
        """Return whether a base-price recommendation was flagged low confidence.

        Reads the recommendation's ``confidence`` attribute defensively (accepting
        either a :class:`~pricexpert.services.forecasting_service.ConfidenceLevel`
        enum or a plain string) so the engine does not hard-depend on the
        Forecasting Service's concrete type (Requirement 4.3).
        """
        confidence = getattr(recommendation, "confidence", None)
        if confidence is None:
            return False
        name = getattr(confidence, "name", None)
        value = getattr(confidence, "value", confidence)
        return (name is not None and str(name).upper() == "LOW") or str(value).upper() == "LOW"

    # ------------------------------------------------------------------
    # Persisted-price accessors (read seam for later tasks / integration)
    # ------------------------------------------------------------------
    def get_price(self, listing_id: "IdLike", date: Date) -> Optional[NightlyPrice]:
        """Return the latest persisted ``NightlyPrice`` for a listing/date, or ``None``."""
        return self._prices.get((parse_uuid(listing_id), parse_date(date)))

    def get_prices(
        self, listing_id: "IdLike", date_range: Optional[DateRange] = None
    ) -> List[NightlyPrice]:
        """Return persisted ``NightlyPrice`` records for a listing in date order.

        When ``date_range`` is given, only records whose date falls within the
        inclusive range are returned. This is the read path the integration
        price-provider (and ``explainPrice`` in task 9.2) use to fetch computed
        prices without recomputing them.
        """
        listing = parse_uuid(listing_id)
        records = [
            price
            for (stored_listing, _stored_date), price in self._prices.items()
            if stored_listing == listing
        ]
        if date_range is not None:
            records = [p for p in records if date_range.contains(p.date)]
        return sorted(records, key=lambda price: price.date)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_date_range(date_range: DateRange) -> None:
        """Validate the requested range against Requirement 1.7.

        A :class:`~pricexpert.common.DateRange` already guarantees ``end >= start``
        at construction, so the only remaining invalid case is a span outside the
        ``1..365`` policy window, which is rejected here before any computation.
        """
        if not isinstance(date_range, DateRange):
            raise TypeError("date_range must be a DateRange")
        span = date_range.length
        if span < 1 or span > MAX_RANGE_DAYS:
            raise PricingDateRangeError(
                f"date range span {span} is outside the bounds [1, {MAX_RANGE_DAYS}]"
            )

    @staticmethod
    def _validate_event(event: PricingEvent) -> None:
        """Validate an incremental-recomputation event (Requirement 2.3).

        Rejects -- without touching any stored price -- an object that is not a
        :class:`~pricexpert.events.PricingEvent`, an event whose ``affected_range``
        is not a :class:`~pricexpert.common.DateRange` spanning ``1..365`` dates,
        or an event whose ``listing_id`` is not a usable identifier. The offending
        event is attached to the raised :class:`MalformedEventError` so the caller
        can identify exactly what was rejected.
        """
        if not isinstance(event, PricingEvent):
            raise MalformedEventError(
                "recomputation event rejected: expected a PricingEvent, got "
                f"{type(event).__name__}",
                event=event,
            )
        affected = getattr(event, "affected_range", None)
        if not isinstance(affected, DateRange):
            raise MalformedEventError(
                "recomputation event rejected: affected_range must be a DateRange",
                event=event,
            )
        span = affected.length
        if span < 1 or span > MAX_RANGE_DAYS:
            raise MalformedEventError(
                f"recomputation event rejected: affected range span {span} is "
                f"outside the bounds [1, {MAX_RANGE_DAYS}]",
                event=event,
            )
        try:
            parse_uuid(event.listing_id)
        except Exception as exc:  # noqa: BLE001 - any parse failure is malformed
            raise MalformedEventError(
                f"recomputation event rejected: invalid listing id: {exc}",
                event=event,
            ) from exc

    def _resolve_rule_set(self, listing: UUID) -> ResolvedRuleSet:
        """Resolve the listing's active rule set, enforcing Requirement 1.8.

        Raises :class:`RuleSetUnavailableError` when no rules service is wired,
        when the listing has no active rule set, or when the resolved rule set has
        ``minPrice > maxPrice``.
        """
        if self._rules_service is None:
            raise RuleSetUnavailableError(
                "no rules service is configured to resolve the active rule set"
            )
        try:
            resolved = self._rules_service.get_resolved_active_rule_set(listing)
        except RuleSetNotFoundError as exc:
            raise RuleSetUnavailableError(
                f"no active rule set for listing {listing}"
            ) from exc

        rule_set = resolved.rule_set
        if rule_set.min_price > rule_set.max_price:
            raise RuleSetUnavailableError(
                f"active rule set for listing {listing} has minPrice greater than "
                f"maxPrice"
            )
        return resolved

    def _resolve_demand(self, listing: UUID, date_range: DateRange):
        """Fetch per-date base-price recommendations, enforcing Requirement 1.9.

        Any failure to obtain the demand input -- no forecasting service wired, the
        service raising, or an empty result -- is surfaced as
        :class:`DemandUnavailableError` so no AUTO price is produced.
        """
        if self._forecasting_service is None:
            raise DemandUnavailableError(
                "no forecasting service is configured to provide demand input"
            )
        try:
            recommendations = self._forecasting_service.recommend_base_price(
                listing, date_range
            )
        except DemandUnavailableError:
            raise
        except Exception as exc:
            raise DemandUnavailableError(
                f"demand input is unavailable for listing {listing}: {exc}"
            ) from exc
        if not recommendations:
            raise DemandUnavailableError(
                f"demand input is unavailable for listing {listing}"
            )
        return recommendations

    @staticmethod
    def _days_to_arrival(date: Date, today: Date) -> Optional[int]:
        """Return whole days from ``today`` to ``date``, or ``None`` if in the past."""
        delta = (date - today).days
        return delta if delta >= 0 else None

    def _persist(
        self,
        price: NightlyPrice,
        derivation: Optional[_PriceDerivation] = None,
        *,
        latest_wins: bool = False,
    ) -> NightlyPrice:
        """Store a computed ``NightlyPrice`` keyed by ``(listing, date)``.

        This is the write seam the engine's entry points share: task 9.1
        preserves an in-effect ``MANUAL_OVERRIDE`` rather than overwriting it, and
        task 10.1 adds *latest-wins* retention for incremental recomputation.

        When an AUTO price is persisted for a date that currently has an in-effect
        manual override, the override is preserved unchanged (Requirement 3.2) and
        returned as the effective record; the discarded AUTO price is not stored.
        A ``MANUAL_OVERRIDE`` price (or an AUTO price for a non-overridden date) is
        stored and returned as the effective record.

        When ``latest_wins`` is set (incremental recomputation), an existing record
        for the date is only replaced if the incoming ``price`` has a later
        ``computedAt`` -- or, on an exact ``computedAt`` tie, wins the deterministic
        tie-break -- so the record with the latest ``computedAt`` is retained and
        repeated evaluations converge on the same result (Requirements 2.5, 2.6).
        The default (``latest_wins`` false) preserves :meth:`compute_prices`'s
        last-write-wins behavior.

        ``derivation`` (when supplied) is the explanation trace for ``price`` and is
        stored in lockstep so :meth:`explain_price` stays consistent with the
        effective record: when the override is preserved (or a newer existing
        record is kept) the incoming derivation is discarded too, and when a price
        is stored without a derivation any stale trace for the key is dropped so a
        later explanation never mixes old steps with a new price.

        Returns:
            The :class:`~pricexpert.models.NightlyPrice` that is effective for the
            date after the write -- the preserved override, the retained existing
            record, or the freshly stored price.
        """
        key = (price.listing_id, price.date)
        if price.source is PriceSource.AUTO and key in self._overrides:
            # Requirement 3.2: an in-effect override is preserved across AUTO
            # recomputation; the override (and its trace) remain effective.
            return self._overrides[key]
        if latest_wins:
            existing = self._prices.get(key)
            if existing is not None and not self._supersedes(price, existing):
                # The existing record has the latest computedAt (or wins the
                # deterministic tie-break): retain it unchanged (Req 2.5, 2.6).
                return existing
        self._prices[key] = price
        if derivation is not None:
            self._traces[key] = derivation
        else:
            self._traces.pop(key, None)
        return price

    @staticmethod
    def _tie_break_key(price: NightlyPrice) -> Tuple:
        """A deterministic, order-independent ranking key for tie-breaking (Req 2.6).

        Used only to choose between two records with an identical ``computedAt``.
        The key is built from stable, comparable fields so that, given the same
        pair of candidates, the same record is always selected regardless of the
        order in which they are observed.
        """
        return (
            price.final_price.amount,
            price.source.value,
            tuple(str(rid) for rid in price.applied_rule_ids),
        )

    @classmethod
    def _supersedes(cls, new: NightlyPrice, existing: NightlyPrice) -> bool:
        """Return whether ``new`` should replace ``existing`` under latest-wins.

        ``new`` wins when it has a strictly later ``computedAt`` (Requirement 2.5).
        On an exact ``computedAt`` tie, the record with the greater
        :meth:`_tie_break_key` is retained (Requirement 2.6); equal keys mean the
        records are equivalent, so the existing one is kept (idempotent).
        """
        if new.computed_at > existing.computed_at:
            return True
        if new.computed_at < existing.computed_at:
            return False
        return cls._tie_break_key(new) > cls._tie_break_key(existing)

    def _publish_prices_computed(
        self, listing: UUID, date_range: DateRange, count: int
    ) -> None:
        """Publish a ``PricesComputed`` event when a bus is configured (Requirement 1.6)."""
        if self._event_bus is None:
            return
        self._event_bus.publish(
            PricesComputed(
                listing_id=listing,
                affected_range=date_range,
                price_count=count,
            )
        )


__all__ = [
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
    "STEP_SEASONAL",
    "STEP_WEEKEND",
    "STEP_LENGTH_OF_STAY",
    "STEP_LAST_MINUTE",
    "STEP_ORPHAN_GAP",
    "STEP_CLAMP",
]
