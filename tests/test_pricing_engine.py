"""Unit tests for the deterministic rule-application engine (task 8.1).

These tests exercise the pure rule-application core in
:mod:`pricexpert.services.pricing_engine`:

- multiplicative application in the fixed order seasonal -> weekend ->
  length-of-stay -> last-minute -> orphan-gap (Requirement 6.10);
- per-rule applicability (Requirements 6.6-6.9);
- final clamping to ``[minPrice, maxPrice]`` (Requirement 6.11);
- single-currency operation, rejecting a mismatched base price (Requirements
  13.2, 13.3); and
- determinism of repeated identical computations (Requirements 1.3, 1.4).
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from pricexpert.common import CurrencyCode, CurrencyMismatchError, Money, new_uuid
from pricexpert.models import GapRule, LeadTimeRule, LosRule, RuleSet, SeasonalRule
from pricexpert.services.pricing_engine import (
    STEP_CLAMP,
    STEP_LAST_MINUTE,
    STEP_LENGTH_OF_STAY,
    STEP_ORPHAN_GAP,
    STEP_SEASONAL,
    STEP_WEEKEND,
    NightContext,
    PricingEngine,
    apply_rules,
    select_last_minute_rule,
    select_length_of_stay_rule,
    select_orphan_gap_rule,
)
from pricexpert.services.rules_service import ResolvedRuleSet

USD = CurrencyCode("USD")
EUR = CurrencyCode("EUR")

# A Saturday (weekday() == 5) and a Wednesday (weekday() == 2) for weekend tests.
SATURDAY = dt.date(2025, 6, 7)
WEDNESDAY = dt.date(2025, 6, 4)


def money(amount: str, currency: CurrencyCode = USD) -> Money:
    return Money(amount, currency)


def make_rule_set(
    *,
    min_amount: str = "10",
    max_amount: str = "100000",
    weekend_pct: str = "0",
    seasonal=(),
    last_minute=(),
    orphan_gap=(),
    length_of_stay=(),
) -> RuleSet:
    return RuleSet(
        listing_id=new_uuid(),
        min_price=money(min_amount),
        max_price=money(max_amount),
        weekend_adjustment_pct=Decimal(weekend_pct),
        seasonal_adjustments=tuple(seasonal),
        last_minute_discounts=tuple(last_minute),
        orphan_gap_rules=tuple(orphan_gap),
        length_of_stay_rules=tuple(length_of_stay),
    )


def resolved(rule_set: RuleSet) -> ResolvedRuleSet:
    return ResolvedRuleSet(rule_set)


class TestNoRules:
    def test_no_rules_returns_base_price(self) -> None:
        rs = make_rule_set()
        result = apply_rules(money("200"), resolved(rs), NightContext(date=WEDNESDAY))
        assert result.final_price == money("200")
        assert result.steps == ()
        assert result.applied_rule_ids == ()
        assert result.changed is False


class TestSeasonal:
    def test_seasonal_adjustment_applied(self) -> None:
        rs = make_rule_set(
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("20"),
                ),
            )
        )
        result = apply_rules(money("100"), resolved(rs), NightContext(date=WEDNESDAY))
        # +20% -> 120.00
        assert result.final_price == money("120")
        assert [s.kind for s in result.steps] == [STEP_SEASONAL]
        assert result.applied_rule_ids == (rs.id,)

    def test_seasonal_last_defined_wins_on_overlap(self) -> None:
        first = SeasonalRule(
            start_date=dt.date(2025, 6, 1),
            end_date=dt.date(2025, 6, 30),
            adjustment_pct=Decimal("10"),
        )
        second = SeasonalRule(
            start_date=dt.date(2025, 6, 1),
            end_date=dt.date(2025, 6, 30),
            adjustment_pct=Decimal("50"),
        )
        rs = make_rule_set(seasonal=(first, second))
        result = apply_rules(money("100"), resolved(rs), NightContext(date=WEDNESDAY))
        # Later-defined +50% wins -> 150.00
        assert result.final_price == money("150")


class TestWeekend:
    def test_weekend_applied_on_weekend_night(self) -> None:
        rs = make_rule_set(weekend_pct="15")
        result = apply_rules(money("100"), resolved(rs), NightContext(date=SATURDAY))
        assert result.final_price == money("115")
        assert [s.kind for s in result.steps] == [STEP_WEEKEND]

    def test_weekend_not_applied_on_weekday(self) -> None:
        rs = make_rule_set(weekend_pct="15")
        result = apply_rules(money("100"), resolved(rs), NightContext(date=WEDNESDAY))
        assert result.final_price == money("100")
        assert result.steps == ()

    def test_zero_weekend_pct_is_not_applied(self) -> None:
        rs = make_rule_set(weekend_pct="0")
        result = apply_rules(money("100"), resolved(rs), NightContext(date=SATURDAY))
        assert result.steps == ()
        assert result.final_price == money("100")


class TestDiscounts:
    def test_length_of_stay_discount(self) -> None:
        rs = make_rule_set(
            length_of_stay=(LosRule(min_nights=7, discount_pct=Decimal("10")),)
        )
        ctx = NightContext(date=WEDNESDAY, stay_length_nights=7)
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert result.final_price == money("90")
        assert [s.kind for s in result.steps] == [STEP_LENGTH_OF_STAY]

    def test_length_of_stay_not_applied_below_min_nights(self) -> None:
        rs = make_rule_set(
            length_of_stay=(LosRule(min_nights=7, discount_pct=Decimal("10")),)
        )
        ctx = NightContext(date=WEDNESDAY, stay_length_nights=3)
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert result.final_price == money("100")
        assert result.steps == ()

    def test_last_minute_discount_within_window(self) -> None:
        rs = make_rule_set(
            last_minute=(LeadTimeRule(within_days=7, discount_pct=Decimal("20")),)
        )
        ctx = NightContext(date=WEDNESDAY, days_to_arrival=3)
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert result.final_price == money("80")
        assert [s.kind for s in result.steps] == [STEP_LAST_MINUTE]

    def test_last_minute_not_applied_outside_window(self) -> None:
        rs = make_rule_set(
            last_minute=(LeadTimeRule(within_days=7, discount_pct=Decimal("20")),)
        )
        ctx = NightContext(date=WEDNESDAY, days_to_arrival=30)
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert result.final_price == money("100")

    def test_orphan_gap_discount_applied(self) -> None:
        rs = make_rule_set(
            orphan_gap=(GapRule(max_gap_nights=2, discount_pct=Decimal("25")),)
        )
        ctx = NightContext(date=WEDNESDAY, gap_length_nights=1)
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert result.final_price == money("75")
        assert [s.kind for s in result.steps] == [STEP_ORPHAN_GAP]

    def test_orphan_gap_not_applied_for_long_gap(self) -> None:
        rs = make_rule_set(
            orphan_gap=(GapRule(max_gap_nights=2, discount_pct=Decimal("25")),)
        )
        ctx = NightContext(date=WEDNESDAY, gap_length_nights=5)
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert result.final_price == money("100")


class TestOrderingAndComposition:
    def test_all_rules_applied_in_fixed_order(self) -> None:
        rs = make_rule_set(
            weekend_pct="10",
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("20"),
                ),
            ),
            length_of_stay=(LosRule(min_nights=3, discount_pct=Decimal("10")),),
            last_minute=(LeadTimeRule(within_days=10, discount_pct=Decimal("5")),),
            orphan_gap=(GapRule(max_gap_nights=2, discount_pct=Decimal("50")),),
        )
        ctx = NightContext(
            date=SATURDAY,
            days_to_arrival=2,
            gap_length_nights=1,
            stay_length_nights=4,
        )
        result = apply_rules(money("100"), resolved(rs), ctx)
        assert [s.kind for s in result.steps] == [
            STEP_SEASONAL,
            STEP_WEEKEND,
            STEP_LENGTH_OF_STAY,
            STEP_LAST_MINUTE,
            STEP_ORPHAN_GAP,
        ]
        # 100 * 1.20 * 1.10 * 0.90 * 0.95 * 0.50 = 56.43 (each step quantized to cents)
        assert result.final_price == money("56.43")

    def test_steps_are_chained(self) -> None:
        rs = make_rule_set(
            weekend_pct="10",
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("20"),
                ),
            ),
        )
        result = apply_rules(money("100"), resolved(rs), NightContext(date=SATURDAY))
        for prev, current in zip(result.steps, result.steps[1:]):
            assert current.price_before == prev.price_after
        assert result.steps[-1].price_after == result.final_price


class TestClamping:
    def test_clamps_above_max(self) -> None:
        rs = make_rule_set(
            min_amount="50",
            max_amount="120",
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("100"),
                ),
            ),
        )
        result = apply_rules(money("100"), resolved(rs), NightContext(date=WEDNESDAY))
        # 100 -> 200, clamped down to max 120.
        assert result.pre_clamp_price == money("200")
        assert result.final_price == money("120")
        assert result.steps[-1].kind == STEP_CLAMP

    def test_clamps_below_min(self) -> None:
        rs = make_rule_set(
            min_amount="80",
            max_amount="500",
            last_minute=(LeadTimeRule(within_days=5, discount_pct=Decimal("90")),),
        )
        ctx = NightContext(date=WEDNESDAY, days_to_arrival=1)
        result = apply_rules(money("100"), resolved(rs), ctx)
        # 100 -> 10, clamped up to min 80.
        assert result.pre_clamp_price == money("10")
        assert result.final_price == money("80")
        assert result.steps[-1].kind == STEP_CLAMP

    def test_no_clamp_step_when_within_bounds(self) -> None:
        rs = make_rule_set(min_amount="10", max_amount="1000", weekend_pct="10")
        result = apply_rules(money("100"), resolved(rs), NightContext(date=SATURDAY))
        assert all(s.kind != STEP_CLAMP for s in result.steps)
        assert result.final_price == money("110")


class TestCurrencyConsistency:
    def test_mismatched_base_currency_is_rejected(self) -> None:
        rs = make_rule_set()  # USD rule set
        with pytest.raises(CurrencyMismatchError):
            apply_rules(money("100", EUR), resolved(rs), NightContext(date=WEDNESDAY))

    def test_result_stays_in_listing_currency(self) -> None:
        rs = RuleSet(
            listing_id=new_uuid(),
            min_price=Money("10", EUR),
            max_price=Money("1000", EUR),
            weekend_adjustment_pct=Decimal("10"),
        )
        result = apply_rules(Money("100", EUR), resolved(rs), NightContext(date=SATURDAY))
        assert result.final_price.currency == EUR


class TestDeterminism:
    def test_repeated_computation_is_identical(self) -> None:
        rs = make_rule_set(
            weekend_pct="10",
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("20"),
                ),
            ),
            last_minute=(LeadTimeRule(within_days=10, discount_pct=Decimal("5")),),
        )
        ctx = NightContext(date=SATURDAY, days_to_arrival=2)
        first = apply_rules(money("137.50"), resolved(rs), ctx)
        for _ in range(5):
            again = apply_rules(money("137.50"), resolved(rs), ctx)
            assert again.final_price == first.final_price
            assert [s.kind for s in again.steps] == [s.kind for s in first.steps]


class TestSelectionPolicies:
    def test_los_selects_largest_qualifying_min_nights(self) -> None:
        rules = (
            LosRule(min_nights=3, discount_pct=Decimal("5")),
            LosRule(min_nights=7, discount_pct=Decimal("15")),
        )
        chosen = select_length_of_stay_rule(rules, 10)
        assert chosen.min_nights == 7

    def test_last_minute_selects_tightest_window(self) -> None:
        rules = (
            LeadTimeRule(within_days=14, discount_pct=Decimal("5")),
            LeadTimeRule(within_days=3, discount_pct=Decimal("20")),
        )
        chosen = select_last_minute_rule(rules, 2)
        assert chosen.within_days == 3

    def test_orphan_gap_selects_tightest_gap(self) -> None:
        rules = (
            GapRule(max_gap_nights=5, discount_pct=Decimal("10")),
            GapRule(max_gap_nights=2, discount_pct=Decimal("30")),
        )
        chosen = select_orphan_gap_rule(rules, 1)
        assert chosen.max_gap_nights == 2


class TestEngineMethod:
    def test_engine_delegates_to_apply_rules(self) -> None:
        engine = PricingEngine()
        rs = make_rule_set(weekend_pct="10")
        result = engine.apply_rules(money("100"), resolved(rs), NightContext(date=SATURDAY))
        assert result.final_price == money("110")

    def test_engine_weekend_days_override(self) -> None:
        # Treat Wednesday (weekday 2) as a weekend night for this engine.
        engine = PricingEngine(weekend_days=frozenset({2}))
        rs = make_rule_set(weekend_pct="10")
        result = engine.apply_rules(money("100"), resolved(rs), NightContext(date=WEDNESDAY))
        assert result.final_price == money("110")



# ---------------------------------------------------------------------------
# computePrices orchestration (task 8.2)
# ---------------------------------------------------------------------------
from pricexpert.common import DateRange, PriceSource
from pricexpert.events import EventBus, PricesComputed
from pricexpert.services.forecasting_service import ConfidenceLevel, PriceRecommendation
from pricexpert.services.pricing_engine import (
    DemandUnavailableError,
    PricingDateRangeError,
    RuleSetUnavailableError,
)
from pricexpert.services.rules_service import RuleSetNotFoundError

# A Monday start with four following weekdays keeps the basic cases free of the
# weekend adjustment unless a test opts into it.
MONDAY = dt.date(2025, 6, 2)
FRIDAY = dt.date(2025, 6, 6)


class _FakeRules:
    """Minimal stand-in for RulesService.get_resolved_active_rule_set."""

    def __init__(self, resolved=None, *, raise_not_found=False):
        self._resolved = resolved
        self._raise_not_found = raise_not_found

    def get_resolved_active_rule_set(self, listing_id):
        if self._raise_not_found:
            raise RuleSetNotFoundError(f"no active rule set for {listing_id}")
        return self._resolved


class _FakeForecast:
    """Minimal stand-in for ForecastingService.recommend_base_price."""

    def __init__(self, recommendations=None, *, exc=None):
        self._recommendations = recommendations
        self._exc = exc

    def recommend_base_price(self, listing_id, date_range):
        if self._exc is not None:
            raise self._exc
        return self._recommendations


def make_recs(listing_id, date_range, *, amount="100", demand="0.50"):
    return [
        PriceRecommendation(
            listing_id=listing_id,
            date=d,
            demand_index=Decimal(demand),
            recommended_base_price=money(amount),
            confidence=ConfidenceLevel.HIGH,
        )
        for d in date_range.dates()
    ]


def make_engine(rule_set, recommendations, *, event_bus=None, exc=None, listing=None):
    rules = _FakeRules(resolved(rule_set))
    forecast = _FakeForecast(recommendations, exc=exc)
    return PricingEngine(
        rules_service=rules,
        forecasting_service=forecast,
        event_bus=event_bus,
        clock=lambda: MONDAY,
    )


class TestComputePrices:
    def test_produces_exactly_one_auto_price_per_date(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)  # 5 weekday dates
        rs = make_rule_set()
        recs = make_recs(listing, rng, amount="120", demand="0.40")
        engine = make_engine(rs, recs)

        prices = engine.compute_prices(listing, rng)

        assert len(prices) == 5
        assert [p.date for p in prices] == list(rng.dates())
        assert all(p.source is PriceSource.AUTO for p in prices)
        assert all(p.listing_id == listing for p in prices)
        # No rules apply on weekdays here, so final == recommended base.
        assert all(p.final_price == money("120") for p in prices)

    def test_records_base_demand_and_applied_rule_ids(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set(weekend_pct="10")  # weekday Monday: weekend rule not applied
        recs = make_recs(listing, rng, amount="100", demand="0.66")
        engine = make_engine(rs, recs)

        [price] = engine.compute_prices(listing, rng)

        assert price.recommended_base_price == money("100")
        assert price.demand_index == Decimal("0.66")
        # Nothing applied on a weekday with only a weekend rule.
        assert price.applied_rule_ids == ()

    def test_applied_rule_ids_recorded_when_a_rule_applies(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=SATURDAY, end=SATURDAY)  # a weekend night
        rs = make_rule_set(weekend_pct="10")
        recs = make_recs(listing, rng, amount="100")
        # Saturday is after the Monday clock, so the range is valid.
        engine = make_engine(rs, recs)

        [price] = engine.compute_prices(listing, rng)

        assert price.final_price == money("110")
        assert price.applied_rule_ids == (rs.id,)

    def test_final_price_clamped_within_bounds(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set(min_amount="50", max_amount="120")
        recs = make_recs(listing, rng, amount="500")  # above max
        engine = make_engine(rs, recs)

        [price] = engine.compute_prices(listing, rng)

        assert price.source is PriceSource.AUTO
        assert price.final_price == money("120")
        assert rs.min_price <= price.final_price <= rs.max_price

    def test_publishes_prices_computed_event(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        recs = make_recs(listing, rng)
        bus = EventBus()
        received = []
        bus.subscribe(PricesComputed, received.append)
        engine = make_engine(rs, recs, event_bus=bus)

        engine.compute_prices(listing, rng)

        assert len(received) == 1
        event = received[0]
        assert event.listing_id == listing
        assert event.affected_range == rng
        assert event.price_count == 5

    def test_persists_prices_for_later_reads(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        recs = make_recs(listing, rng, amount="100")
        engine = make_engine(rs, recs)

        engine.compute_prices(listing, rng)

        stored = engine.get_prices(listing)
        assert len(stored) == 5
        assert engine.get_price(listing, MONDAY).final_price == money("100")
        # Range-scoped read returns only matching dates.
        scoped = engine.get_prices(listing, DateRange(start=MONDAY, end=MONDAY))
        assert [p.date for p in scoped] == [MONDAY]

    def test_rejects_range_exceeding_365_days(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY + dt.timedelta(days=365))  # span 366
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))

        with pytest.raises(PricingDateRangeError):
            engine.compute_prices(listing, rng)
        assert engine.get_prices(listing) == []

    def test_rejects_missing_active_rule_set(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        engine = PricingEngine(
            rules_service=_FakeRules(raise_not_found=True),
            forecasting_service=_FakeForecast(make_recs(listing, rng)),
            clock=lambda: MONDAY,
        )

        with pytest.raises(RuleSetUnavailableError):
            engine.compute_prices(listing, rng)
        assert engine.get_prices(listing) == []

    def test_rejects_when_demand_input_empty(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        engine = make_engine(rs, [])  # no recommendations

        with pytest.raises(DemandUnavailableError):
            engine.compute_prices(listing, rng)
        assert engine.get_prices(listing) == []

    def test_rejects_when_forecasting_raises(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        engine = make_engine(rs, None, exc=RuntimeError("forecast model offline"))

        with pytest.raises(DemandUnavailableError):
            engine.compute_prices(listing, rng)

    def test_is_deterministic_for_identical_inputs(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set(weekend_pct="10")
        recs = make_recs(listing, rng, amount="137.50", demand="0.55")

        first = make_engine(rs, recs).compute_prices(listing, rng)
        second = make_engine(rs, recs).compute_prices(listing, rng)

        assert [p.final_price for p in first] == [p.final_price for p in second]
        assert [p.applied_rule_ids for p in first] == [p.applied_rule_ids for p in second]



# ---------------------------------------------------------------------------
# Manual override handling (task 9.1)
# ---------------------------------------------------------------------------
from pricexpert.services.pricing_engine import (
    OVERRIDE_PRICE_MAX,
    OVERRIDE_PRICE_MIN,
    InvalidOverrideError,
)
from pricexpert.services.authorization import (
    AuditChangeType,
    AuditLog,
    UnauthenticatedError,
)


class TestManualOverride:
    def test_set_override_records_manual_override_price(self) -> None:
        # Requirement 3.1: a valid override is recorded with source MANUAL_OVERRIDE.
        listing = new_uuid()
        actor = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))

        record = engine.set_override(listing, MONDAY, money("250"), actor_id=actor)

        assert record.source is PriceSource.MANUAL_OVERRIDE
        assert record.final_price == money("250")
        stored = engine.get_price(listing, MONDAY)
        assert stored is record
        assert engine.is_override_in_effect(listing, MONDAY) is True

    def test_set_override_accepts_numeric_with_currency(self) -> None:
        listing = new_uuid()
        actor = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))

        record = engine.set_override(listing, MONDAY, "199.95", actor_id=actor, currency=USD)
        assert record.final_price == money("199.95")

    def test_override_preserved_across_recomputation(self) -> None:
        # Requirement 3.2: an in-effect override is preserved during AUTO recompute.
        listing = new_uuid()
        actor = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        recs = make_recs(listing, rng, amount="120")
        engine = make_engine(rs, recs)

        engine.compute_prices(listing, rng)
        engine.set_override(listing, MONDAY, money("999"), actor_id=actor)

        recomputed = engine.compute_prices(listing, rng)

        # The overridden date keeps the manual price; other dates recompute AUTO.
        monday_price = engine.get_price(listing, MONDAY)
        assert monday_price.source is PriceSource.MANUAL_OVERRIDE
        assert monday_price.final_price == money("999")
        # compute_prices returns the preserved override for the overridden date.
        assert recomputed[0].source is PriceSource.MANUAL_OVERRIDE
        assert recomputed[0].final_price == money("999")
        assert all(p.source is PriceSource.AUTO for p in recomputed[1:])

    def test_clear_override_resumes_auto(self) -> None:
        # Requirement 3.3: clearing the override resumes AUTO on next computation.
        listing = new_uuid()
        actor = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        recs = make_recs(listing, rng, amount="120")
        engine = make_engine(rs, recs)

        engine.set_override(listing, MONDAY, money("999"), actor_id=actor)
        assert engine.clear_override(listing, MONDAY, actor_id=actor) is True
        assert engine.is_override_in_effect(listing, MONDAY) is False

        recomputed = engine.compute_prices(listing, rng)
        monday_price = engine.get_price(listing, MONDAY)
        assert monday_price.source is PriceSource.AUTO
        assert monday_price.final_price == money("120")
        assert recomputed[0].source is PriceSource.AUTO

    def test_clear_override_when_none_in_effect_returns_false(self) -> None:
        listing = new_uuid()
        actor = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))
        assert engine.clear_override(listing, MONDAY, actor_id=actor) is False

    def test_override_change_is_audited_with_actor_and_timestamp(self) -> None:
        # Requirement 3.4: record/change of an override logs actor + timestamp.
        listing = new_uuid()
        actor = new_uuid()
        audit = AuditLog()
        rules = _FakeRules(resolved(make_rule_set()))
        forecast = _FakeForecast(make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))
        engine = PricingEngine(
            rules_service=rules,
            forecasting_service=forecast,
            clock=lambda: MONDAY,
            audit_log=audit,
        )

        engine.set_override(listing, MONDAY, money("250"), actor_id=actor)
        engine.clear_override(listing, MONDAY, actor_id=actor)

        entries = audit.entries(change_type=AuditChangeType.PRICE_OVERRIDE)
        assert len(entries) == 2
        for entry in entries:
            assert entry.actor_id == actor
            assert entry.resource_id == listing
            assert entry.timestamp is not None
        assert entries[0].metadata["action"] == "set"
        assert entries[1].metadata["action"] == "clear"

    def test_rejects_override_below_minimum_and_retains_prior_price(self) -> None:
        # Requirement 3.5: out-of-range override is rejected, prior price retained.
        listing = new_uuid()
        actor = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="120"))
        engine.compute_prices(listing, rng)

        with pytest.raises(InvalidOverrideError):
            engine.set_override(listing, MONDAY, money("0.00"), actor_id=actor)

        # Prior AUTO price is unchanged and no override is in effect.
        retained = engine.get_price(listing, MONDAY)
        assert retained.source is PriceSource.AUTO
        assert retained.final_price == money("120")
        assert engine.is_override_in_effect(listing, MONDAY) is False

    def test_rejects_override_above_maximum(self) -> None:
        listing = new_uuid()
        actor = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))
        with pytest.raises(InvalidOverrideError):
            engine.set_override(listing, MONDAY, money("1000000.00"), actor_id=actor)

    def test_rejects_non_numeric_override(self) -> None:
        listing = new_uuid()
        actor = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))
        with pytest.raises(InvalidOverrideError):
            engine.set_override(listing, MONDAY, "not-a-number", actor_id=actor, currency=USD)

    def test_boundary_override_values_are_accepted(self) -> None:
        listing = new_uuid()
        actor = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))

        low = engine.set_override(listing, MONDAY, Money(OVERRIDE_PRICE_MIN, USD), actor_id=actor)
        assert low.final_price.amount == OVERRIDE_PRICE_MIN
        high = engine.set_override(listing, MONDAY, Money(OVERRIDE_PRICE_MAX, USD), actor_id=actor)
        assert high.final_price.amount == OVERRIDE_PRICE_MAX

    def test_unauthenticated_actor_is_rejected_without_state_change(self) -> None:
        # Requirement 3.4: an override must be attributable; a missing actor is
        # rejected and leaves state unchanged.
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="120"))
        engine.compute_prices(listing, rng)

        with pytest.raises(UnauthenticatedError):
            engine.set_override(listing, MONDAY, money("250"), actor_id=None)

        retained = engine.get_price(listing, MONDAY)
        assert retained.source is PriceSource.AUTO
        assert retained.final_price == money("120")
        assert engine.is_override_in_effect(listing, MONDAY) is False



# ---------------------------------------------------------------------------
# Price explainability (task 9.2: explainPrice)
# ---------------------------------------------------------------------------
from pricexpert.services.pricing_engine import NoPriceToExplainError


def low_conf_recs(listing_id, date_range, *, amount="100", demand="0.50"):
    """Recommendations flagged LOW confidence (degraded inputs, Req 4.3)."""
    return [
        PriceRecommendation(
            listing_id=listing_id,
            date=d,
            demand_index=Decimal(demand),
            recommended_base_price=money(amount),
            confidence=ConfidenceLevel.LOW,
        )
        for d in date_range.dates()
    ]


class TestExplainPrice:
    def test_explanation_has_at_least_one_step_and_matches_final_price(self) -> None:
        # Requirements 4.1, 4.2: ordered trace with >= 1 step ending on Final_Price.
        listing = new_uuid()
        rng = DateRange(start=SATURDAY, end=SATURDAY)  # weekend night
        rs = make_rule_set(weekend_pct="10")
        engine = make_engine(rs, make_recs(listing, rng, amount="100"))
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, SATURDAY)

        assert len(explanation.steps) >= 1
        # Final step priceAfter equals the stored Final_Price within 0.01.
        final_price = engine.get_price(listing, SATURDAY).final_price
        assert explanation.final_price == final_price
        diff = abs(explanation.final_price.amount - final_price.amount)
        assert diff <= Decimal("0.01")

    def test_explanation_starts_from_recommended_base_price(self) -> None:
        # Requirement 4.1: the opening step reflects the recommended base price.
        listing = new_uuid()
        rng = DateRange(start=SATURDAY, end=SATURDAY)
        rs = make_rule_set(weekend_pct="10")
        engine = make_engine(rs, make_recs(listing, rng, amount="100"))
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, SATURDAY)

        assert explanation.steps[0].price_before == money("100")
        assert explanation.steps[0].price_after == money("100")

    def test_explanation_steps_are_chained(self) -> None:
        # Requirement 4.4: each step's priceBefore equals the prior priceAfter.
        listing = new_uuid()
        rng = DateRange(start=SATURDAY, end=SATURDAY)
        rs = make_rule_set(
            weekend_pct="10",
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("20"),
                ),
            ),
        )
        engine = make_engine(rs, make_recs(listing, rng, amount="100"))
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, SATURDAY)

        assert explanation.is_chained()
        for prev, current in zip(explanation.steps, explanation.steps[1:]):
            assert current.price_before == prev.price_after

    def test_explanation_includes_a_step_per_applied_rule_and_clamp(self) -> None:
        # Requirements 4.1/4.4: an explanation reflects each applied rule + clamp.
        listing = new_uuid()
        rng = DateRange(start=SATURDAY, end=SATURDAY)
        # Seasonal +100% pushes above max so a clamp step is also produced.
        rs = make_rule_set(
            min_amount="10",
            max_amount="150",
            weekend_pct="10",
            seasonal=(
                SeasonalRule(
                    start_date=dt.date(2025, 6, 1),
                    end_date=dt.date(2025, 6, 30),
                    adjustment_pct=Decimal("100"),
                ),
            ),
        )
        engine = make_engine(rs, make_recs(listing, rng, amount="100"))
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, SATURDAY)

        descriptions = " ".join(s.description.lower() for s in explanation.steps)
        assert "seasonal" in descriptions
        assert "weekend" in descriptions
        assert "clamp" in descriptions
        # Ends on the clamped Final_Price (max 150).
        assert explanation.final_price == money("150")

    def test_low_confidence_step_included_when_recommendation_is_low(self) -> None:
        # Requirement 4.3: a degraded recommendation adds a low-confidence step.
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        rules = _FakeRules(resolved(rs))
        forecast = _FakeForecast(low_conf_recs(listing, rng, amount="100"))
        engine = PricingEngine(
            rules_service=rules,
            forecasting_service=forecast,
            clock=lambda: MONDAY,
        )
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, MONDAY)

        assert any("low confidence" in s.description.lower() for s in explanation.steps)

    def test_no_low_confidence_step_for_high_confidence(self) -> None:
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="100"))
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, MONDAY)

        assert not any("low confidence" in s.description.lower() for s in explanation.steps)

    def test_explanation_for_manual_override_reflects_override_as_final(self) -> None:
        # A MANUAL_OVERRIDE date is explained with the override as the final price.
        listing = new_uuid()
        actor = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="120"))
        engine.compute_prices(listing, rng)
        engine.set_override(listing, MONDAY, money("450"), actor_id=actor)

        explanation = engine.explain_price(listing, MONDAY)

        assert explanation.is_chained()
        assert explanation.final_price == money("450")
        assert any("override" in s.description.lower() for s in explanation.steps)

    def test_explanation_after_override_preserved_during_recompute(self) -> None:
        # The preserved override (Req 3.2) is still explained as the override.
        listing = new_uuid()
        actor = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="120"))
        engine.compute_prices(listing, rng)
        engine.set_override(listing, MONDAY, money("999"), actor_id=actor)
        engine.compute_prices(listing, rng)  # AUTO recompute must not clobber it

        explanation = engine.explain_price(listing, MONDAY)
        assert explanation.final_price == money("999")
        assert any("override" in s.description.lower() for s in explanation.steps)

    def test_explanation_resumes_auto_after_clear_and_recompute(self) -> None:
        listing = new_uuid()
        actor = new_uuid()
        rng = DateRange(start=MONDAY, end=FRIDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="120"))
        engine.set_override(listing, MONDAY, money("999"), actor_id=actor)
        engine.clear_override(listing, MONDAY, actor_id=actor)
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, MONDAY)
        assert explanation.final_price == money("120")
        assert not any("override" in s.description.lower() for s in explanation.steps)

    def test_explain_no_price_raises(self) -> None:
        # Requirement 4.5: a date with no Final_Price yields an error, no partial.
        listing = new_uuid()
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, DateRange(start=MONDAY, end=MONDAY)))

        with pytest.raises(NoPriceToExplainError):
            engine.explain_price(listing, MONDAY)

    def test_explain_unknown_listing_raises(self) -> None:
        listing = new_uuid()
        other = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="120"))
        engine.compute_prices(listing, rng)

        with pytest.raises(NoPriceToExplainError):
            engine.explain_price(other, MONDAY)

    def test_explanation_no_rules_applied_is_single_chained_step(self) -> None:
        # A weekday with no applicable rule still yields a valid >=1 step trace
        # whose final equals the (unchanged) base price.
        listing = new_uuid()
        rng = DateRange(start=MONDAY, end=MONDAY)
        rs = make_rule_set()
        engine = make_engine(rs, make_recs(listing, rng, amount="100"))
        engine.compute_prices(listing, rng)

        explanation = engine.explain_price(listing, MONDAY)

        assert len(explanation.steps) >= 1
        assert explanation.is_chained()
        assert explanation.final_price == money("100")



# ---------------------------------------------------------------------------
# Incremental recomputation on change (task 10.1)
# ---------------------------------------------------------------------------
from pricexpert.models import NightlyPrice
from pricexpert.events import ChangeType, ListingDataChanged, PricingEvent
from pricexpert.services.pricing_engine import (
    MalformedEventError,
    RecomputeEventError,
    UnknownListingEventError,
)

# A 10-weekday-free window is not needed here; we just need a multi-date range.
WIDE_START = dt.date(2025, 6, 9)  # Monday
WIDE_END = dt.date(2025, 6, 18)  # 10 inclusive dates


def _event(listing, start, end, change_type=ChangeType.CALENDAR):
    return ListingDataChanged(
        listing_id=listing,
        affected_range=DateRange(start=start, end=end),
        change_type=change_type,
    )


class _CountingRules:
    """Rules stand-in that counts how often the active rule set is resolved."""

    def __init__(self, resolved_rule_set):
        self._resolved = resolved_rule_set
        self.calls = 0

    def get_resolved_active_rule_set(self, listing_id):
        self.calls += 1
        return self._resolved


def _recompute_engine(rule_set, recommendations, *, event_bus=None, rules=None):
    return PricingEngine(
        rules_service=rules if rules is not None else _FakeRules(resolved(rule_set)),
        forecasting_service=_FakeForecast(recommendations),
        event_bus=event_bus,
        clock=lambda: WIDE_START,
    )


class TestRecomputeAffected:
    def test_recomputes_only_affected_dates(self) -> None:
        # Requirement 2.1: only dates in the affected range are recomputed; dates
        # outside it are left untouched.
        listing = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"))
        engine.compute_prices(listing, full)

        out_date = WIDE_END  # outside the affected sub-range
        before_out = engine.get_price(listing, out_date)

        sub_start = WIDE_START + dt.timedelta(days=2)
        sub_end = WIDE_START + dt.timedelta(days=4)
        produced = engine.recompute_affected(_event(listing, sub_start, sub_end))

        # Only the three affected dates are returned, in order.
        assert [p.date for p in produced] == [
            sub_start,
            sub_start + dt.timedelta(days=1),
            sub_end,
        ]
        # The out-of-range record is the very same object: never recomputed.
        assert engine.get_price(listing, out_date) is before_out

    def test_rejects_malformed_event_leaving_prices_unchanged(self) -> None:
        # Requirement 2.3: a malformed event is rejected and prices are unchanged.
        listing = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"))
        engine.compute_prices(listing, full)
        before = engine.get_price(listing, WIDE_START)

        # A PricesComputed event is not a PricingEvent -> malformed.
        not_a_pricing_event = PricesComputed(
            listing_id=listing, affected_range=full, price_count=1
        )
        with pytest.raises(MalformedEventError) as exc_info:
            engine.recompute_affected(not_a_pricing_event)

        assert exc_info.value.event is not_a_pricing_event
        assert engine.get_price(listing, WIDE_START) is before

    def test_rejects_oversized_affected_range(self) -> None:
        # Requirement 2.3: an affected range outside 1..365 dates is malformed.
        listing = new_uuid()
        rs = make_rule_set()
        engine = _recompute_engine(rs, [])
        huge = DateRange(start=WIDE_START, end=WIDE_START + dt.timedelta(days=365))
        event = ListingDataChanged(
            listing_id=listing, affected_range=huge, change_type=ChangeType.MARKET_DATA
        )
        with pytest.raises(MalformedEventError):
            engine.recompute_affected(event)

    def test_rejects_unknown_listing_leaving_prices_unchanged(self) -> None:
        # Requirement 2.3: an event for a listing with no active rule set is
        # rejected as unknown and changes nothing.
        listing = new_uuid()
        engine = PricingEngine(
            rules_service=_FakeRules(raise_not_found=True),
            forecasting_service=_FakeForecast([]),
            clock=lambda: WIDE_START,
        )
        with pytest.raises(UnknownListingEventError) as exc_info:
            engine.recompute_affected(_event(listing, WIDE_START, WIDE_START))
        assert isinstance(exc_info.value, RecomputeEventError)
        assert engine.get_prices(listing) == []

    def test_uses_single_rule_set_snapshot_for_all_dates(self) -> None:
        # Requirement 2.4: the rule set is resolved once (a snapshot) and reused
        # for every affected date.
        listing = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        counting = _CountingRules(resolved(rs))
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"), rules=counting)

        engine.recompute_affected(_event(listing, WIDE_START, WIDE_END))

        # One resolution for the whole 10-date recomputation.
        assert counting.calls == 1

    def test_preserves_manual_override_during_recompute(self) -> None:
        # Requirement 3.2 interaction: an in-effect override on an affected date is
        # preserved by recomputation.
        listing = new_uuid()
        actor = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"))
        engine.compute_prices(listing, full)

        override_date = WIDE_START + dt.timedelta(days=1)
        engine.set_override(listing, override_date, money("999"), actor_id=actor)

        produced = engine.recompute_affected(_event(listing, WIDE_START, override_date))

        kept = engine.get_price(listing, override_date)
        assert kept.source is PriceSource.MANUAL_OVERRIDE
        assert kept.final_price == money("999")
        # The returned effective record for the overridden date is the override.
        assert produced[-1].source is PriceSource.MANUAL_OVERRIDE

    def test_publishes_prices_computed_event(self) -> None:
        # On success a PricesComputed event is published for the affected range.
        listing = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        bus = EventBus()
        received = []
        bus.subscribe(PricesComputed, received.append)
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"), event_bus=bus)

        sub = DateRange(start=WIDE_START, end=WIDE_START + dt.timedelta(days=2))
        engine.recompute_affected(_event(listing, sub.start, sub.end))

        assert len(received) == 1
        assert received[0].listing_id == listing
        assert received[0].affected_range == sub
        assert received[0].price_count == 3

    def test_subscribe_to_events_drives_recomputation(self) -> None:
        # Requirement 2.1: subscribing wires PricingEvents to recomputation.
        listing = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        bus = EventBus()
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"), event_bus=bus)
        engine.subscribe_to_events(bus)

        sub = DateRange(start=WIDE_START, end=WIDE_START + dt.timedelta(days=1))
        bus.publish(_event(listing, sub.start, sub.end))

        stored = engine.get_prices(listing, sub)
        assert [p.date for p in stored] == list(sub.dates())
        assert all(p.final_price == money("100") for p in stored)

    def test_subscribed_malformed_event_is_swallowed(self) -> None:
        # A rejected event delivered via the bus leaves prices unchanged and does
        # not disrupt dispatch (Requirement 2.3).
        listing = new_uuid()
        full = DateRange(start=WIDE_START, end=WIDE_END)
        rs = make_rule_set()
        bus = EventBus()
        engine = _recompute_engine(rs, make_recs(listing, full, amount="100"), event_bus=bus)
        engine.compute_prices(listing, full)
        engine.subscribe_to_events(bus)

        also_received = []
        bus.subscribe(PricingEvent, also_received.append)

        # Unknown listing -> recompute_affected raises internally but the handler
        # swallows it; the other subscriber still receives the event.
        bus.publish(_event(new_uuid(), WIDE_START, WIDE_START))
        assert len(also_received) == 1


class TestLatestWinsPersistence:
    def _auto_price(self, listing, date, amount, computed_at):
        return NightlyPrice(
            listing_id=listing,
            date=date,
            final_price=money(amount),
            recommended_base_price=money(amount),
            demand_index=Decimal("0.5"),
            source=PriceSource.AUTO,
            applied_rule_ids=(),
            computed_at=computed_at,
        )

    def test_latest_computed_at_is_retained(self) -> None:
        # Requirement 2.5: the record with the latest computedAt is retained,
        # regardless of arrival order.
        listing = new_uuid()
        t_old = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
        t_new = dt.datetime(2025, 1, 2, tzinfo=dt.timezone.utc)
        older = self._auto_price(listing, WIDE_START, "100", t_old)
        newer = self._auto_price(listing, WIDE_START, "200", t_new)

        engine = PricingEngine()
        # Newer arrives first, then older: older must NOT overwrite it.
        engine._persist(newer, latest_wins=True)
        engine._persist(older, latest_wins=True)
        assert engine.get_price(listing, WIDE_START).final_price == money("200")

        # Other order: older first, newer second -> newer retained.
        other = PricingEngine()
        other._persist(older, latest_wins=True)
        other._persist(newer, latest_wins=True)
        assert other.get_price(listing, WIDE_START).final_price == money("200")

    def test_equal_computed_at_tie_break_is_deterministic(self) -> None:
        # Requirement 2.6: identical computedAt resolves to one record by a
        # deterministic, order-independent tie-break.
        listing = new_uuid()
        ts = dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc)
        a = self._auto_price(listing, WIDE_START, "100", ts)
        b = self._auto_price(listing, WIDE_START, "200", ts)

        e1 = PricingEngine()
        e1._persist(a, latest_wins=True)
        e1._persist(b, latest_wins=True)

        e2 = PricingEngine()
        e2._persist(b, latest_wins=True)
        e2._persist(a, latest_wins=True)

        # Both orders converge on the same retained record.
        assert (
            e1.get_price(listing, WIDE_START).final_price
            == e2.get_price(listing, WIDE_START).final_price
        )
