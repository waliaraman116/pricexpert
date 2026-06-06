"""Tests for the Pricing Rules Service (task 5.1).

Covers rule-set validation against configured bounds (Requirements 6.1, 6.2),
field-level rejection with prior-active retention (Requirement 6.3), persistence
and retrieval of the active rule set (Requirement 6.4), and deterministic
last-defined-wins resolution of overlapping seasonal rules (Requirement 6.5).
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from pricexpert.common import CurrencyCode, Money, new_uuid
from pricexpert.models import RuleSet, SeasonalRule
from pricexpert.services.rules_service import (
    ResolvedRuleSet,
    RuleSetNotFoundError,
    RuleSetValidationError,
    RulesService,
)

USD = CurrencyCode("USD")


def make_rule_set(
    *,
    listing_id=None,
    min_amount: str = "50",
    max_amount: str = "500",
    seasonal=(),
    weekend_pct: str = "0",
) -> RuleSet:
    return RuleSet(
        listing_id=listing_id or new_uuid(),
        min_price=Money(min_amount, USD),
        max_price=Money(max_amount, USD),
        seasonal_adjustments=tuple(seasonal),
        weekend_adjustment_pct=Decimal(weekend_pct),
    )


# ---------------------------------------------------------------------------
# validate_rule_set (Requirements 6.1, 6.2)
# ---------------------------------------------------------------------------
class TestValidateRuleSet:
    def test_valid_rule_set_passes(self) -> None:
        svc = RulesService()
        assert svc.validate_rule_set(make_rule_set()).is_valid

    def test_min_price_below_lower_bound_rejected(self) -> None:
        # 0.50 > 0 (model-valid) but below the configured lower bound of 1.
        svc = RulesService()
        result = svc.validate_rule_set(make_rule_set(min_amount="0.50", max_amount="500"))
        assert not result.is_valid
        assert any(e.field == "minPrice" for e in result.errors)

    def test_max_price_above_upper_bound_rejected(self) -> None:
        svc = RulesService()
        result = svc.validate_rule_set(
            make_rule_set(min_amount="1", max_amount="2000000")
        )
        assert not result.is_valid
        assert any(e.field == "maxPrice" for e in result.errors)

    def test_boundary_values_are_valid(self) -> None:
        svc = RulesService()
        assert svc.validate_rule_set(
            make_rule_set(min_amount="1", max_amount="1000000")
        ).is_valid

    def test_non_ruleset_input_is_invalid(self) -> None:
        svc = RulesService()
        result = svc.validate_rule_set(object())  # type: ignore[arg-type]
        assert not result.is_valid


# ---------------------------------------------------------------------------
# create / update / read (Requirements 6.1, 6.3, 6.4)
# ---------------------------------------------------------------------------
class TestCreateUpdateRead:
    def test_create_then_get_active(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        created = svc.create_rule_set(listing, make_rule_set(listing_id=listing))
        assert svc.get_active_rule_set(listing) == created

    def test_create_rejects_invalid_and_retains_prior_active(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        good = svc.create_rule_set(listing, make_rule_set(listing_id=listing, max_amount="500"))

        # An out-of-bounds submission must be rejected and leave the prior set.
        bad = make_rule_set(listing_id=listing, min_amount="1", max_amount="9999999")
        with pytest.raises(RuleSetValidationError) as excinfo:
            svc.create_rule_set(listing, bad)
        assert excinfo.value.result.errors
        assert svc.get_active_rule_set(listing) == good

    def test_create_rebinds_listing_id(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        # Rule set built for a different listing is rebound to the create target.
        rs = svc.create_rule_set(listing, make_rule_set(listing_id=new_uuid()))
        assert rs.listing_id == listing

    def test_update_preserves_identity_and_replaces_active(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        created = svc.create_rule_set(listing, make_rule_set(listing_id=listing, max_amount="500"))
        updated = svc.update_rule_set(created.id, make_rule_set(max_amount="800"))
        assert updated.id == created.id
        assert updated.listing_id == listing
        assert svc.get_active_rule_set(listing).max_price == Money("800", USD)

    def test_update_rejects_invalid_and_retains_prior(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        created = svc.create_rule_set(listing, make_rule_set(listing_id=listing, max_amount="500"))
        with pytest.raises(RuleSetValidationError):
            svc.update_rule_set(created.id, make_rule_set(min_amount="1", max_amount="5000000"))
        assert svc.get_active_rule_set(listing).max_price == Money("500", USD)

    def test_update_unknown_id_raises(self) -> None:
        svc = RulesService()
        with pytest.raises(RuleSetNotFoundError):
            svc.update_rule_set(new_uuid(), make_rule_set())

    def test_get_active_unknown_listing_raises(self) -> None:
        svc = RulesService()
        with pytest.raises(RuleSetNotFoundError):
            svc.get_active_rule_set(new_uuid())


# ---------------------------------------------------------------------------
# Seasonal overlap resolution (Requirements 6.4, 6.5)
# ---------------------------------------------------------------------------
class TestSeasonalResolution:
    def test_last_defined_wins_on_overlap(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        first = SeasonalRule(
            start_date=dt.date(2025, 6, 1),
            end_date=dt.date(2025, 6, 30),
            adjustment_pct=Decimal("10"),
        )
        # second overlaps first on 2025-06-15..06-30 and is defined later.
        second = SeasonalRule(
            start_date=dt.date(2025, 6, 15),
            end_date=dt.date(2025, 7, 15),
            adjustment_pct=Decimal("25"),
        )
        svc.create_rule_set(
            listing,
            make_rule_set(listing_id=listing, seasonal=(first, second)),
        )
        resolved = svc.get_resolved_active_rule_set(listing)
        assert isinstance(resolved, ResolvedRuleSet)

        # Non-overlapping date in the first rule only.
        assert resolved.seasonal_adjustment_for(dt.date(2025, 6, 5)) is first
        # Overlapping date -> later-defined rule wins.
        assert resolved.seasonal_adjustment_for(dt.date(2025, 6, 20)) is second
        # Date only in the second rule.
        assert resolved.seasonal_adjustment_for(dt.date(2025, 7, 10)) is second
        # Date outside all ranges.
        assert resolved.seasonal_adjustment_for(dt.date(2025, 8, 1)) is None

    def test_resolution_is_deterministic(self) -> None:
        svc = RulesService()
        listing = new_uuid()
        rules = (
            SeasonalRule(
                start_date=dt.date(2025, 1, 1),
                end_date=dt.date(2025, 12, 31),
                adjustment_pct=Decimal("5"),
            ),
            SeasonalRule(
                start_date=dt.date(2025, 3, 1),
                end_date=dt.date(2025, 3, 31),
                adjustment_pct=Decimal("40"),
            ),
        )
        svc.create_rule_set(listing, make_rule_set(listing_id=listing, seasonal=rules))
        resolved = svc.get_resolved_active_rule_set(listing)
        target = dt.date(2025, 3, 15)
        first = resolved.seasonal_adjustment_for(target)
        for _ in range(5):
            assert resolved.seasonal_adjustment_for(target) is first
        assert first.adjustment_pct == Decimal("40")
