"""Tests for shared value types and enums (task 1.1).

Includes example-based unit tests for specific behaviors/edge cases and
property-based tests (Hypothesis) for universal invariants of the value types.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pricexpert.common import (
    ChannelType,
    CurrencyCode,
    DateRange,
    Money,
    PriceSource,
    UUID,
    new_uuid,
    parse_date,
    parse_uuid,
)
from pricexpert.common.currency import InvalidCurrencyCodeError
from pricexpert.common.dates import (
    MAX_RANGE_DAYS,
    InvalidDateError,
    InvalidDateRangeError,
)
from pricexpert.common.identifiers import InvalidUUIDError
from pricexpert.common.money import (
    CurrencyMismatchError,
    InvalidMoneyError,
)

from tests.conftest import currency_codes, date_ranges, money, money_amounts


# ---------------------------------------------------------------------------
# CurrencyCode
# ---------------------------------------------------------------------------
class TestCurrencyCode:
    def test_normalizes_to_upper_case(self) -> None:
        assert CurrencyCode("usd").code == "USD"

    def test_strips_whitespace(self) -> None:
        assert CurrencyCode(" eur ").code == "EUR"

    @pytest.mark.parametrize("bad", ["US", "USDD", "12A", "$$$", "", "u$d"])
    def test_rejects_malformed_codes(self, bad: str) -> None:
        with pytest.raises(InvalidCurrencyCodeError):
            CurrencyCode(bad)

    def test_rejects_wellformed_but_unknown_code(self) -> None:
        with pytest.raises(InvalidCurrencyCodeError):
            CurrencyCode("ZZZ")

    def test_is_valid_helper(self) -> None:
        assert CurrencyCode.is_valid("USD") is True
        assert CurrencyCode.is_valid("ZZZ") is False

    def test_equality_and_hashing(self) -> None:
        assert CurrencyCode("usd") == CurrencyCode("USD")
        assert len({CurrencyCode("USD"), CurrencyCode("usd")}) == 1


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------
class TestMoney:
    def test_quantizes_to_two_places(self) -> None:
        assert Money("10.005", CurrencyCode("USD")).amount == Decimal("10.01")

    def test_rejects_float_amount(self) -> None:
        with pytest.raises(InvalidMoneyError):
            Money(10.5, CurrencyCode("USD"))  # type: ignore[arg-type]

    def test_rejects_bool_amount(self) -> None:
        with pytest.raises(InvalidMoneyError):
            Money(True, CurrencyCode("USD"))  # type: ignore[arg-type]

    def test_rejects_non_currency(self) -> None:
        with pytest.raises(InvalidMoneyError):
            Money("10", "USD")  # type: ignore[arg-type]

    def test_add_and_subtract_same_currency(self) -> None:
        usd = CurrencyCode("USD")
        assert Money("10", usd) + Money("5.50", usd) == Money("15.50", usd)
        assert Money("10", usd) - Money("5.50", usd) == Money("4.50", usd)

    def test_cross_currency_arithmetic_raises(self) -> None:
        with pytest.raises(CurrencyMismatchError):
            Money("10", CurrencyCode("USD")) + Money("10", CurrencyCode("EUR"))

    def test_cross_currency_comparison_raises(self) -> None:
        with pytest.raises(CurrencyMismatchError):
            _ = Money("10", CurrencyCode("USD")) < Money("10", CurrencyCode("EUR"))

    def test_clamp_within_bounds(self) -> None:
        usd = CurrencyCode("USD")
        lo, hi = Money("50", usd), Money("150", usd)
        assert Money("100", usd).clamp(lo, hi) == Money("100", usd)
        assert Money("10", usd).clamp(lo, hi) == lo
        assert Money("999", usd).clamp(lo, hi) == hi

    def test_clamp_rejects_inverted_bounds(self) -> None:
        usd = CurrencyCode("USD")
        with pytest.raises(ValueError):
            Money("100", usd).clamp(Money("150", usd), Money("50", usd))

    def test_scale(self) -> None:
        usd = CurrencyCode("USD")
        assert Money("100", usd).scale("1.15") == Money("115", usd)


# ---------------------------------------------------------------------------
# DateRange
# ---------------------------------------------------------------------------
class TestDateRange:
    def test_single_day_has_length_one(self) -> None:
        d = dt.date(2025, 1, 1)
        assert DateRange(d, d).length == 1

    def test_length_counts_inclusive(self) -> None:
        r = DateRange(dt.date(2025, 1, 1), dt.date(2025, 1, 31))
        assert r.length == 31
        assert len(r) == 31

    def test_end_before_start_rejected(self) -> None:
        with pytest.raises(InvalidDateRangeError):
            DateRange(dt.date(2025, 1, 10), dt.date(2025, 1, 1))

    def test_dates_are_ascending_and_inclusive(self) -> None:
        r = DateRange(dt.date(2025, 1, 1), dt.date(2025, 1, 3))
        assert list(r.dates()) == [
            dt.date(2025, 1, 1),
            dt.date(2025, 1, 2),
            dt.date(2025, 1, 3),
        ]

    def test_contains(self) -> None:
        r = DateRange(dt.date(2025, 1, 1), dt.date(2025, 1, 10))
        assert r.contains(dt.date(2025, 1, 5))
        assert not r.contains(dt.date(2025, 2, 1))

    def test_string_parsing(self) -> None:
        r = DateRange("2025-01-01", "2025-01-02")
        assert r.length == 2

    def test_parse_date_rejects_datetime(self) -> None:
        with pytest.raises(InvalidDateError):
            parse_date(dt.datetime(2025, 1, 1, 12, 0))

    def test_is_within_max_span(self) -> None:
        r = DateRange(dt.date(2025, 1, 1), dt.date(2025, 12, 31))
        assert r.is_within_max_span(MAX_RANGE_DAYS) is True


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------
class TestIdentifiers:
    def test_new_uuid_is_uuid(self) -> None:
        assert isinstance(new_uuid(), UUID)

    def test_new_uuid_unique(self) -> None:
        assert new_uuid() != new_uuid()

    def test_parse_uuid_roundtrip(self) -> None:
        u = new_uuid()
        assert parse_uuid(str(u)) == u
        assert parse_uuid(u) == u

    def test_parse_uuid_rejects_garbage(self) -> None:
        with pytest.raises(InvalidUUIDError):
            parse_uuid("not-a-uuid")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class TestEnums:
    def test_channel_types(self) -> None:
        assert {c.value for c in ChannelType} == {
            "AIRBNB",
            "VRBO",
            "BOOKING",
            "PMS_GENERIC",
        }

    def test_price_sources(self) -> None:
        assert {s.value for s in PriceSource} == {"AUTO", "MANUAL_OVERRIDE"}


# ---------------------------------------------------------------------------
# Property-based tests for value-type invariants
# ---------------------------------------------------------------------------
class TestValueTypeProperties:
    @given(amount=money_amounts(), currency=currency_codes())
    def test_money_always_quantized_to_two_places(self, amount, currency) -> None:
        m = Money(amount, currency)
        # The amount never has more than 2 fractional digits.
        assert -m.amount.as_tuple().exponent <= 2

    @given(a=money_amounts(), b=money_amounts(), currency=currency_codes())
    def test_money_addition_is_commutative_within_currency(
        self, a, b, currency
    ) -> None:
        ma, mb = Money(a, currency), Money(b, currency)
        assert ma + mb == mb + ma

    @given(value=money(), lo=money_amounts(), hi=money_amounts())
    def test_clamp_result_within_bounds(self, value, lo, hi) -> None:
        lo_m = Money(min(lo, hi), value.currency)
        hi_m = Money(max(lo, hi), value.currency)
        clamped = value.clamp(lo_m, hi_m)
        assert lo_m <= clamped <= hi_m

    @given(
        a=currency_codes(),
        b=currency_codes(),
        x=money_amounts(),
        y=money_amounts(),
    )
    def test_cross_currency_operations_always_rejected(self, a, b, x, y) -> None:
        if a == b:
            return
        with pytest.raises(CurrencyMismatchError):
            _ = Money(x, a) + Money(y, b)

    @given(r=date_ranges())
    def test_daterange_length_matches_enumeration(self, r) -> None:
        assert r.length == len(list(r.dates())) >= 1

    @given(r=date_ranges())
    def test_daterange_dates_ascending_and_inclusive(self, r) -> None:
        produced = list(r.dates())
        assert produced[0] == r.start
        assert produced[-1] == r.end
        assert produced == sorted(produced)

    # Bound the start date far enough from date.min so that subtracting up to
    # `span` days cannot underflow below date.min inside this test's own date
    # arithmetic. This keeps the property (inverted ranges are rejected) intact
    # while avoiding an OverflowError originating from the test, not DateRange.
    @given(
        start=st.dates(min_value=dt.date(2, 1, 1)),
        span=st.integers(min_value=1, max_value=365),
    )
    def test_daterange_rejects_inverted(self, start, span) -> None:
        end = start - dt.timedelta(days=span)
        assert end < start  # sanity: the constructed range is genuinely inverted
        with pytest.raises(InvalidDateRangeError):
            DateRange(start, end)
