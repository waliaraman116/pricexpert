"""Shared pytest fixtures and Hypothesis strategies for PriceXpert tests."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from hypothesis import strategies as st

from pricexpert.common import CurrencyCode, Date, DateRange, Money
from pricexpert.common.currency import ISO_4217_CODES

# A sorted tuple gives Hypothesis a stable, shrinkable pool of valid currencies.
_CURRENCY_POOL = tuple(sorted(ISO_4217_CODES))


def currency_codes() -> st.SearchStrategy[CurrencyCode]:
    """Strategy producing valid :class:`CurrencyCode` instances."""
    return st.sampled_from(_CURRENCY_POOL).map(CurrencyCode)


def money_amounts() -> st.SearchStrategy[Decimal]:
    """Strategy producing well-formed monetary amounts as 2-dp Decimals."""
    return st.decimals(
        min_value=Decimal("0.00"),
        max_value=Decimal("999999999.99"),
        allow_nan=False,
        allow_infinity=False,
        places=2,
    )


def money(
    currency: CurrencyCode | None = None,
) -> st.SearchStrategy[Money]:
    """Strategy producing :class:`Money` values.

    If ``currency`` is given, all values share that currency (useful for
    single-currency invariant tests); otherwise a random valid currency is used.
    """
    cur_strategy = st.just(currency) if currency is not None else currency_codes()
    return st.builds(Money, amount=money_amounts(), currency=cur_strategy)


def dates() -> st.SearchStrategy[Date]:
    """Strategy producing calendar dates within a sane bounded window."""
    return st.dates(
        min_value=dt.date(2000, 1, 1),
        max_value=dt.date(2100, 12, 31),
    )


@st.composite
def date_ranges(draw, max_span: int = 365) -> DateRange:
    """Strategy producing valid :class:`DateRange` values of 1..``max_span`` days."""
    start = draw(dates())
    span = draw(st.integers(min_value=0, max_value=max_span - 1))
    end = start + dt.timedelta(days=span)
    return DateRange(start=start, end=end)
