"""Money value type with a single-currency invariant.

``Money`` pairs a decimal amount with a :class:`CurrencyCode`. All arithmetic and
comparison operations enforce that both operands share the same currency, which
directly supports the design's *currency consistency* correctness property
(Requirements 13.2 and 13.3): monetary comparisons and adjustments for a listing
always operate within that listing's single currency.

Amounts are stored as :class:`decimal.Decimal` quantized to 2 fractional digits
using banker's-rounding-free ``ROUND_HALF_UP`` so that prices behave the way users
expect when they see currency values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
from typing import Union

from pricexpert.common.currency import CurrencyCode

# Accepted scalar types for constructing/scaling money.
Numeric = Union[int, str, Decimal]

_CENTS = Decimal("0.01")


class CurrencyMismatchError(ValueError):
    """Raised when an operation mixes two different currencies."""


class InvalidMoneyError(ValueError):
    """Raised when a monetary amount cannot be parsed as a decimal."""


def _to_decimal(value: Numeric) -> Decimal:
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, bool):
        # bool is an int subclass; reject it explicitly to avoid surprises.
        raise InvalidMoneyError("Monetary amount cannot be a boolean")
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise InvalidMoneyError(f"Cannot parse amount {value!r}") from exc
    else:
        raise InvalidMoneyError(
            f"Monetary amount must be int, str, or Decimal, got {type(value).__name__}"
        )
    if not amount.is_finite():
        raise InvalidMoneyError(f"Monetary amount must be finite, got {value!r}")
    return amount


def _quantize(amount: Decimal) -> Decimal:
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Money:
    """An immutable monetary amount in a specific currency.

    Note: ``float`` is intentionally rejected as an input to avoid binary
    floating-point rounding errors; pass ``int``, ``str``, or ``Decimal``.
    """

    amount: Decimal
    currency: CurrencyCode = field()

    def __init__(self, amount: Numeric, currency: CurrencyCode) -> None:
        if not isinstance(currency, CurrencyCode):
            raise InvalidMoneyError(
                f"currency must be a CurrencyCode, got {type(currency).__name__}"
            )
        object.__setattr__(self, "amount", _quantize(_to_decimal(amount)))
        object.__setattr__(self, "currency", currency)

    # -- construction helpers ------------------------------------------------
    @classmethod
    def zero(cls, currency: CurrencyCode) -> "Money":
        """Return a zero-valued amount in ``currency``."""
        return cls(Decimal("0"), currency)

    # -- invariant guard -----------------------------------------------------
    def _check_same_currency(self, other: "Money") -> None:
        if not isinstance(other, Money):
            raise TypeError(f"Expected Money, got {type(other).__name__}")
        if self.currency != other.currency:
            raise CurrencyMismatchError(
                f"Cannot operate on {self.currency} and {other.currency}"
            )

    # -- arithmetic ----------------------------------------------------------
    def add(self, other: "Money") -> "Money":
        """Return the sum of two amounts in the same currency."""
        self._check_same_currency(other)
        return Money(self.amount + other.amount, self.currency)

    def subtract(self, other: "Money") -> "Money":
        """Return the difference of two amounts in the same currency."""
        self._check_same_currency(other)
        return Money(self.amount - other.amount, self.currency)

    def scale(self, factor: Numeric) -> "Money":
        """Return this amount multiplied by a scalar ``factor``.

        Used by the rules engine to apply percentage adjustments/discounts while
        staying in the listing's single currency.
        """
        return Money(self.amount * _to_decimal(factor), self.currency)

    def __add__(self, other: "Money") -> "Money":
        return self.add(other)

    def __sub__(self, other: "Money") -> "Money":
        return self.subtract(other)

    # -- comparison ----------------------------------------------------------
    def __lt__(self, other: "Money") -> bool:
        self._check_same_currency(other)
        return self.amount < other.amount

    def __le__(self, other: "Money") -> bool:
        self._check_same_currency(other)
        return self.amount <= other.amount

    def __gt__(self, other: "Money") -> bool:
        self._check_same_currency(other)
        return self.amount > other.amount

    def __ge__(self, other: "Money") -> bool:
        self._check_same_currency(other)
        return self.amount >= other.amount

    def clamp(self, minimum: "Money", maximum: "Money") -> "Money":
        """Clamp this amount to the inclusive ``[minimum, maximum]`` range.

        Supports Requirement 6.11 (final price clamped to the rule set bounds).
        All three operands must share the same currency.
        """
        self._check_same_currency(minimum)
        self._check_same_currency(maximum)
        if minimum > maximum:
            raise ValueError("clamp minimum cannot exceed maximum")
        if self < minimum:
            return minimum
        if self > maximum:
            return maximum
        return self

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"


__all__ = ["Money", "CurrencyMismatchError", "InvalidMoneyError", "Numeric"]
