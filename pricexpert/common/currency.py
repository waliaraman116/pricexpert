"""Currency code value type (ISO 4217).

Requirement 13.1 states that each listing is assigned exactly one currency, and
Requirement 13.3 requires that all monetary values for a listing are expressed in
that currency. ``CurrencyCode`` is the canonical representation of that single
currency and is used by :class:`pricexpert.common.money.Money` to guarantee no
cross-currency mixing.
"""

from __future__ import annotations

from dataclasses import dataclass

# A pragmatic subset of ISO 4217 alphabetic codes. The set is intentionally broad
# enough to cover the platform's expected markets while still rejecting clearly
# invalid input. Additional codes can be added without changing the value type's
# contract.
ISO_4217_CODES: frozenset[str] = frozenset(
    {
        "AED", "ARS", "AUD", "BGN", "BRL", "CAD", "CHF", "CLP", "CNY", "COP",
        "CZK", "DKK", "EGP", "EUR", "GBP", "HKD", "HRK", "HUF", "IDR", "ILS",
        "INR", "ISK", "JPY", "KRW", "MAD", "MXN", "MYR", "NOK", "NZD", "PEN",
        "PHP", "PLN", "RON", "RSD", "RUB", "SAR", "SEK", "SGD", "THB", "TRY",
        "TWD", "UAH", "USD", "VND", "ZAR",
    }
)


class InvalidCurrencyCodeError(ValueError):
    """Raised when a string cannot be interpreted as a valid currency code."""


@dataclass(frozen=True, order=True)
class CurrencyCode:
    """An ISO 4217 alphabetic currency code (e.g. ``USD``, ``EUR``).

    The value is normalized to upper case and validated on construction. Two
    ``CurrencyCode`` instances compare equal iff their codes are identical, which
    makes them safe to use as dictionary keys and in single-currency invariant
    checks.
    """

    code: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, str):
            raise InvalidCurrencyCodeError(
                f"Currency code must be a string, got {type(self.code).__name__}"
            )
        normalized = self.code.strip().upper()
        if len(normalized) != 3 or not normalized.isascii() or not normalized.isalpha():
            raise InvalidCurrencyCodeError(
                f"Currency code must be 3 ASCII letters, got {self.code!r}"
            )
        if normalized not in ISO_4217_CODES:
            raise InvalidCurrencyCodeError(
                f"{normalized!r} is not a recognized ISO 4217 currency code"
            )
        # Frozen dataclass: bypass the immutability guard to store the
        # normalized value.
        object.__setattr__(self, "code", normalized)

    @classmethod
    def is_valid(cls, code: str) -> bool:
        """Return ``True`` if ``code`` is a recognized currency code."""
        try:
            cls(code)
        except InvalidCurrencyCodeError:
            return False
        return True

    def __str__(self) -> str:
        return self.code


__all__ = ["CurrencyCode", "InvalidCurrencyCodeError", "ISO_4217_CODES"]
