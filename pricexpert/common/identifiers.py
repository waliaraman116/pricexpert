"""Identifier value types.

The design uses ``UUID`` for the primary keys of every entity (users, listings,
rule sets, connections, ...). PriceXpert standardizes on Python's stdlib
:class:`uuid.UUID` and exposes thin helpers so that ID creation and parsing are
consistent and easy to mock in tests.
"""

from __future__ import annotations

import uuid as _uuid
from typing import Union

# Re-export the stdlib UUID under the name the design uses. Using the stdlib type
# directly keeps IDs interoperable with databases, JSON serialization, and tests.
UUID = _uuid.UUID


class InvalidUUIDError(ValueError):
    """Raised when a value cannot be parsed as a UUID."""


def new_uuid() -> UUID:
    """Generate a new random (version 4) identifier."""
    return _uuid.uuid4()


def parse_uuid(value: Union[str, UUID]) -> UUID:
    """Parse ``value`` into a :class:`UUID`, accepting either a string or UUID."""
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        try:
            return _uuid.UUID(value)
        except (ValueError, AttributeError, TypeError) as exc:
            raise InvalidUUIDError(f"Cannot parse UUID from {value!r}") from exc
    raise InvalidUUIDError(
        f"UUID must be a str or uuid.UUID, got {type(value).__name__}"
    )


__all__ = ["UUID", "new_uuid", "parse_uuid", "InvalidUUIDError"]
