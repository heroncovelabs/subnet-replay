"""Exact integer-microdollar money type for the ledger simulator.

Amounts are stored as integer micros (1 USD == 1_000_000 micros). Conversions
from decimal amounts use ``ROUND_HALF_EVEN`` and every value is bounded by
+/- ``MAX_MICROS``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Any, Mapping

__all__ = ["CurrencyMismatchError", "MAX_MICROS", "MICROS_PER_UNIT", "Money"]

MICROS_PER_UNIT = 1_000_000
MAX_MICROS = 10**15

_CURRENCY_RE = re.compile(r"[A-Z]{3}")
_AMOUNT_RE = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")
_MICRO_QUANTUM = Decimal("0.000001")
_MAX_UNITS = Decimal(MAX_MICROS // MICROS_PER_UNIT)


class CurrencyMismatchError(ValueError):
    """Raised when combining or comparing Money values of different currencies."""


def _to_decimal(amount: Any) -> Decimal:
    if isinstance(amount, bool):
        raise TypeError("amount must not be a bool")
    if isinstance(amount, Decimal):
        value = amount
    elif isinstance(amount, int):
        value = Decimal(amount)
    elif isinstance(amount, float):
        if not math.isfinite(amount):
            raise ValueError(f"amount must be finite, got {amount!r}")
        # repr() gives the shortest round-tripping literal, so 0.1 becomes
        # Decimal("0.1") rather than its binary expansion.
        value = Decimal(repr(amount))
    elif isinstance(amount, str):
        if not _AMOUNT_RE.fullmatch(amount):
            raise ValueError(f"invalid amount string: {amount!r}")
        value = Decimal(amount)
    else:
        raise TypeError(f"unsupported amount type: {type(amount).__name__}")
    if not value.is_finite():
        raise ValueError(f"amount must be finite, got {amount!r}")
    return value


@dataclass(frozen=True)
class Money:
    """An immutable amount of integer micros in a 3-letter currency."""

    micros: int
    currency: str = "USD"

    def __post_init__(self) -> None:
        if isinstance(self.micros, bool) or not isinstance(self.micros, int):
            raise TypeError(f"micros must be an int, got {type(self.micros).__name__}")
        if not isinstance(self.currency, str) or not _CURRENCY_RE.fullmatch(self.currency):
            raise ValueError(
                f"currency must be an uppercase 3-letter code, got {self.currency!r}"
            )
        if abs(self.micros) > MAX_MICROS:
            raise OverflowError(f"{self.micros} micros exceeds +/-{MAX_MICROS} micros")

    @classmethod
    def from_usd(cls, amount: Decimal | int | str | float, currency: str = "USD") -> Money:
        """Build Money from a decimal amount, rounding half-to-even to micros."""
        value = _to_decimal(amount)
        # Coarse bound so quantize never sees an unbounded coefficient; the
        # exact limit is enforced by the constructor.
        if value.copy_abs() > _MAX_UNITS + 1:
            raise OverflowError(f"amount {amount!r} exceeds +/-{MAX_MICROS} micros")
        with localcontext() as ctx:
            ctx.prec = 50
            quantized = value.quantize(_MICRO_QUANTUM, rounding=ROUND_HALF_EVEN)
            micros = int(quantized * MICROS_PER_UNIT)
        return cls(micros, currency)

    @classmethod
    def zero(cls, currency: str = "USD") -> Money:
        return cls(0, currency)

    def to_usd_str(self) -> str:
        """Return the exact amount as a numeric string with 6 decimals."""
        sign = "-" if self.micros < 0 else ""
        units, frac = divmod(abs(self.micros), MICROS_PER_UNIT)
        return f"{sign}{units}.{frac:06d}"

    def to_dict(self) -> dict[str, Any]:
        return {"micros": self.micros, "currency": self.currency}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Money:
        if not isinstance(data, Mapping):
            raise TypeError(f"expected a mapping, got {type(data).__name__}")
        if set(data) != {"micros", "currency"}:
            raise ValueError(
                f"expected exactly keys 'micros' and 'currency', got {sorted(map(str, data))}"
            )
        return cls(data["micros"], data["currency"])

    def _require_same_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise CurrencyMismatchError(
                f"currency mismatch: {self.currency} vs {other.currency}"
            )

    def __add__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return Money(self.micros + other.micros, self.currency)

    def __sub__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return Money(self.micros - other.micros, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.micros, self.currency)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return self.micros < other.micros

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return self.micros <= other.micros

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return self.micros > other.micros

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return self.micros >= other.micros
