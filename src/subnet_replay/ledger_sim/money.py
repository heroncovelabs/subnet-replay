"""Fixed-point microdollar money primitives with strict currency and overflow checks."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import math
from typing import Any

MAX_MICROS: int = 10**15
_MICROS_PER_UNIT = Decimal(1_000_000)


class CurrencyMismatchError(ValueError):
    """Raised when an operation combines Money values with different currencies."""


@dataclass(frozen=True)
class Money:
    """Immutable fixed-point monetary amount stored in integer micro-units."""

    micros: int
    currency: str = "USD"

    def __post_init__(self) -> None:
        if isinstance(self.micros, bool) or not isinstance(self.micros, int):
            raise TypeError(f"micros must be an int, got {type(self.micros).__name__}")
        if abs(self.micros) > MAX_MICROS:
            raise OverflowError(
                f"micros {self.micros} exceeds +/-{MAX_MICROS} limit"
            )
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError("currency must be a non-empty string")

    @classmethod
    def from_usd(
        cls,
        amount: int | float | str | Decimal,
        currency: str = "USD",
    ) -> Money:
        """Convert a USD amount into micro-units using Decimal ROUND_HALF_EVEN."""
        if isinstance(amount, bool):
            raise TypeError("bool is not a valid monetary amount")
        if isinstance(amount, Decimal):
            dec = amount
        elif isinstance(amount, int):
            dec = Decimal(amount)
        elif isinstance(amount, float):
            if math.isnan(amount) or math.isinf(amount):
                raise ValueError(f"amount must be finite, got {amount!r}")
            dec = Decimal(str(amount))
        elif isinstance(amount, str):
            stripped = amount.strip()
            if not stripped:
                raise ValueError("amount string cannot be empty")
            try:
                dec = Decimal(stripped)
            except InvalidOperation as exc:
                raise ValueError(f"invalid monetary amount: {amount!r}") from exc
        else:
            raise TypeError(
                f"unsupported amount type: {type(amount).__name__}"
            )

        if not dec.is_finite():
            raise ValueError(f"amount must be finite, got {amount!r}")

        scaled = (dec * _MICROS_PER_UNIT).quantize(
            Decimal("1"),
            rounding=ROUND_HALF_EVEN,
        )
        return cls(micros=int(scaled), currency=currency)

    @classmethod
    def zero(cls, currency: str = "USD") -> Money:
        """Return a zero Money value in the given currency."""
        return cls(micros=0, currency=currency)

    def to_usd_str(self) -> str:
        """Format the monetary amount as an exact 6-decimal string."""
        dec = Decimal(self.micros) / _MICROS_PER_UNIT
        return f"{dec:.6f}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {"micros": self.micros, "currency": self.currency}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Money:
        """Deserialize from a dictionary produced by to_dict()."""
        if not isinstance(data, dict) or "micros" not in data:
            raise ValueError("money dictionary must contain 'micros'")
        return cls(
            micros=data["micros"],
            currency=data.get("currency", "USD"),
        )

    def _require_same_currency(self, other: object) -> Money | None:
        if not isinstance(other, Money):
            return None
        if self.currency != other.currency:
            raise CurrencyMismatchError(
                f"currency mismatch: {self.currency!r} vs {other.currency!r}"
            )
        return other

    def __add__(self, other: object) -> Money:
        checked = self._require_same_currency(other)
        if checked is None:
            return NotImplemented
        return Money(micros=self.micros + checked.micros, currency=self.currency)

    def __sub__(self, other: object) -> Money:
        checked = self._require_same_currency(other)
        if checked is None:
            return NotImplemented
        return Money(micros=self.micros - checked.micros, currency=self.currency)

    def __neg__(self) -> Money:
        return Money(micros=-self.micros, currency=self.currency)

    def __pos__(self) -> Money:
        return self

    def __abs__(self) -> Money:
        return Money(micros=abs(self.micros), currency=self.currency)

    def __lt__(self, other: object) -> bool:
        checked = self._require_same_currency(other)
        if checked is None:
            return NotImplemented
        return self.micros < checked.micros

    def __le__(self, other: object) -> bool:
        checked = self._require_same_currency(other)
        if checked is None:
            return NotImplemented
        return self.micros <= checked.micros

    def __gt__(self, other: object) -> bool:
        checked = self._require_same_currency(other)
        if checked is None:
            return NotImplemented
        return self.micros > checked.micros

    def __ge__(self, other: object) -> bool:
        checked = self._require_same_currency(other)
        if checked is None:
            return NotImplemented
        return self.micros >= checked.micros
