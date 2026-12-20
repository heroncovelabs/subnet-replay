"""Offer-spread efficiency calculator for injected offer books (pure stdlib).

Each offer book lists the prices miners offered for one job together with the
price that was finally accepted. The *best available offer* is the lowest
offered price, and the calculator measures how close the accepted price came
to it:

``spread``
    ``accepted_price - best_offer``: how much more than the best offer was
    paid. Never negative, because an accepted price below every offer is
    rejected as inconsistent.
``efficiency_ratio``
    ``accepted_price / best_offer``. ``1`` means the best offer was taken;
    larger values mean a worse price was accepted. ``None`` when
    ``best_offer`` is zero, because a ratio over a free offer is undefined.

Input books
-----------
``books`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other keys are ignored.

``book_id``
    Non-empty string uniquely identifying the book. Duplicates are rejected.
``offers``
    Non-empty iterable (not a string or mapping) of offered prices.
``accepted_price``
    The price that was accepted; must not be below the best offer.

Prices are finite, non-negative ``int``, ``float`` or ``Decimal`` values.
Floats are converted through their shortest ``repr`` so ``0.1`` is exactly
``Decimal("0.1")``. Spreads are exact; ratios are divided in a local context
of :data:`DIVISION_PRECISION` significant digits, so results never depend on
the caller's global decimal context.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "OfferSpreadEfficiency",
    "calculateOfferSpreadEfficiency",
]

#: Significant digits kept when ``efficiency_ratio`` is divided.
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_MISSING = object()


@dataclass(frozen=True)
class OfferSpreadEfficiency:
    """Spread and efficiency of the accepted price within one offer book."""

    book_id: str
    offer_count: int
    best_offer: Decimal
    accepted_price: Decimal
    spread: Decimal
    efficiency_ratio: Decimal | None


def calculateOfferSpreadEfficiency(books: Iterable[Any]) -> list[OfferSpreadEfficiency]:
    """Return one :class:`OfferSpreadEfficiency` per offer book, in input order.

    An empty ``books`` yields an empty list. Raises :class:`TypeError` when
    ``books``, a book, its offers or a price has the wrong type, and
    :class:`ValueError` for missing fields, empty, blank or duplicate book
    identifiers, empty offer lists, negative or non-finite prices, or an
    accepted price below the best offer.
    """
    if books is None or isinstance(books, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"books must be an iterable of mappings or objects, got {type(books).__name__}")
    try:
        items = list(books)
    except TypeError:
        raise TypeError(
            f"books must be an iterable of mappings or objects, got {type(books).__name__}"
        ) from None

    results: list[OfferSpreadEfficiency] = []
    seen: set[str] = set()
    for index, book in enumerate(items):
        if book is None or isinstance(book, (str, bytes, bytearray, int, float, complex, Decimal)):
            raise TypeError(f"book {index} must be a mapping or object, got {type(book).__name__}")
        book_id = _book_id(book, index)
        if book_id in seen:
            raise ValueError(f"book {index}: duplicate book_id {book_id!r}")
        seen.add(book_id)
        offers = _offers(book, index)
        accepted = _price(_field(book, "accepted_price", index), "accepted_price", index)
        best = min(offers)
        if accepted < best:
            raise ValueError(
                f"book {index}: accepted_price {accepted} is below the best offer {best}"
            )
        results.append(
            OfferSpreadEfficiency(
                book_id=book_id,
                offer_count=len(offers),
                best_offer=best,
                accepted_price=accepted,
                spread=_EXACT.subtract(accepted, best),
                efficiency_ratio=None if best == 0 else _DIVIDE.divide(accepted, best),
            )
        )
    return results


def _field(book: Any, name: str, index: int) -> Any:
    value = book.get(name, _MISSING) if isinstance(book, Mapping) else getattr(book, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"book {index}: missing required field {name!r}")
    return value


def _book_id(book: Any, index: int) -> str:
    value = _field(book, "book_id", index)
    if not isinstance(value, str):
        raise TypeError(f"book {index}: book_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"book {index}: book_id must be a non-empty string")
    return value


def _offers(book: Any, index: int) -> list[Decimal]:
    value = _field(book, "offers", index)
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"book {index}: offers must be an iterable of prices, got {type(value).__name__}")
    offers = [_price(offer, "offers", index) for offer in value]
    if not offers:
        raise ValueError(f"book {index}: offers must not be empty")
    return offers


def _price(value: Any, name: str, index: int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"book {index}: {name} prices must be numbers, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"book {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    price = Decimal(value)
    if not price.is_finite():
        raise ValueError(f"book {index}: {name} must be finite, got {value!r}")
    if price < 0:
        raise ValueError(f"book {index}: {name} must be non-negative, got {value!r}")
    # Normalize signed zeros so -0 and 0 report identically.
    return _ZERO if price == 0 else price
