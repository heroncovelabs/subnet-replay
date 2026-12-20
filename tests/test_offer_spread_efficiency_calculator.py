import dataclasses
import decimal
import inspect
from decimal import Decimal

import pytest

from subnet_replay.offer_spread_efficiency_calculator import (
    DIVISION_PRECISION,
    OfferSpreadEfficiency,
    calculateOfferSpreadEfficiency,
)


def book(book_id, offers, accepted):
    return {"book_id": book_id, "offers": offers, "accepted_price": accepted}


class Book:
    def __init__(self, book_id, offers, accepted_price, **extra):
        self.book_id = book_id
        self.offers = offers
        self.accepted_price = accepted_price
        self.__dict__.update(extra)


def test_happy_path_reports_best_offer_spread_and_ratio():
    rows = calculateOfferSpreadEfficiency(
        [
            book("best", [12, 10, 15], 10),
            book("worse", [8, 10, 12], 12),
            book("single", [5], 5),
        ]
    )
    assert rows == [
        OfferSpreadEfficiency("best", 3, Decimal(10), Decimal(10), Decimal(0), Decimal(1)),
        OfferSpreadEfficiency("worse", 3, Decimal(8), Decimal(12), Decimal(4), Decimal("1.5")),
        OfferSpreadEfficiency("single", 1, Decimal(5), Decimal(5), Decimal(0), Decimal(1)),
    ]


def test_accepted_price_need_not_be_one_of_the_offers():
    [row] = calculateOfferSpreadEfficiency([book("a", [4, 6], 5)])
    assert row.spread == Decimal(1)
    assert row.efficiency_ratio == Decimal("1.25")


def test_ratio_is_divided_at_bounded_precision():
    assert DIVISION_PRECISION == 28
    [row] = calculateOfferSpreadEfficiency([book("a", [3], 4)])
    assert row.efficiency_ratio == Decimal("1.333333333333333333333333333")


def test_floats_convert_through_shortest_repr():
    [row] = calculateOfferSpreadEfficiency([book("a", [0.3, 0.1], 0.2)])
    assert row.best_offer == Decimal("0.1")
    assert row.accepted_price == Decimal("0.2")
    assert row.spread == Decimal("0.1")
    assert row.efficiency_ratio == Decimal(2)


def test_zero_best_offer_has_no_ratio():
    rows = calculateOfferSpreadEfficiency([book("free", [0, 3], 0), book("paid", [Decimal("-0"), 2], 2)])
    assert rows[0].best_offer == 0 and rows[0].spread == 0
    assert rows[0].efficiency_ratio is None
    assert rows[1].spread == Decimal(2)
    assert rows[1].efficiency_ratio is None


def test_results_ignore_global_decimal_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        [row] = calculateOfferSpreadEfficiency(
            [book("big", [Decimal("12345678901234567890")], Decimal("12345678901234567891"))]
        )
    assert row.spread == Decimal(1)
    assert row.efficiency_ratio == Decimal("1.000000000000000000081000001")


def test_object_books_generators_and_extra_fields():
    rows = calculateOfferSpreadEfficiency(
        iter([Book("obj", (p for p in (7, 9)), 9, note="ignored"), {**book("map", [2], 2), "x": 1}])
    )
    assert [r.book_id for r in rows] == ["obj", "map"]
    assert rows[0].offer_count == 2 and rows[0].spread == Decimal(2)
    assert all(not hasattr(r, "note") and not hasattr(r, "x") for r in rows)


def test_empty_input_returns_empty_list():
    assert calculateOfferSpreadEfficiency([]) == []
    assert calculateOfferSpreadEfficiency(()) == []


def test_results_are_frozen_and_deterministic():
    books = [book("a", [3, 1, 2], 2), book("b", [5, 5], 5)]
    first = calculateOfferSpreadEfficiency(books)
    assert first == calculateOfferSpreadEfficiency(books)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first[0].spread = Decimal(0)


def test_module_exports_and_uses_only_standard_library():
    from subnet_replay import offer_spread_efficiency_calculator as module

    assert module.__all__ == ["DIVISION_PRECISION", "OfferSpreadEfficiency", "calculateOfferSpreadEfficiency"]
    assert list(inspect.signature(calculateOfferSpreadEfficiency).parameters) == ["books"]
    imports = {
        line.split()[1].split(".")[0]
        for line in inspect.getsource(module).splitlines()
        if line.startswith(("import ", "from "))
    }
    assert imports == {"__future__", "decimal", "math", "collections", "dataclasses", "typing"}


@pytest.mark.parametrize("books", [None, 42, "books", b"x", {"book_id": "a"}])
def test_invalid_books_container_is_type_error(books):
    with pytest.raises(TypeError, match="books must be an iterable"):
        calculateOfferSpreadEfficiency(books)


@pytest.mark.parametrize("entry", [None, 3, "text", 1.5, Decimal(1)])
def test_book_that_is_not_mapping_or_object_is_type_error(entry):
    with pytest.raises(TypeError, match="must be a mapping or object"):
        calculateOfferSpreadEfficiency([entry])


@pytest.mark.parametrize("field", ["book_id", "offers", "accepted_price"])
def test_missing_fields_raise_value_error(field):
    entry = book("a", [1], 1)
    del entry[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        calculateOfferSpreadEfficiency([entry])


@pytest.mark.parametrize("book_id, error", [("", ValueError), ("  ", ValueError), (5, TypeError), (None, TypeError)])
def test_invalid_book_ids_are_rejected(book_id, error):
    with pytest.raises(error, match="book_id"):
        calculateOfferSpreadEfficiency([book(book_id, [1], 1)])


def test_duplicate_book_ids_raise_value_error():
    with pytest.raises(ValueError, match="duplicate book_id 'a'"):
        calculateOfferSpreadEfficiency([book("a", [1], 1), book("a", [2], 2)])


def test_empty_offers_raise_value_error():
    with pytest.raises(ValueError, match="offers must not be empty"):
        calculateOfferSpreadEfficiency([book("a", [], 1)])


@pytest.mark.parametrize("offers", [None, 5, "12", {"p": 1}])
def test_offers_that_are_not_an_iterable_of_prices_are_type_errors(offers):
    with pytest.raises(TypeError, match="offers"):
        calculateOfferSpreadEfficiency([book("a", offers, 1)])


@pytest.mark.parametrize("bad", ["1", None, True, [1]])
@pytest.mark.parametrize("field", ["offers", "accepted_price"])
def test_non_numeric_prices_are_type_errors(field, bad):
    entry = book("a", [1, bad] if field == "offers" else [1], bad if field == "accepted_price" else 1)
    with pytest.raises(TypeError, match=field):
        calculateOfferSpreadEfficiency([entry])


@pytest.mark.parametrize(
    "bad",
    [-1, -0.5, Decimal("-0.01"), float("nan"), float("inf"), Decimal("NaN"), Decimal("sNaN"), Decimal("-Infinity")],
)
@pytest.mark.parametrize("field", ["offers", "accepted_price"])
def test_negative_or_non_finite_prices_are_value_errors(field, bad):
    entry = book("a", [1, bad] if field == "offers" else [1], bad if field == "accepted_price" else 1)
    with pytest.raises(ValueError, match=field):
        calculateOfferSpreadEfficiency([entry])


def test_accepted_price_below_best_offer_is_rejected():
    with pytest.raises(ValueError, match="below the best offer 10"):
        calculateOfferSpreadEfficiency([book("a", [10, 12], Decimal("9.99"))])
