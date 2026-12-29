import dataclasses
from decimal import Decimal

import pytest

from subnet_replay.ledger_sim.money import (
    MAX_MICROS,
    CurrencyMismatchError,
    Money,
)


def test_defaults_and_fields():
    m = Money(1_500_000)
    assert m.micros == 1_500_000
    assert m.currency == "USD"
    assert dataclasses.is_dataclass(m)


def test_is_frozen():
    m = Money(1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.micros = 2  # type: ignore[misc]


def test_hashable_and_equality():
    assert Money(5) == Money(5, "USD")
    assert Money(5, "USD") != Money(5, "EUR")
    assert len({Money(5), Money(5), Money(6)}) == 2


@pytest.mark.parametrize("micros", [True, False, 1.0, Decimal("1"), "1", None])
def test_rejects_non_integer_micros(micros):
    with pytest.raises(TypeError):
        Money(micros)


@pytest.mark.parametrize(
    "currency", ["usd", "US", "USDT", "", "U1D", "USD\n", " USD", 840, None]
)
def test_rejects_invalid_currency(currency):
    with pytest.raises(ValueError):
        Money(1, currency)


def test_micros_limit_is_inclusive():
    assert Money(MAX_MICROS).micros == MAX_MICROS
    assert Money(-MAX_MICROS).micros == -MAX_MICROS
    with pytest.raises(OverflowError):
        Money(MAX_MICROS + 1)
    with pytest.raises(OverflowError):
        Money(-MAX_MICROS - 1)


def test_zero():
    assert Money.zero() == Money(0, "USD")
    assert Money.zero("EUR") == Money(0, "EUR")


@pytest.mark.parametrize(
    "amount, micros",
    [
        (1, 1_000_000),
        (-3, -3_000_000),
        ("1.5", 1_500_000),
        ("+2", 2_000_000),
        ("-0.000001", -1),
        (Decimal("12.345678"), 12_345_678),
        (0.1, 100_000),
        (1.1, 1_100_000),
        (-2.5, -2_500_000),
    ],
)
def test_from_usd_parses(amount, micros):
    assert Money.from_usd(amount) == Money(micros)


@pytest.mark.parametrize(
    "amount, micros",
    [
        ("0.0000005", 0),
        ("0.0000015", 2),
        ("0.0000025", 2),
        ("0.0000035", 4),
        ("-0.0000025", -2),
        ("1.00000050000001", 1_000_001),
        (Decimal("0.0000045"), 4),
    ],
)
def test_from_usd_rounds_half_even(amount, micros):
    assert Money.from_usd(amount).micros == micros


def test_from_usd_currency():
    assert Money.from_usd("1", "EUR") == Money(1_000_000, "EUR")
    with pytest.raises(ValueError):
        Money.from_usd("1", "eur")


@pytest.mark.parametrize("amount", [True, False, None, [1], b"1"])
def test_from_usd_rejects_bad_types(amount):
    with pytest.raises(TypeError):
        Money.from_usd(amount)


@pytest.mark.parametrize(
    "amount",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_from_usd_rejects_non_finite(amount):
    with pytest.raises(ValueError):
        Money.from_usd(amount)


@pytest.mark.parametrize(
    "amount",
    [
        "",
        " ",
        "abc",
        "NaN",
        "Infinity",
        "1e3",
        "1.",
        ".5",
        "1_000",
        " 1",
        "1 ",
        "1\n",
        "1.2.3",
        "--1",
        "$1.00",
        "1,000",
        "١",
    ],
)
def test_from_usd_rejects_invalid_strings(amount):
    with pytest.raises(ValueError):
        Money.from_usd(amount)


def test_from_usd_overflow():
    assert Money.from_usd(10**9).micros == MAX_MICROS
    assert Money.from_usd("-1000000000.000000").micros == -MAX_MICROS
    with pytest.raises(OverflowError):
        Money.from_usd("1000000000.000001")
    with pytest.raises(OverflowError):
        Money.from_usd(-(10**9) - 1)
    with pytest.raises(OverflowError):
        Money.from_usd(Decimal("1E+100"))
    with pytest.raises(OverflowError):
        Money.from_usd(1e300)


def test_from_usd_tiny_decimal_rounds_to_zero():
    assert Money.from_usd(Decimal("1E-100")).micros == 0


@pytest.mark.parametrize(
    "micros, text",
    [
        (0, "0.000000"),
        (1, "0.000001"),
        (-1, "-0.000001"),
        (1_500_000, "1.500000"),
        (-12_345_678, "-12.345678"),
        (MAX_MICROS, "1000000000.000000"),
    ],
)
def test_to_usd_str(micros, text):
    m = Money(micros)
    assert m.to_usd_str() == text
    assert Money.from_usd(text) == m


def test_dict_round_trip():
    m = Money(-42, "EUR")
    assert m.to_dict() == {"micros": -42, "currency": "EUR"}
    assert Money.from_dict(m.to_dict()) == m


@pytest.mark.parametrize(
    "data",
    [
        {"micros": 1},
        {"currency": "USD"},
        {"micros": 1, "currency": "USD", "extra": 0},
        {},
    ],
)
def test_from_dict_rejects_wrong_keys(data):
    with pytest.raises(ValueError):
        Money.from_dict(data)


def test_from_dict_validates_values():
    with pytest.raises(TypeError):
        Money.from_dict({"micros": "1", "currency": "USD"})
    with pytest.raises(TypeError):
        Money.from_dict({"micros": True, "currency": "USD"})
    with pytest.raises(ValueError):
        Money.from_dict({"micros": 1, "currency": "usd"})
    with pytest.raises(OverflowError):
        Money.from_dict({"micros": MAX_MICROS + 1, "currency": "USD"})
    with pytest.raises(TypeError):
        Money.from_dict([("micros", 1), ("currency", "USD")])


def test_arithmetic():
    a, b = Money(3_000_000), Money(1_250_000)
    assert a + b == Money(4_250_000)
    assert a - b == Money(1_750_000)
    assert b - a == Money(-1_750_000)
    assert -a == Money(-3_000_000)
    assert -Money(MAX_MICROS) == Money(-MAX_MICROS)
    assert (Money(1, "EUR") + Money(2, "EUR")).currency == "EUR"


def test_arithmetic_overflow():
    with pytest.raises(OverflowError):
        Money(MAX_MICROS) + Money(1)
    with pytest.raises(OverflowError):
        Money(-MAX_MICROS) - Money(1)
    assert Money(MAX_MICROS) + Money(0) == Money(MAX_MICROS)


def test_arithmetic_currency_mismatch():
    usd, eur = Money(1), Money(1, "EUR")
    with pytest.raises(CurrencyMismatchError):
        usd + eur
    with pytest.raises(CurrencyMismatchError):
        usd - eur
    assert issubclass(CurrencyMismatchError, ValueError)


@pytest.mark.parametrize("other", [1, 1.0, Decimal("1"), "1", None])
def test_arithmetic_rejects_non_money(other):
    with pytest.raises(TypeError):
        Money(1) + other
    with pytest.raises(TypeError):
        other + Money(1)
    with pytest.raises(TypeError):
        Money(1) - other
    with pytest.raises(TypeError):
        Money(1) < other


def test_ordering():
    small, big = Money(1), Money(2)
    assert small < big and small <= big and big > small and big >= small
    assert small <= Money(1) and small >= Money(1)
    assert not big < small
    assert sorted([big, small, Money(-5)]) == [Money(-5), small, big]


@pytest.mark.parametrize(
    "compare",
    [
        lambda a, b: a < b,
        lambda a, b: a <= b,
        lambda a, b: a > b,
        lambda a, b: a >= b,
    ],
)
def test_ordering_currency_mismatch(compare):
    with pytest.raises(CurrencyMismatchError):
        compare(Money(1), Money(2, "EUR"))
