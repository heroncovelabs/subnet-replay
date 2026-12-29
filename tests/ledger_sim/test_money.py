import dataclasses
from decimal import Decimal

import pytest

from subnet_replay.ledger_sim.money import CurrencyMismatchError, Money

LIMIT = 10**15


# --- construction -----------------------------------------------------------


def test_defaults_to_usd():
    m = Money(5)
    assert m.micros == 5 and m.currency == "USD"


def test_is_frozen():
    m = Money(1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.micros = 2


def test_is_hashable_and_equal_by_value():
    assert Money(1, "EUR") == Money(1, "EUR")
    assert Money(1, "EUR") != Money(1, "USD")
    assert len({Money(1), Money(1), Money(2)}) == 2


@pytest.mark.parametrize("micros", [True, False, 1.0, Decimal(1), "1", None])
def test_rejects_non_int_micros(micros):
    with pytest.raises(TypeError):
        Money(micros)


@pytest.mark.parametrize("currency", ["usd", "Usd", "US", "USDT", "", "US1", "USD\n", " USD", 840, None])
def test_rejects_bad_currency(currency):
    with pytest.raises(ValueError):
        Money(1, currency)


@pytest.mark.parametrize("micros", [LIMIT, -LIMIT, 0])
def test_accepts_bounds(micros):
    assert Money(micros).micros == micros


@pytest.mark.parametrize("micros", [LIMIT + 1, -LIMIT - 1])
def test_rejects_out_of_bounds(micros):
    with pytest.raises(OverflowError):
        Money(micros)


def test_zero():
    assert Money.zero() == Money(0, "USD")
    assert Money.zero("EUR") == Money(0, "EUR")


# --- from_usd ---------------------------------------------------------------


@pytest.mark.parametrize(
    "amount, micros",
    [
        (1, 1_000_000),
        (-2, -2_000_000),
        (Decimal("1.234567"), 1_234_567),
        ("0.000001", 1),
        ("-12.5", -12_500_000),
        ("+3", 3_000_000),
        (0.1, 100_000),
        (1.1, 1_100_000),
        (-0.0, 0),
        ("1000000000", LIMIT),
        ("-1000000000.000000", -LIMIT),
    ],
)
def test_from_usd_parses(amount, micros):
    assert Money.from_usd(amount).micros == micros


@pytest.mark.parametrize(
    "amount, micros",
    [
        ("0.0000005", 0),
        ("0.0000015", 2),
        ("0.0000025", 2),
        ("-0.0000025", -2),
        ("-0.0000035", -4),
        ("0.00000050000000000000000000000000000001", 1),
        (Decimal("2.5E-6"), 2),
    ],
)
def test_from_usd_rounds_half_to_even(amount, micros):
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
        "NaN",
        "inf",
        "",
        " 1",
        "1 ",
        "1\n",
        "1.",
        ".5",
        "1e3",
        "1_000",
        "$1",
        "--1",
        "1.2.3",
        "0x10",
    ],
)
def test_from_usd_rejects_invalid_values(amount):
    with pytest.raises(ValueError):
        Money.from_usd(amount)


@pytest.mark.parametrize("amount", ["1000000000.000001", "-1000000000.000001", 10**9 + 1, Decimal("1E+100"), Decimal("1E+999999999"), 1e300])
def test_from_usd_overflow(amount):
    with pytest.raises(OverflowError):
        Money.from_usd(amount)


def test_from_usd_rounding_back_into_range():
    assert Money.from_usd("1000000000.0000004").micros == LIMIT


# --- formatting and serialisation ------------------------------------------


@pytest.mark.parametrize(
    "micros, text",
    [
        (0, "0.000000"),
        (1, "0.000001"),
        (-1, "-0.000001"),
        (1_234_567, "1.234567"),
        (-12_500_000, "-12.500000"),
        (LIMIT, "1000000000.000000"),
    ],
)
def test_to_usd_str(micros, text):
    assert Money(micros).to_usd_str() == text
    assert Money.from_usd(text).micros == micros


def test_dict_round_trip():
    m = Money(-42, "EUR")
    assert m.to_dict() == {"micros": -42, "currency": "EUR"}
    assert Money.from_dict(m.to_dict()) == m


@pytest.mark.parametrize(
    "data, exc",
    [
        ([1, "USD"], TypeError),
        ({"micros": 1}, ValueError),
        ({"currency": "USD"}, ValueError),
        ({"micros": 1, "currency": "USD", "extra": 0}, ValueError),
        ({"micros": "1", "currency": "USD"}, TypeError),
        ({"micros": True, "currency": "USD"}, TypeError),
        ({"micros": 1, "currency": "usd"}, ValueError),
        ({"micros": LIMIT + 1, "currency": "USD"}, OverflowError),
    ],
)
def test_from_dict_rejects_invalid(data, exc):
    with pytest.raises(exc):
        Money.from_dict(data)


# --- arithmetic and ordering -------------------------------------------------


def test_add_sub_neg():
    a, b = Money(3), Money(5)
    assert a + b == Money(8)
    assert a - b == Money(-2)
    assert -a == Money(-3)
    assert -Money(0, "EUR") == Money(0, "EUR")


def test_ordering():
    a, b = Money(1), Money(2)
    assert a < b and a <= b and b > a and b >= a
    assert a <= Money(1) and a >= Money(1)
    assert sorted([b, a]) == [a, b]


@pytest.mark.parametrize(
    "op",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a < b,
        lambda a, b: a <= b,
        lambda a, b: a > b,
        lambda a, b: a >= b,
    ],
)
def test_currency_mismatch(op):
    with pytest.raises(CurrencyMismatchError):
        op(Money(1, "USD"), Money(1, "EUR"))


@pytest.mark.parametrize("op", [lambda a: a + 1, lambda a: a - 1, lambda a: a < 1, lambda a: 1 + a])
def test_non_money_operands_rejected(op):
    with pytest.raises(TypeError):
        op(Money(1))


@pytest.mark.parametrize(
    "op",
    [
        lambda: Money(LIMIT) + Money(1),
        lambda: Money(-LIMIT) - Money(1),
        lambda: Money(-LIMIT) + Money(-LIMIT),
    ],
)
def test_arithmetic_overflow(op):
    with pytest.raises(OverflowError):
        op()


def test_arithmetic_at_limit():
    assert Money(LIMIT - 1) + Money(1) == Money(LIMIT)
    assert -Money(LIMIT) == Money(-LIMIT)
