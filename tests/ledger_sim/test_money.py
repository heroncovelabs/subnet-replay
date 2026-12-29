"""Unit tests for Money fixed-point microdollar primitives (P8-01)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from decimal import Decimal
import math
import pytest

from subnet_replay.ledger_sim.money import CurrencyMismatchError, MAX_MICROS, Money


def test_money_from_usd_rounding_half_even() -> None:
    assert Money.from_usd("1.0000005").micros == 1_000_000
    assert Money.from_usd("1.0000015").micros == 1_000_002
    assert Money.from_usd("1.0000025").micros == 1_000_002
    assert Money.from_usd("1.0000035").micros == 1_000_004
    assert Money.from_usd(Decimal("12.345678")).micros == 12_345_678
    assert Money.from_usd(5).micros == 5_000_000
    assert Money.from_usd(0.1 + 0.2).micros == 300_000


def test_money_rejects_bool_nan_inf_and_bad_types() -> None:
    with pytest.raises(TypeError):
        Money.from_usd(True)
    with pytest.raises(TypeError):
        Money.from_usd(False)
    with pytest.raises(TypeError):
        Money(micros=True)
    with pytest.raises(ValueError):
        Money.from_usd(float("nan"))
    with pytest.raises(ValueError):
        Money.from_usd(float("inf"))
    with pytest.raises(ValueError):
        Money.from_usd(float("-inf"))
    with pytest.raises(ValueError):
        Money.from_usd(Decimal("NaN"))
    with pytest.raises(ValueError):
        Money.from_usd(Decimal("Infinity"))
    with pytest.raises(ValueError):
        Money.from_usd("not-a-number")
    with pytest.raises(ValueError):
        Money.from_usd("")


def test_money_zero_str_and_dict_roundtrip() -> None:
    z = Money.zero()
    assert z == Money(0, "USD")
    assert z.to_usd_str() == "0.000000"

    neg = Money.from_usd("-0.000001")
    assert neg.to_usd_str() == "-0.000001"
    assert Money.from_usd(neg.to_usd_str()) == neg

    eur = Money.from_usd("42.5", currency="EUR")
    d = eur.to_dict()
    assert d == {"micros": 42_500_000, "currency": "EUR"}
    assert Money.from_dict(d) == eur


def test_money_arithmetic_comparisons_and_immutability() -> None:
    a = Money.from_usd("10.25")
    b = Money.from_usd("2.75")
    assert a + b == Money.from_usd("13.00")
    assert a - b == Money.from_usd("7.50")
    assert -b == Money.from_usd("-2.75")
    assert abs(-b) == b
    assert b < a
    assert b <= a
    assert a > b
    assert a >= b
    assert a >= Money.from_usd("10.25")

    with pytest.raises(FrozenInstanceError):
        a.micros = 0  # type: ignore[misc]


def test_money_currency_mismatch_and_overflow() -> None:
    usd = Money.from_usd("1.00", currency="USD")
    eur = Money.from_usd("1.00", currency="EUR")

    with pytest.raises(CurrencyMismatchError):
        _ = usd + eur
    with pytest.raises(CurrencyMismatchError):
        _ = usd - eur
    with pytest.raises(CurrencyMismatchError):
        _ = usd < eur
    with pytest.raises(CurrencyMismatchError):
        _ = usd <= eur
    with pytest.raises(CurrencyMismatchError):
        _ = usd > eur
    with pytest.raises(CurrencyMismatchError):
        _ = usd >= eur

    assert Money(MAX_MICROS).micros == MAX_MICROS
    assert Money(-MAX_MICROS).micros == -MAX_MICROS
    with pytest.raises(OverflowError):
        Money(MAX_MICROS + 1)
    with pytest.raises(OverflowError):
        Money(-MAX_MICROS - 1)
    with pytest.raises(OverflowError):
        _ = Money(MAX_MICROS) + Money(1)
    with pytest.raises(OverflowError):
        _ = Money(-MAX_MICROS) - Money(1)
    with pytest.raises(OverflowError):
        Money.from_usd(Decimal(10**9 + 1))
    assert not math.isnan(float(Money(1).to_usd_str()))
