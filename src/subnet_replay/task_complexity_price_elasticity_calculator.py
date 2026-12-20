"""Price elasticity of demand across task-complexity buckets (pure stdlib).

Each *observation* is one awarded job: a task-complexity bucket, the price
that was awarded and the quantity of work awarded at that price.

Observations
------------
``observations`` is any ordered iterable whose items are mappings or objects
exposing the fields below.  A field is read from a mapping key or, failing
that, from an attribute of the same name.  Any other keys (for example
private bid metadata) are ignored and never reach the result.  Inputs are
never mutated.  Observations may be given in any order; buckets are reported
in the order in which they are first seen.

``complexity_bucket`` (required)
    Non-empty, non-blank string naming the task-complexity bucket.
    Surrounding whitespace is stripped; names are case-sensitive.
    ``task_complexity`` is accepted as an alias when ``complexity_bucket`` is
    absent.  Observations of the same bucket are pooled.
``price`` (required)
    Finite, strictly positive awarded price: ``int``, ``float`` or
    ``Decimal``.  Floats are converted through their shortest ``repr`` so
    ``0.1`` is exactly ``Decimal("0.1")``.  A zero or negative price is
    rejected because the log-log elasticity is undefined there.
``quantity`` (required)
    Finite, strictly positive awarded quantity: ``int``, ``float`` or
    ``Decimal`` (``bool`` rejected), converted like ``price``.  A zero
    quantity is rejected because it contributes no demand observation.
``total_price`` (optional)
    ``True`` when ``price`` is the total paid for the ``quantity`` units
    awarded rather than a per-unit price.  Defaults to ``False``: ``price``
    is then already the per-unit price and the observation pairs
    ``ln(price)`` with ``ln(quantity)``.  A total-price observation pairs its
    per-unit price ``ln(price / quantity)`` with ``ln(quantity)``, so its
    elasticity is measured against the price actually paid for one unit.
``period`` (optional)
    Non-empty string naming the observation period; a non-bool integer is
    read as its string and a missing or ``None`` period is ignored.
``period_start`` / ``period_end`` (optional)
    Period names accepted alongside ``period``.  The bucket's
    ``period_start`` is the earliest period (by string order) any of its
    observations states and ``period_end`` the latest; both are ``None``
    when no observation states a period.

Elasticity
----------
Price elasticity of demand is the log-log slope: the proportional change in
quantity demanded per proportional change in price.  For a bucket's
observations ``i`` the paired log terms ``x_i = ln(per_unit_price_i)`` and
``y_i = ln(quantity_i)`` give the ordinary least-squares slope of ``y`` on
``x``::

    elasticity = sum((x_i - mean(x)) * (y_i - mean(y)))
                 / sum((x_i - mean(x)) ** 2)

At least two observations at distinct per-unit prices are needed for a
slope.  A bucket whose observations all share one per-unit price -- including
several total-price observations whose per-unit prices coincide -- is
*unidentified* and reports ``None`` for every elasticity field.  A flat
series (every observation at one quantity) has elasticity exactly
``Decimal(0)``.

Each logarithm is taken in a local decimal context of :data:`LOG_PRECISION`
significant digits (widened for prices or quantities with more digits) and
the least-squares fit is evaluated exactly with :class:`~fractions.Fraction`
over those :class:`~decimal.Decimal` logs.  When both log terms form a
proportional series of three or more distinct per-unit prices -- the terms
of every observation are integer powers of one common positive rational
base -- the slope is exactly the ratio of the two integer step ratios, so a
constant-elasticity series such as unit prices ``1, 2, 4, 8`` with quantities
``100, 50, 25, 12.5`` reports exactly ``-1`` rather than a logarithm rounding
residual.  Otherwise a non-degenerate elasticity is rounded once, half-even,
to :data:`ELASTICITY_PLACES` decimal places.  Results never depend on the
caller's global decimal context and never depend on observation order.

The result
----------
:func:`calculatePriceElasticity` returns one immutable
:class:`PriceElasticityRecord` per bucket, in first-seen order.  An empty
``observations`` yields an empty list.

``elasticity``
    The log-log slope (``None`` when unidentified).  Negative values are
    demand that rises as the price falls; ``0`` is perfectly inelastic demand.
``elasticity_magnitude``
    ``abs(elasticity)``.
``demand_class``
    :data:`DEMAND_ELASTIC`, :data:`DEMAND_UNITARY` or :data:`DEMAND_INELASTIC`
    by the magnitude of ``elasticity``, or ``None`` when unidentified.
``observation_count``
    Number of observations pooled in the bucket.
``distinct_price_count``
    Number of distinct awarded prices seen in the bucket.
``min_price`` / ``max_price`` / ``total_quantity``
    Exact extremes and the exact sum of the awarded quantities (sums of
    decimals are exact, so ``0.1 + 0.2`` is ``0.3``).
``period_start`` / ``period_end``
    Earliest and latest period (by string order) stated by the bucket's
    observations, or ``None`` when none states one.

Raises :class:`TypeError` when ``observations`` is not an ordered iterable
of mappings or objects (sets, frozensets, strings and mappings are
rejected), when an observation is not a mapping or object, or when a field
has the wrong type; raises :class:`ValueError` for a missing or blank bucket
name, a non-finite or non-positive price or quantity, or a blank period.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction
from typing import Any

__all__ = [
    "BUCKET_FIELDS",
    "DEMAND_ELASTIC",
    "DEMAND_INELASTIC",
    "DEMAND_UNITARY",
    "ELASTICITY_PLACES",
    "LOG_PRECISION",
    "ROUNDING",
    "PriceElasticityRecord",
    "calculatePriceElasticity",
    "calculate_price_elasticity",
]

#: Decimal places kept for a non-degenerate elasticity.
ELASTICITY_PLACES = 12
#: Significant digits kept for each decimal logarithm used in the fit.
LOG_PRECISION = 60
#: Rounding mode applied to the reported elasticity.
ROUNDING = ROUND_HALF_EVEN
#: Demand is elastic: ``abs(elasticity) > 1``.
DEMAND_ELASTIC = "elastic"
#: Demand is unit elastic: ``abs(elasticity) == 1``.
DEMAND_UNITARY = "unitary"
#: Demand is inelastic: ``abs(elasticity) < 1``.
DEMAND_INELASTIC = "inelastic"
#: Bucket keys searched, in order, for the bucket name.
BUCKET_FIELDS = ("complexity_bucket", "task_complexity")

_MISSING = object()
_ZERO = Decimal(0)
_SCALARS = (str, bytes, bytearray, bool, int, float, complex, Decimal)
#: Unordered collections are rejected: they cannot define a bucket order.
_UNORDERED = (set, frozenset)
#: Largest step count searched when a series is tested for a power-law base.
_MAX_POWER_DEGREE = 1024

#: Context in which decimal additions and comparisons are exact and never
#: overflow, whatever the caller's global decimal context.
_EXACT_CONTEXT = decimal.Context(
    prec=decimal.MAX_PREC,
    rounding=ROUNDING,
    Emin=decimal.MIN_EMIN,
    Emax=decimal.MAX_EMAX,
)
_QUANTUM = Decimal(1).scaleb(-ELASTICITY_PLACES)


# --- public records ---------------------------------------------------------


@dataclass(frozen=True)
class PriceElasticityRecord:
    """Price elasticity of demand for one task-complexity bucket."""

    complexity_bucket: str
    observation_count: int
    distinct_price_count: int
    min_price: Decimal
    max_price: Decimal
    total_quantity: Decimal
    period_start: str | None
    period_end: str | None
    elasticity: Decimal | None
    elasticity_magnitude: Decimal | None
    demand_class: str | None

    @property
    def bucket(self) -> str:
        """Alias of :attr:`complexity_bucket`."""
        return self.complexity_bucket

    @property
    def identified(self) -> bool:
        """True when the bucket has at least two observations at distinct prices."""
        return self.elasticity is not None

    @property
    def elastic(self) -> bool:
        """True when demand is elastic (``abs(elasticity) > 1``)."""
        return self.demand_class == DEMAND_ELASTIC

    @property
    def unitary(self) -> bool:
        """True when demand is unit elastic (``abs(elasticity) == 1``)."""
        return self.demand_class == DEMAND_UNITARY

    @property
    def inelastic(self) -> bool:
        """True when demand is inelastic (``abs(elasticity) < 1``)."""
        return self.demand_class == DEMAND_INELASTIC

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dict with a fixed key order."""
        return {
            "complexity_bucket": self.complexity_bucket,
            "observation_count": self.observation_count,
            "distinct_price_count": self.distinct_price_count,
            "min_price": float(self.min_price),
            "max_price": float(self.max_price),
            "total_quantity": float(self.total_quantity),
            "period_start": self.period_start,
            "period_end": self.period_end,
            "elasticity": _plain(self.elasticity),
            "elasticity_magnitude": _plain(self.elasticity_magnitude),
            "demand_class": self.demand_class,
        }


@dataclass(frozen=True)
class _Observation:
    bucket: str
    price: Decimal
    quantity: Decimal
    total_price: bool
    periods: tuple[str, ...]


def calculatePriceElasticity(observations: Iterable[Any]) -> list[PriceElasticityRecord]:
    """Return one :class:`PriceElasticityRecord` per task-complexity bucket.

    Records are returned in the first-seen order of their bucket; an empty
    ``observations`` yields an empty list.  See the module docstring for the
    input fields and the elasticity formula.

    Raises :class:`TypeError` when ``observations`` is not an ordered iterable
    of mappings or objects (sets, strings and mappings are rejected), when an
    observation is not a mapping or object, or when a field has the wrong
    type, and :class:`ValueError` for a missing or blank bucket name, a
    non-finite or non-positive price or quantity, or a blank period.
    """
    if observations is None or isinstance(observations, (str, bytes, bytearray, Mapping, _UNORDERED)):
        raise TypeError(
            f"observations must be an ordered iterable of mappings or objects, got {type(observations).__name__}"
        )
    try:
        items = list(observations)
    except TypeError:
        raise TypeError(
            f"observations must be an ordered iterable of mappings or objects, got {type(observations).__name__}"
        ) from None

    buckets: dict[str, list[_Observation]] = {}
    for index, entry in enumerate(items):
        observation = _observation(entry, index)
        buckets.setdefault(observation.bucket, []).append(observation)
    return [_record(bucket, rows) for bucket, rows in buckets.items()]


#: Snake-case alias for :func:`calculatePriceElasticity`.
calculate_price_elasticity = calculatePriceElasticity


# --- input parsing ----------------------------------------------------------


def _observation(entry: Any, index: int) -> _Observation:
    if entry is None or isinstance(entry, _SCALARS):
        raise TypeError(f"observation {index} must be a mapping or object, got {type(entry).__name__}")
    where = f"observation {index}"
    bucket = _bucket(entry, where)
    where = f"observation {index} ({bucket!r})"
    return _Observation(
        bucket=bucket,
        price=_positive(_field(entry, "price", where), "price", where),
        quantity=_positive(_field(entry, "quantity", where), "quantity", where),
        total_price=_flag(entry, "total_price", where),
        periods=_periods(entry, where),
    )


def _present(entry: Any, name: str) -> Any:
    """Field value, or ``_MISSING`` when it is absent or ``None``."""
    value = entry.get(name, _MISSING) if isinstance(entry, Mapping) else getattr(entry, name, _MISSING)
    return _MISSING if value is None else value


def _field(entry: Any, name: str, where: str) -> Any:
    value = _present(entry, name)
    if value is _MISSING:
        raise ValueError(f"{where}: missing required field {name!r}")
    return value


def _bucket(entry: Any, where: str) -> str:
    name = next((field for field in BUCKET_FIELDS if _present(entry, field) is not _MISSING), None)
    if name is None:
        raise ValueError(f"{where}: missing required field 'complexity_bucket'")
    value = _field(entry, name, where)
    if not isinstance(value, str):
        raise TypeError(f"{where}: {name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{where}: {name} must be a non-empty string")
    return value.strip()


def _positive(value: Any, name: str, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{where}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{where}: {name} must be finite, got {value!r}")
    if number <= 0:
        raise ValueError(f"{where}: {name} must be positive, got {value!r}")
    return number


def _flag(entry: Any, name: str, where: str) -> bool:
    value = _present(entry, name)
    if value is _MISSING:
        return False
    if not isinstance(value, bool):
        raise TypeError(f"{where}: {name} must be true or false, got {type(value).__name__}")
    return value


def _periods(entry: Any, where: str) -> tuple[str, ...]:
    """Period names stated by one observation, in field order."""
    stated: list[str] = []
    for name in ("period_start", "period", "period_end"):
        value = _present(entry, name)
        if value is _MISSING:
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str):
            raise TypeError(f"{where}: {name} must be a non-empty string, got {type(value).__name__}")
        if not value.strip():
            raise ValueError(f"{where}: {name} must be a non-empty string")
        stated.append(value)
    return tuple(stated)


# --- per-bucket calculation -------------------------------------------------


def _record(bucket: str, rows: list[_Observation]) -> PriceElasticityRecord:
    distinct = sorted({row.price for row in rows})
    elasticity = _elasticity(rows)
    magnitude = None if elasticity is None else _magnitude(elasticity)
    periods = [period for row in rows for period in row.periods]
    return PriceElasticityRecord(
        complexity_bucket=bucket,
        observation_count=len(rows),
        distinct_price_count=len(distinct),
        min_price=distinct[0],
        max_price=distinct[-1],
        total_quantity=_sum(rows),
        period_start=min(periods) if periods else None,
        period_end=max(periods) if periods else None,
        elasticity=elasticity,
        elasticity_magnitude=magnitude,
        demand_class=None if magnitude is None else _demand_class(magnitude),
    )


def _sum(rows: list[_Observation]) -> Decimal:
    """Exact sum of the awarded quantities, independent of the global decimal context."""
    total = _ZERO
    for row in rows:
        total = _EXACT_CONTEXT.add(total, row.quantity)
    return total


def _demand_class(magnitude: Decimal) -> str:
    if magnitude > 1:
        return DEMAND_ELASTIC
    if magnitude < 1:
        return DEMAND_INELASTIC
    return DEMAND_UNITARY


def _magnitude(value: Decimal) -> Decimal:
    """``abs(value)`` without consulting the caller's decimal context."""
    return value if value >= 0 else _EXACT_CONTEXT.minus(value)


def _log_terms(row: _Observation) -> tuple[Fraction, Fraction]:
    """The paired log terms ``(x, y)`` of one observation, as positive rationals.

    ``total_price=False`` (the default)
        ``price`` is a per-unit price: ``x = price`` and ``y = quantity``.
    ``total_price=True``
        ``price`` is the total paid for ``quantity`` units: ``x`` is the
        per-unit price ``price / quantity`` and ``y = quantity``.
    """
    price = Fraction(row.price)
    quantity = Fraction(row.quantity)
    if row.total_price:
        return price / quantity, quantity
    return price, quantity


def _elasticity(rows: list[_Observation]) -> Decimal | None:
    """Least-squares slope of the log terms over ``rows``, or ``None``."""
    terms = [_log_terms(row) for row in rows]
    if len(terms) < 2:
        return None
    xs = [x for x, _ in terms]
    ys = [y for _, y in terms]
    if len(set(xs)) < 2:
        # Every observation is at one per-unit price: the slope is undefined.
        return None
    if len(set(ys)) == 1:
        # Every observation awards the same quantity: perfectly flat demand.
        return _ZERO
    exact = _exact_slope(xs, ys)
    if exact is not None:
        return _rounded(exact)

    log_x = [Fraction(_ln(value)) for value in xs]
    log_y = [Fraction(_ln(value)) for value in ys]
    count = len(terms)
    sum_x = sum(log_x, Fraction(0))
    sum_y = sum(log_y, Fraction(0))
    sum_xx = sum((value * value for value in log_x), Fraction(0))
    sum_xy = sum((a * b for a, b in zip(log_x, log_y)), Fraction(0))
    denominator = count * sum_xx - sum_x * sum_x
    if denominator == 0:
        return None
    return _rounded(Fraction(count * sum_xy - sum_x * sum_y, 1) / denominator)


def _ln(value: Fraction) -> Decimal:
    """``ln(value)`` for a positive rational, in a local :data:`LOG_PRECISION` context.

    When the numerator or denominator is wider than :data:`LOG_PRECISION`
    digits the context is widened by the excess so that values that differ
    only in their last digits still produce distinct logarithms.
    """
    if value == 1:
        return _ZERO
    precision = LOG_PRECISION + max(_digits(value.numerator), _digits(value.denominator))
    context = decimal.Context(prec=precision, rounding=ROUNDING, Emin=decimal.MIN_EMIN, Emax=decimal.MAX_EMAX)
    with decimal.localcontext(context):
        return Decimal(value.numerator).ln() - Decimal(value.denominator).ln()


def _digits(value: int) -> int:
    """Number of decimal digits of a positive integer."""
    return value.bit_length() * 30103 // 100000 + 1


def _exact_slope(xs: list[Fraction], ys: list[Fraction]) -> Fraction | None:
    """Slope when both terms are integer steps of one common rational base.

    For a constant-elasticity series every observation pairs
    ``a * base ** i`` with ``b * base ** j`` for one positive rational
    ``base`` and integer steps ``i`` and ``j``.  The least-squares slope of
    ``ln(y)`` on ``ln(x)`` is then exactly the ratio ``j / i``.  Returns
    ``None`` when that step ratio is not the same for every distinct pair of
    observations, leaving the logarithm fit to decide.
    """
    if len(set(xs)) < 3:
        return None
    x_steps = _power_steps(xs)
    if x_steps is None:
        return None
    x_base, x_exponents = x_steps
    y_steps = _power_steps(ys, x_base)
    if y_steps is None:
        return None
    _, y_exponents = y_steps
    return _common_ratio(x_exponents, y_exponents)


def _power_steps(values: list[Fraction], base: Fraction | None = None) -> tuple[Fraction, list[int]] | None:
    """``(base, steps)`` with ``values[i] == c * base ** steps[i]``, or ``None``.

    ``base`` is the smallest rational ``> 1`` that generates the distinct
    values: the ratio of the largest value to the smallest one is a rational
    power of ``base`` with no smaller such power.
    """
    distinct = sorted(set(values))
    if len(distinct) < 2:
        return None
    if base is None:
        base = _power_base(distinct[0], distinct[-1])
        if base is None:
            return None
    elif base <= 1:
        return None
    anchor = distinct[0]
    steps: list[int] = []
    for value in values:
        index = _power_index(base, value / anchor)
        if index is None:
            return None
        steps.append(index)
    return base, steps


def _power_base(low: Fraction, high: Fraction) -> Fraction | None:
    """Reduced rational ``base`` with ``base ** k == high / low`` for some ``k``.

    The largest ``k`` up to :data:`_MAX_POWER_DEGREE` whose exact integer
    roots of the ratio's numerator and denominator both exist gives the
    smallest base: ``ratio`` reduced by its greatest common power.  When no
    such degree exists the ratio itself is returned so step alignment can
    still accept a base that appears directly in the data.
    """
    ratio = high / low
    if ratio <= 1:
        return None
    for degree in range(_MAX_POWER_DEGREE, 1, -1):
        numerator = _integer_root(ratio.numerator, degree)
        if numerator is None:
            continue
        denominator = _integer_root(ratio.denominator, degree)
        if denominator is None:
            continue
        return Fraction(numerator, denominator)
    return ratio


def _integer_root(value: int, degree: int) -> int | None:
    """Exact ``degree``-th root of a positive integer, or ``None``."""
    if degree == 1 or value == 1:
        return value
    root = 1 << ((value.bit_length() + degree - 1) // degree)
    while True:
        next_root = ((degree - 1) * root + value // root ** (degree - 1)) // degree
        if next_root >= root:
            break
        root = next_root
    return root if root ** degree == value else None


def _power_index(base: Fraction, ratio: Fraction) -> int | None:
    """Integer ``k`` with ``base ** k == ratio``, or ``None``."""
    if ratio == 1:
        return 0
    if (ratio > 1) != (base > 1):
        return None
    current = Fraction(1)
    for step in range(1, _MAX_POWER_DEGREE + 1):
        current = current * base if base > 1 else current / base
        if current == ratio:
            return step
        if (current > ratio) == (base > 1):
            return None
    return None


def _common_ratio(x_steps: list[int], y_steps: list[int]) -> Fraction | None:
    """The slope ``dy / dx`` when ``y`` increases by a fixed multiple of ``x``.

    Every pair of observations must show the same ratio of step changes;
    otherwise the series is not linear in its log terms and ``None`` is
    returned so the least-squares fit decides.
    """
    pairs = sorted(set(zip(x_steps, y_steps)))
    if len(pairs) < 2:
        return None
    anchor_x, anchor_y = pairs[0]
    slope: Fraction | None = None
    for x_step, y_step in pairs[1:]:
        dx = x_step - anchor_x
        dy = y_step - anchor_y
        if dx == 0:
            return None
        ratio = Fraction(dy, dx)
        if slope is None:
            slope = ratio
        elif slope != ratio:
            return None
    return slope


def _rounded(slope: Fraction) -> Decimal:
    """Round an exact slope half-even to :data:`ELASTICITY_PLACES` decimal places."""
    if slope == 0:
        return _ZERO
    # Size the context from the slope's magnitude so neither a huge nor a tiny
    # slope overflows ``quantize``; the division keeps many guard digits.
    digits = abs(slope.numerator).bit_length() - abs(slope.denominator).bit_length()
    magnitude = max(0, digits * 30103 // 100000 + 2)
    precision = ELASTICITY_PLACES * 2 + 16 + magnitude
    context = decimal.Context(prec=precision, rounding=ROUNDING, Emin=decimal.MIN_EMIN, Emax=decimal.MAX_EMAX)
    with decimal.localcontext(context):
        exact = Decimal(slope.numerator) / Decimal(slope.denominator)
        rounded = exact.quantize(_QUANTUM, rounding=ROUNDING)
    return _ZERO if rounded == 0 else rounded


def _plain(value: Decimal | None) -> float | None:
    return None if value is None else float(value)
