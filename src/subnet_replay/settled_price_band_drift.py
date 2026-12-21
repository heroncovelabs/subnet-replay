"""Track settled-price drift on the public clearing tape (pure stdlib).

For every size class the tracker compares the **coarse median** settled price
of the trailing 24 hour window against that of the trailing 7 day window, both
ending at an explicit ``as_of`` timestamp so results never depend on the wall
clock.

Input settlements
-----------------
``settlements`` is any iterable of mappings or objects exposing the public
clearing-tape fields below.  Only these fields are read; anything else on a
record (for example private repo reserve or margin data) is ignored and can
never reach the report.

``settled_at``
    Finite ``int`` / ``float`` Unix timestamp in seconds.
``size_class``
    Non-empty, non-blank string naming the size class.
``settled_price``
    Finite, non-negative ``int``, ``float`` or ``Decimal``.  Floats are read
    through their shortest ``repr`` so ``0.1`` is exactly ``Decimal("0.1")``.

Windows and medians
-------------------
A settlement falls in a window when ``as_of - length < settled_at <= as_of``,
so the 24 hour window is a subset of the 7 day window.  Settlements outside
the 7 day window (including any after ``as_of``) are ignored.

The median of a window is snapped to the nearest multiple of ``price_step``
(half-up), which keeps the published figure coarse.  A window holding fewer
than ``min_samples`` settlements publishes no median at all, so a single
trade can never be read back from the report.

Drift
-----
``drift`` is ``median_24h - median_7d`` and ``drift_pct`` is that change as a
percentage of ``median_7d`` (quantized to :data:`PERCENT_PLACES` places).
Both are ``None`` when either median is suppressed; ``drift_pct`` is also
``None`` when ``median_7d`` is zero.  ``direction`` is ``"up"``, ``"down"``,
``"flat"`` or ``"insufficient"``.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

__all__ = [
    "DAY_SECONDS",
    "WEEK_SECONDS",
    "PERCENT_PLACES",
    "SizeClassDrift",
    "DriftReport",
    "track_settled_price_drift",
    "render_markdown",
]

DAY_SECONDS = 86_400
WEEK_SECONDS = 7 * DAY_SECONDS
#: Decimal places kept for ``drift_pct``.
PERCENT_PLACES = 2

_FIELDS = ("settled_at", "size_class", "settled_price")
_MISSING = object()
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_PERCENT_QUANTUM = Decimal(1).scaleb(-PERCENT_PLACES)
# A local context keeps results identical whatever the caller's global context.
_CONTEXT = decimal.Context(prec=34, rounding=ROUND_HALF_UP)


def _timestamp(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    amount = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    return amount


def _size_class(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"size_class must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("size_class must be a non-empty string")
    return value


def _read_fields(item: Any, index: int) -> tuple[Any, ...]:
    if isinstance(item, (str, bytes, bytearray, int, float, Decimal, type(None))):
        raise TypeError(
            f"settlement {index} must be a mapping or object, got {type(item).__name__}"
        )
    values = []
    for name in _FIELDS:
        if isinstance(item, Mapping):
            value = item.get(name, _MISSING)
        else:
            value = getattr(item, name, _MISSING)
        if value is _MISSING:
            raise ValueError(f"settlement {index}: missing required field {name!r}")
        values.append(value)
    return tuple(values)


def _parse(item: Any, index: int) -> tuple[float, str, Decimal]:
    raw_at, raw_class, raw_price = _read_fields(item, index)
    try:
        settled_at = _timestamp(raw_at, "settled_at")
        size_class = _size_class(raw_class)
        price = _decimal(raw_price, "settled_price")
    except (TypeError, ValueError) as error:
        raise type(error)(f"settlement {index}: {error}") from None
    if price < _ZERO:
        raise ValueError(f"settlement {index}: settled_price must be non-negative")
    return settled_at, size_class, price


def _coarse_median(prices: list[Decimal], step: Decimal, min_samples: int) -> Decimal | None:
    if len(prices) < min_samples:
        return None
    ordered = sorted(prices)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        median = _CONTEXT.divide(_CONTEXT.add(ordered[middle - 1], ordered[middle]), 2)
    steps = _CONTEXT.to_integral_value(_CONTEXT.divide(median, step))
    return _CONTEXT.multiply(steps, step).quantize(step, context=_CONTEXT)


def _plain(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


@dataclass(frozen=True)
class SizeClassDrift:
    """24 hour vs 7 day coarse median comparison for one size class."""

    size_class: str
    samples_24h: int
    samples_7d: int
    median_24h: Decimal | None
    median_7d: Decimal | None
    drift: Decimal | None
    drift_pct: Decimal | None
    direction: str

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON-friendly mapping of decimal text."""
        return {
            "size_class": self.size_class,
            "samples_24h": self.samples_24h,
            "samples_7d": self.samples_7d,
            "median_24h": _plain(self.median_24h),
            "median_7d": _plain(self.median_7d),
            "drift": _plain(self.drift),
            "drift_pct": _plain(self.drift_pct),
            "direction": self.direction,
        }


@dataclass(frozen=True)
class DriftReport:
    """Per size class drift rows, sorted by ``size_class``."""

    as_of: float
    price_step: Decimal
    min_samples: int
    rows: tuple[SizeClassDrift, ...]

    def by_size_class(self) -> dict[str, SizeClassDrift]:
        """Mapping of ``size_class`` to its row."""
        return {row.size_class: row for row in self.rows}

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-friendly mapping."""
        return {
            "as_of": self.as_of,
            "price_step": _plain(self.price_step),
            "min_samples": self.min_samples,
            "rows": [row.to_dict() for row in self.rows],
        }


def _drift_row(
    size_class: str,
    prices_24h: list[Decimal],
    prices_7d: list[Decimal],
    step: Decimal,
    min_samples: int,
) -> SizeClassDrift:
    median_24h = _coarse_median(prices_24h, step, min_samples)
    median_7d = _coarse_median(prices_7d, step, min_samples)
    drift: Decimal | None = None
    drift_pct: Decimal | None = None
    direction = "insufficient"
    if median_24h is not None and median_7d is not None:
        drift = _CONTEXT.subtract(median_24h, median_7d)
        if median_7d != _ZERO:
            ratio = _CONTEXT.divide(_CONTEXT.multiply(drift, _HUNDRED), median_7d)
            drift_pct = ratio.quantize(_PERCENT_QUANTUM, context=_CONTEXT)
        direction = "up" if drift > _ZERO else "down" if drift < _ZERO else "flat"
    return SizeClassDrift(
        size_class=size_class,
        samples_24h=len(prices_24h),
        samples_7d=len(prices_7d),
        median_24h=median_24h,
        median_7d=median_7d,
        drift=drift,
        drift_pct=drift_pct,
        direction=direction,
    )


def track_settled_price_drift(
    settlements: Iterable[Any],
    as_of: float,
    *,
    price_step: Decimal | int | str = Decimal("0.01"),
    min_samples: int = 3,
) -> DriftReport:
    """Compare 24 hour vs 7 day coarse median settled prices per size class.

    Every size class seen inside the 7 day window gets one row.  Raises
    :class:`TypeError` for wrongly typed arguments or fields and
    :class:`ValueError` for missing fields, blank size classes, negative or
    non-finite prices, a non-finite ``as_of``, a non-positive ``price_step`` or
    ``min_samples`` below one.
    """
    if settlements is None or isinstance(settlements, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"settlements must be an iterable of records, got {type(settlements).__name__}"
        )
    as_of = _timestamp(as_of, "as_of")
    if isinstance(price_step, float):
        raise TypeError("price_step must be a Decimal, int or str, not float")
    if isinstance(price_step, str):
        try:
            price_step = Decimal(price_step)
        except decimal.InvalidOperation:
            raise ValueError(f"price_step is not a number: {price_step!r}") from None
    step = _decimal(price_step, "price_step")
    if step <= _ZERO:
        raise ValueError(f"price_step must be positive, got {price_step!r}")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError(f"min_samples must be an int, got {type(min_samples).__name__}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be at least 1, got {min_samples}")

    windows: dict[str, tuple[list[Decimal], list[Decimal]]] = {}
    for index, item in enumerate(settlements):
        settled_at, size_class, price = _parse(item, index)
        age = as_of - settled_at
        if not 0 <= age < WEEK_SECONDS:
            continue
        prices_24h, prices_7d = windows.setdefault(size_class, ([], []))
        prices_7d.append(price)
        if age < DAY_SECONDS:
            prices_24h.append(price)

    rows = tuple(
        _drift_row(size_class, prices_24h, prices_7d, step, min_samples)
        for size_class, (prices_24h, prices_7d) in sorted(windows.items())
    )
    return DriftReport(as_of=as_of, price_step=step, min_samples=min_samples, rows=rows)


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as public repo Markdown signed by The Ormas team."""
    lines = [
        "# Settled-price band drift (24h vs 7d)",
        "",
        f"Coarse medians snapped to {_plain(report.price_step)}; windows with fewer "
        f"than {report.min_samples} settlements are suppressed.",
        "",
        "| Size class | 24h n | 7d n | 24h median | 7d median | Drift | Drift % | Direction |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report.rows:
        cells = [
            row.size_class,
            str(row.samples_24h),
            str(row.samples_7d),
            _plain(row.median_24h) or "-",
            _plain(row.median_7d) or "-",
            _plain(row.drift) or "-",
            _plain(row.drift_pct) or "-",
            row.direction,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if not report.rows:
        lines.append("| _no settlements in the last 7 days_ | | | | | | | |")
    lines += [
        "",
        "Built from the public repo clearing tape only; no private repo data is read.",
        "",
        "-- The Ormas team",
    ]
    return "\n".join(lines) + "\n"
