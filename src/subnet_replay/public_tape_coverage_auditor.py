"""Clearing-tape cell coverage auditor for task-shape buckets (pure stdlib).

A clearing tape lists cleared tasks. Each task shape is a bucket, and each
``(task_shape, epoch)`` pair with at least one clear is a cell. This Graded
audit reports which buckets are too sparse to judge and the median band
stability of the rest. It is safe to publish from a public repo: it needs
nothing from a private repo, and its output holds no prices.

Input records
-------------
``tape`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. No other field is ever read.

``task_shape``
    Non-empty printable string naming the bucket.
``epoch``
    Non-negative ``int`` epoch index.
``clearing_price``
    Finite, non-negative ``int``, ``float`` or ``Decimal``.

Identical records are separate clears, and records may arrive in any order.

Coverage
--------
A bucket is *sparse* when it has fewer than ``min_clears`` clears or fewer
than ``min_epochs`` cells. Shapes listed in ``expected_shapes`` but absent
from the tape are reported as sparse buckets with zero clears.

Stability
---------
Each cell's band runs from its lowest to its highest clearing price. Buckets
that are not sparse are scored by
:func:`~subnet_replay.clearing_band_stability_scorer.scoreClearingBandStability`.
Sparse buckets get no score and do not enter the median. The median of an even
number of scores is the mean of the two middle ones.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from subnet_replay.clearing_band_stability_scorer import (
    DIVISION_PRECISION,
    scoreClearingBandStability,
)

__all__ = [
    "DEFAULT_MIN_CLEARS",
    "DEFAULT_MIN_EPOCHS",
    "TaskShapeCoverage",
    "PublicTapeCoverageReport",
    "auditPublicTapeCoverage",
    "renderPublicTapeCoverage",
]

#: Fewest clears a bucket needs before it is scored.
DEFAULT_MIN_CLEARS = 5
#: Fewest distinct epochs a bucket needs before it is scored.
DEFAULT_MIN_EPOCHS = 3

_CONTEXT = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP)
_MISSING = object()

# shape -> epoch -> (low, high, clear count)
_Cells = dict[str, dict[int, tuple[Decimal, Decimal, int]]]


@dataclass(frozen=True)
class TaskShapeCoverage:
    """Coverage of one task-shape bucket. Holds no prices."""

    task_shape: str
    clear_count: int
    epoch_count: int
    is_sparse: bool
    stability_score: Decimal | None


@dataclass(frozen=True)
class PublicTapeCoverageReport:
    """Coverage audit of a whole tape, with buckets in ``task_shape`` order."""

    min_clears: int
    min_epochs: int
    buckets: tuple[TaskShapeCoverage, ...]
    median_band_stability: Decimal | None

    @property
    def sparse_shapes(self) -> tuple[str, ...]:
        """Names of the sparse buckets."""
        return tuple(b.task_shape for b in self.buckets if b.is_sparse)

    @property
    def coverage_ratio(self) -> Decimal | None:
        """Share of buckets that are not sparse, or ``None`` with no buckets."""
        if not self.buckets:
            return None
        covered = len(self.buckets) - len(self.sparse_shapes)
        return _CONTEXT.divide(Decimal(covered), Decimal(len(self.buckets)))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form; decimals become strings."""
        return {
            "grade": "Graded",
            "min_clears": self.min_clears,
            "min_epochs": self.min_epochs,
            "coverage_ratio": _text(self.coverage_ratio),
            "median_band_stability": _text(self.median_band_stability),
            "sparse_shapes": list(self.sparse_shapes),
            "buckets": [
                {
                    "task_shape": b.task_shape,
                    "clear_count": b.clear_count,
                    "epoch_count": b.epoch_count,
                    "is_sparse": b.is_sparse,
                    "stability_score": _text(b.stability_score),
                }
                for b in self.buckets
            ],
        }


def auditPublicTapeCoverage(
    tape: Iterable[Any],
    *,
    expected_shapes: Iterable[str] = (),
    min_clears: int = DEFAULT_MIN_CLEARS,
    min_epochs: int = DEFAULT_MIN_EPOCHS,
) -> PublicTapeCoverageReport:
    """Audit task-shape coverage and median band stability of ``tape``.

    Raises :class:`TypeError` for a wrongly typed argument or field, and
    :class:`ValueError` for a missing field, a blank or unprintable shape, a
    negative epoch, a negative or non-finite price, or a threshold below one.
    Error messages never include a price.
    """
    _check_threshold(min_clears, "min_clears")
    _check_threshold(min_epochs, "min_epochs")
    cells = _parse(tape)
    for index, shape in enumerate(_items(expected_shapes, "expected_shapes")):
        _check_shape(shape, f"expected_shapes item {index}")
        cells.setdefault(shape, {})

    clears = {s: sum(cell[2] for cell in epochs.values()) for s, epochs in cells.items()}
    sparse = {
        s for s, epochs in cells.items()
        if clears[s] < min_clears or len(epochs) < min_epochs
    }
    scores = {
        score.band_id: score.stability_score
        for score in scoreClearingBandStability(
            {"band_id": shape, "epoch": epoch, "low": low, "high": high}
            for shape, epochs in cells.items()
            if shape not in sparse
            for epoch, (low, high, _) in epochs.items()
        )
    }
    return PublicTapeCoverageReport(
        min_clears=min_clears,
        min_epochs=min_epochs,
        buckets=tuple(
            TaskShapeCoverage(
                task_shape=shape,
                clear_count=clears[shape],
                epoch_count=len(cells[shape]),
                is_sparse=shape in sparse,
                stability_score=scores.get(shape),
            )
            for shape in sorted(cells)
        ),
        median_band_stability=_median(sorted(scores.values())),
    )


def renderPublicTapeCoverage(report: PublicTapeCoverageReport) -> str:
    """Render ``report`` as deterministic plain text for external readers."""
    lines = [
        "Graded clearing-tape coverage audit",
        f"Thresholds: {report.min_clears} clears, {report.min_epochs} epochs",
        f"Coverage ratio: {_text(report.coverage_ratio) or 'n/a'}",
        f"Median band stability: {_text(report.median_band_stability) or 'n/a'}",
        f"Sparse buckets: {len(report.sparse_shapes)} of {len(report.buckets)}",
    ]
    lines += [
        f"- {b.task_shape}: {b.clear_count} clears, {b.epoch_count} epochs, "
        + ("sparse" if b.is_sparse else f"stability {b.stability_score}")
        for b in report.buckets
    ]
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"


def _text(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def _median(ordered: list[Decimal]) -> Decimal | None:
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return _CONTEXT.divide(_CONTEXT.add(ordered[middle - 1], ordered[middle]), Decimal(2))


def _check_threshold(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")


def _items(value: Any, name: str) -> Iterable[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be a non-string iterable, got {type(value).__name__}")
    return value


def _check_shape(value: Any, where: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{where}: task_shape must be a string, got {type(value).__name__}")
    if not value.strip() or not value.isprintable():
        raise ValueError(f"{where}: task_shape must be non-empty printable text")


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field {name!r}")
    return value


def _price(value: Any, index: int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(
            f"record {index}: clearing_price must be a number, got {type(value).__name__}"
        )
    if isinstance(value, float):
        # Shortest repr keeps 0.1 exactly Decimal("0.1").
        value = Decimal(repr(value)) if math.isfinite(value) else Decimal("NaN")
    price = Decimal(value)
    if not price.is_finite() or price < 0:
        raise ValueError(f"record {index}: clearing_price must be finite and non-negative")
    return price


def _parse(tape: Any) -> _Cells:
    cells: _Cells = {}
    for index, record in enumerate(_items(tape, "tape")):
        if record is None or isinstance(
            record, (str, bytes, bytearray, int, float, complex, Decimal)
        ):
            raise TypeError(
                f"record {index} must be a mapping or object, got {type(record).__name__}"
            )
        shape = _field(record, "task_shape", index)
        _check_shape(shape, f"record {index}")
        epoch = _field(record, "epoch", index)
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError(f"record {index}: epoch must be an int, got {type(epoch).__name__}")
        if epoch < 0:
            raise ValueError(f"record {index}: epoch must be non-negative")
        price = _price(_field(record, "clearing_price", index), index)

        epochs = cells.setdefault(shape, {})
        low, high, count = epochs.get(epoch, (price, price, 0))
        epochs[epoch] = (min(low, price), max(high, price), count + 1)
    return cells
