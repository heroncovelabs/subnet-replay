"""Offline SN3 pretraining loss-curve and bits-per-byte (BPB) plateau detector.

Stdlib only. :func:`detect_plateau` takes a sequence of :class:`StepEval`
records and reports whether training is still making progress:

* Evaluations are ordered by ``step``; steps must be unique positive ints.
* The *last window* is the final ``window`` evaluations and the *previous
  window* is the ``window`` evaluations before it. ``improved`` is true when
  the mean bpb of the last window is at least ``min_drop`` lower than the mean
  bpb of the previous window. With fewer than ``2 * window`` evaluations there
  is no full previous window and ``improved`` is false.
* ``best_step`` / ``best_bpb`` identify the lowest bpb seen; ties go to the
  earliest step.
* ``status`` is ``"improving"`` when ``improved``; otherwise ``"regressed"``
  when the best bpb of the last window is worse than ``best_bpb`` by at least
  ``min_drop`` (and by more than zero); otherwise ``"plateau"``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "IMPROVING",
    "PLATEAU",
    "REGRESSED",
    "PlateauReport",
    "StepEval",
    "detect_plateau",
]

IMPROVING = "improving"
PLATEAU = "plateau"
REGRESSED = "regressed"

# Absorbs float noise so a drop of exactly ``min_drop`` (e.g. 1.0 -> 0.995)
# counts as reaching it.
_TOLERANCE = 1e-12


@dataclass(frozen=True)
class StepEval:
    """One evaluation: training ``step`` with its ``loss`` and ``bpb``."""

    step: int
    loss: float
    bpb: float


@dataclass(frozen=True)
class PlateauReport:
    """Outcome of :func:`detect_plateau`."""

    improved: bool
    best_step: int
    best_bpb: float
    status: str


def _validate_eval(item: StepEval) -> None:
    if not isinstance(item, StepEval):
        raise TypeError(f"evals must contain StepEval items, got {type(item).__name__}")
    if isinstance(item.step, bool) or not isinstance(item.step, int) or item.step <= 0:
        raise ValueError(f"step must be a positive int, got {item.step!r}")
    for name in ("loss", "bpb"):
        value = getattr(item, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"step {item.step}: {name} must be a finite number, got {value!r}")


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def detect_plateau(evals: Iterable[StepEval], window: int = 3, min_drop: float = 0.005) -> PlateauReport:
    """Detect whether the bpb curve in ``evals`` is improving, flat or regressing.

    Raises :class:`ValueError` for empty ``evals``, non-positive or duplicate
    steps, non-finite loss/bpb, ``window < 1`` or a negative ``min_drop``.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    if (
        isinstance(min_drop, bool)
        or not isinstance(min_drop, (int, float))
        or not math.isfinite(min_drop)
        or min_drop < 0
    ):
        raise ValueError(f"min_drop must be a finite number >= 0, got {min_drop!r}")

    items = list(evals)
    if not items:
        raise ValueError("evals must not be empty")
    for item in items:
        _validate_eval(item)
    items.sort(key=lambda item: item.step)
    for earlier, later in zip(items, items[1:]):
        if earlier.step == later.step:
            raise ValueError(f"duplicate step {later.step}")

    best = min(items, key=lambda item: (item.bpb, item.step))
    last = [item.bpb for item in items[-window:]]
    previous = [item.bpb for item in items[-2 * window : -window]]

    improved = len(previous) == window and _mean(previous) - _mean(last) >= min_drop - _TOLERANCE
    if improved:
        status = IMPROVING
    elif min(last) - best.bpb >= min_drop - _TOLERANCE and min(last) > best.bpb:
        status = REGRESSED
    else:
        status = PLATEAU
    return PlateauReport(improved=improved, best_step=best.step, best_bpb=best.bpb, status=status)
