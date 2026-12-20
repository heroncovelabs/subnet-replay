"""SN3-style pretraining BPB evaluation harness with a paired-bootstrap LCB.

Pure Python standard library.  Each :class:`EvalSample` pairs a candidate
model's bits-per-byte (BPB) on one evaluation shard with the baseline model's
BPB on the same shard.  The per-sample *delta* is ``bits_per_byte -
baseline_bpb``; a positive delta means the candidate is worse than the
baseline on that shard.

:func:`lcb_bpb` bootstraps the mean delta: it draws ``resamples`` resamples of
the deltas with replacement from ``random.Random(seed)``, takes the mean of
each, and returns the 2.5th percentile (linear interpolation between order
statistics) rounded to :data:`PRECISION` decimals.  The same samples, seed and
resample count always give the same result.

:func:`verify_regression` reports the rounded mean delta as ``bpb_gain`` and
passes only when the LCB is at or below ``max_bpb_gain``.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "LCB_PERCENTILE",
    "PRECISION",
    "EvalSample",
    "RegressionVerdict",
    "lcb_bpb",
    "verify_regression",
]

#: Decimal places kept in reported BPB values.
PRECISION = 4
#: Percentile of the bootstrap distribution used as the lower confidence bound.
LCB_PERCENTILE = 2.5
#: Seed used when the caller does not supply one.
DEFAULT_SEED = 0
#: Bootstrap resamples drawn when the caller does not supply a count.
DEFAULT_RESAMPLES = 1000


@dataclass(frozen=True)
class EvalSample:
    """Candidate and baseline BPB measured on the same evaluation shard."""

    name: str
    bits_per_byte: float
    baseline_bpb: float


@dataclass(frozen=True)
class RegressionVerdict:
    """Outcome of :func:`verify_regression`."""

    bpb_gain: float
    lcb: float
    passed: bool


def lcb_bpb(
    samples: Sequence[EvalSample],
    seed: int = DEFAULT_SEED,
    resamples: int = DEFAULT_RESAMPLES,
) -> float:
    """Return the bootstrap lower confidence bound of the mean BPB delta.

    Raises :class:`ValueError` for empty ``samples``, non-finite BPB values or
    a ``resamples`` count below one.
    """
    deltas = _deltas(samples)
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError(f"resamples must be a positive integer, got {resamples!r}")
    rng = random.Random(seed)
    size = len(deltas)
    means = sorted(math.fsum(rng.choices(deltas, k=size)) / size for _ in range(resamples))
    return _round(_percentile(means, LCB_PERCENTILE))


def verify_regression(
    samples: Sequence[EvalSample],
    max_bpb_gain: float,
    seed: int = DEFAULT_SEED,
    resamples: int = DEFAULT_RESAMPLES,
) -> RegressionVerdict:
    """Check the candidate's BPB regression against ``max_bpb_gain``.

    ``passed`` is ``True`` only when the LCB is less than or equal to
    ``max_bpb_gain``.
    """
    if not math.isfinite(max_bpb_gain):
        raise ValueError(f"max_bpb_gain must be finite, got {max_bpb_gain!r}")
    deltas = _deltas(samples)
    bpb_gain = _round(math.fsum(deltas) / len(deltas))
    lcb = lcb_bpb(samples, seed=seed, resamples=resamples)
    return RegressionVerdict(bpb_gain=bpb_gain, lcb=lcb, passed=lcb <= max_bpb_gain)


def _deltas(samples: Sequence[EvalSample]) -> list[float]:
    deltas: list[float] = []
    for sample in samples:
        if not (math.isfinite(sample.bits_per_byte) and math.isfinite(sample.baseline_bpb)):
            raise ValueError(f"sample {sample.name!r} has non-finite BPB values")
        deltas.append(sample.bits_per_byte - sample.baseline_bpb)
    if not deltas:
        raise ValueError("samples must not be empty")
    return deltas


def _percentile(ordered: list[float], percent: float) -> float:
    position = (len(ordered) - 1) * percent / 100
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _round(value: float) -> float:
    # Adding 0.0 folds a rounded -0.0 into 0.0.
    return round(value, PRECISION) + 0.0
