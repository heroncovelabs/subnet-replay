"""Sliding-window miner reliability scoring with exponential time decay (pure stdlib).

Each delivery outcome is a :class:`DeliveryOutcome` or a mapping / object
supplying:

``miner``
    Non-empty string identifying the miner whose delivery is scored.
``timestamp``
    Unix epoch seconds (finite, non-negative ``int``/``float``, ``bool``
    rejected) or a :class:`~datetime.datetime`; naive datetimes are taken as
    UTC. Outcomes stamped after ``as_of`` are outside the scoring window and
    raise :class:`ValueError` rather than being silently dropped.
``outcome``
    One of :data:`ACCEPTED`, :data:`REJECTED` or :data:`TIMED_OUT`
    (case-insensitive, surrounding whitespace ignored). Every other field
    (hotkeys, payloads, secrets) is ignored and never appears in output or
    error messages.

:func:`score_miner_reliability` keeps the outcomes inside the sliding window
``[as_of - window_s, as_of]`` (no lower cutoff when ``window_s`` is ``None``)
and weights each kept outcome by exponential time decay::

    weight = 0.5 ** ((as_of - timestamp) / half_life_s)

so an outcome exactly one half-life old counts half as much as one recorded
at ``as_of``. Per miner, the decay-weighted shares are::

    acceptance_rate = sum(weight of accepted) / sum(weight)
    rejected_rate   = sum(weight of rejected) / sum(weight)
    timeout_rate    = sum(weight of timed out) / sum(weight)

and the penalty mass charges every rejected delivery in full and every
timeout at :data:`TIMEOUT_PENALTY`::

    penalty_mass = rejected_rate + TIMEOUT_PENALTY * timeout_rate
    score        = 1.0 - penalty_mass
                 = acceptance_rate + (1.0 - TIMEOUT_PENALTY) * timeout_rate

so a fresh accepted delivery scores ``1.0``, a fresh rejection ``0.0`` and a
fresh timeout ``0.5``. Rates and scores are clamped to ``[0.0, 1.0]``.

Minimum-sample guard
    ``min_samples`` counts raw, unweighted outcomes per miner. A miner with
    fewer window outcomes than ``min_samples`` is flagged
    ``sufficient_samples == False`` and ``reliable == False``; its score is
    shrunk toward :data:`NEUTRAL_PRIOR` with additive pseudo-count smoothing::

        score = (n * score + min_samples * NEUTRAL_PRIOR) / (n + min_samples)

    where ``n`` is the raw window outcome count. This keeps thin evidence
    near neutral instead of reading ``1.0`` from a single lucky delivery.
    With at least ``min_samples`` outcomes the decay-weighted score is
    reported unchanged. A miner named only by outcomes that fell outside the
    window has no window evidence and scores ``NEUTRAL_PRIOR``.

Results are returned as a ``{miner: MinerReliabilityScore}`` mapping ordered
by miner name; sums use :func:`math.fsum`, so identical inputs yield
identical output regardless of the order outcomes are supplied in.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "ACCEPTED",
    "DEFAULT_MIN_SAMPLES",
    "NEUTRAL_PRIOR",
    "OUTCOME_KINDS",
    "REJECTED",
    "TIMED_OUT",
    "TIMEOUT_PENALTY",
    "DeliveryOutcome",
    "MinerReliabilityScore",
    "score_miner_reliability",
]

#: Outcome kinds a delivery can report.
ACCEPTED = "accepted"
REJECTED = "rejected"
TIMED_OUT = "timed_out"
OUTCOME_KINDS = (ACCEPTED, REJECTED, TIMED_OUT)

#: Score of a miner with no window evidence, and the smoothing target for thin evidence.
NEUTRAL_PRIOR = 0.5
#: Score subtracted per unit of timeout rate; a fresh timeout scores ``0.5``.
TIMEOUT_PENALTY = 0.5
#: Raw window outcomes a miner needs before its score counts as reliable.
DEFAULT_MIN_SAMPLES = 3

_MISSING = object()


@dataclass(frozen=True)
class DeliveryOutcome:
    """One delivery result observed for a miner at a point in time.

    ``timestamp`` is normalized to epoch seconds and ``outcome`` to its
    canonical lowercase kind, so equal observations compare equal.
    """

    miner: str
    timestamp: float
    outcome: str = ACCEPTED

    def __post_init__(self) -> None:
        object.__setattr__(self, "miner", _miner_name(self.miner, "outcome"))
        object.__setattr__(self, "timestamp", _epoch_seconds(self.timestamp, "outcome"))
        object.__setattr__(self, "outcome", _outcome_kind(self.outcome, "outcome"))

    @property
    def accepted(self) -> bool:
        return self.outcome == ACCEPTED

    @property
    def rejected(self) -> bool:
        return self.outcome == REJECTED

    @property
    def timed_out(self) -> bool:
        return self.outcome == TIMED_OUT


@dataclass(frozen=True)
class MinerReliabilityScore:
    """Decay-weighted reliability of one miner inside the sliding window."""

    miner: str
    score: float
    acceptance_rate: float
    rejected_rate: float
    timeout_rate: float
    penalty_mass: float
    sample_weight: float
    sufficient_samples: bool
    reliable: bool
    accepted_count: int
    rejected_count: int
    timeout_count: int
    outcome_count: int
    first_outcome_at: float | None
    last_outcome_at: float | None

    @property
    def counts(self) -> dict[str, int]:
        """Raw, unweighted window counts keyed by outcome kind."""
        return {
            ACCEPTED: self.accepted_count,
            REJECTED: self.rejected_count,
            TIMED_OUT: self.timeout_count,
        }

    @property
    def success_rate(self) -> float:
        """Alias of :attr:`acceptance_rate`."""
        return self.acceptance_rate

    @property
    def failure_rate(self) -> float:
        """Unweighted window fraction of outcomes that were not accepted."""
        if not self.outcome_count:
            return 0.0
        return (self.rejected_count + self.timeout_count) / self.outcome_count


def score_miner_reliability(
    outcomes: Iterable[Any],
    *,
    as_of: float | datetime | None = None,
    half_life_s: float = 3600.0,
    timeout_penalty: float = TIMEOUT_PENALTY,
    window_s: float | None = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> dict[str, MinerReliabilityScore]:
    """Score every miner with outcomes inside the window ending at ``as_of``.

    Parameters
    ----------
    outcomes:
        Iterable of :class:`DeliveryOutcome`, mappings or objects. An empty
        iterable yields an empty mapping.
    as_of:
        Reference epoch seconds (or datetime) the window ends at; defaults to
        the current UTC time. Outcomes stamped after ``as_of`` raise
        :class:`ValueError`.
    half_life_s:
        Positive, finite half-life in seconds; an outcome ``half_life_s``
        old carries weight ``0.5``.
    window_s:
        Optional finite span ``>= 0`` in seconds. Only outcomes in
        ``[as_of - window_s, as_of]`` count; older outcomes are ignored
        entirely (counts, weights and the minimum-sample guard).
    min_samples:
        Integer ``>= 0``: the raw window outcome count a miner needs for
        ``sufficient_samples`` and ``reliable`` to be ``True``. Below it the
        score is smoothed toward :data:`NEUTRAL_PRIOR`.
    timeout_penalty:
        Finite number in ``[0, 1]`` charged per unit of timeout rate inside
        the penalty mass (``penalty_mass = rejected_rate + timeout_penalty *
        timeout_rate``); ``score`` is ``1 - penalty_mass``.

    Raises :class:`TypeError` when ``outcomes`` is not an iterable of records
    or a knob has the wrong type, and :class:`ValueError` for invalid knob
    values or malformed records.
    """
    reference = _as_of(as_of)
    half_life = _positive(half_life_s, "half_life_s")
    span = _optional_span(window_s, "window_s")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError(f"min_samples must be an int >= 0, got {type(min_samples).__name__}")
    if min_samples < 0:
        raise ValueError(f"min_samples must be an int >= 0, got {min_samples!r}")
    penalty = _fraction(timeout_penalty, "timeout_penalty")
    cutoff = None if span is None else reference - span

    if outcomes is None or isinstance(outcomes, (str, bytes, Mapping)):
        raise TypeError(
            f"outcomes must be an iterable of DeliveryOutcome or records, got {type(outcomes).__name__}"
        )

    window: dict[str, list[tuple[float, str]]] = {}
    seen: set[str] = set()
    for index, raw in enumerate(outcomes):
        miner, timestamp, kind = _extract(raw, index)
        seen.add(miner)
        if timestamp > reference:
            raise ValueError(
                f"outcome {index}: timestamp {timestamp!r} is after as_of {reference!r}; "
                "the scoring window ends at as_of"
            )
        if cutoff is not None and timestamp < cutoff:
            continue
        window.setdefault(miner, []).append((timestamp, kind))

    scores: dict[str, MinerReliabilityScore] = {}
    for miner in sorted(seen):
        scores[miner] = _score_one(miner, window.get(miner, []), reference, half_life, min_samples, penalty)
    return scores


def _score_one(
    miner: str,
    samples: list[tuple[float, str]],
    reference: float,
    half_life: float,
    min_samples: int,
    penalty: float,
) -> MinerReliabilityScore:
    weights: list[float] = []
    buckets: dict[str, list[float]] = {ACCEPTED: [], REJECTED: [], TIMED_OUT: []}
    counts: dict[str, int] = {ACCEPTED: 0, REJECTED: 0, TIMED_OUT: 0}
    for timestamp, kind in samples:
        weight = _decay_weight(reference - timestamp, half_life)
        weights.append(weight)
        buckets[kind].append(weight)
        counts[kind] += 1

    total_weight = math.fsum(weights)
    count = len(samples)
    if total_weight > 0:
        acceptance_rate = _clamp(math.fsum(buckets[ACCEPTED]) / total_weight)
        rejected_rate = _clamp(math.fsum(buckets[REJECTED]) / total_weight)
        timeout_rate = _clamp(math.fsum(buckets[TIMED_OUT]) / total_weight)
    else:
        # Every kept outcome decayed to zero weight: report no positive share.
        acceptance_rate = 0.0
        rejected_rate = 0.0
        timeout_rate = 0.0

    penalty_mass = _clamp(rejected_rate + penalty * timeout_rate)
    raw_score = _clamp(1.0 - penalty_mass)
    sufficient = count >= min_samples

    if count == 0:
        score = NEUTRAL_PRIOR
    elif sufficient:
        score = raw_score
    else:
        # Pseudo-count shrinkage toward the neutral prior below the guard.
        blended = count * raw_score + min_samples * NEUTRAL_PRIOR
        score = _clamp(blended / (count + min_samples))

    timestamps = [timestamp for timestamp, _ in samples]
    return MinerReliabilityScore(
        miner=miner,
        score=score,
        acceptance_rate=acceptance_rate,
        rejected_rate=rejected_rate,
        timeout_rate=timeout_rate,
        penalty_mass=penalty_mass,
        sample_weight=total_weight,
        sufficient_samples=sufficient,
        reliable=sufficient,
        accepted_count=counts[ACCEPTED],
        rejected_count=counts[REJECTED],
        timeout_count=counts[TIMED_OUT],
        outcome_count=count,
        first_outcome_at=min(timestamps) if timestamps else None,
        last_outcome_at=max(timestamps) if timestamps else None,
    )


def _decay_weight(age_s: float, half_life_s: float) -> float:
    # 0.5 ** (age / half_life): one half-life old evidence halves in weight.
    return math.pow(0.5, age_s / half_life_s)


def _clamp(value: float) -> float:
    """Clamp ``value`` into ``[0.0, 1.0]``."""
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _extract(raw: Any, index: int) -> tuple[str, float, str]:
    if isinstance(raw, DeliveryOutcome):
        return raw.miner, raw.timestamp, raw.outcome
    miner = _miner_name(_field(raw, index, "miner"), f"outcome {index}")
    timestamp = _epoch_seconds(_field(raw, index, "timestamp"), f"outcome {index}")
    kind = _outcome_kind(_field(raw, index, "outcome"), f"outcome {index}")
    return miner, timestamp, kind


def _field(raw: Any, index: int, name: str) -> Any:
    if isinstance(raw, Mapping):
        value = raw.get(name, _MISSING)
    else:
        value = getattr(raw, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"outcome {index}: missing required field {name!r}")
    return value


def _miner_name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: miner must be a non-empty string")
    return value


def _outcome_kind(value: Any, where: str) -> str:
    if isinstance(value, str):
        kind = value.strip().lower()
        if kind in OUTCOME_KINDS:
            return kind
    raise ValueError(f"{where}: outcome must be one of {OUTCOME_KINDS}") from None


def _epoch_seconds(value: Any, where: str) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.timestamp()
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: timestamp must be epoch seconds or a datetime, got {type(value).__name__}")
    try:
        seconds = float(value)
    except OverflowError:
        raise ValueError(f"{where}: timestamp must be a finite, non-negative number") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{where}: timestamp must be a finite, non-negative number")
    return seconds


def _as_of(value: Any) -> float:
    if value is None:
        return datetime.now(tz=timezone.utc).timestamp()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.timestamp()
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"as_of must be a datetime or epoch seconds, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError("as_of must be a finite, non-negative number")
    return float(value)


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number > 0, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0")
    return float(value)


def _optional_span(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be None or a finite number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number in [0, 1], got {type(value).__name__}")
    if not math.isfinite(value) or value < 0 or value > 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)
