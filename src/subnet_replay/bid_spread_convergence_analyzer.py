"""Convergence of bid spreads across successive replay rounds (pure stdlib).

Each replay round is a mapping or an object exposing the same attributes:

``round_index``
    Non-negative integer (``bool`` rejected) naming the round's position in
    the replay; a higher round index marks a strictly later round.  Duplicate
    round indices are rejected.
``bids``
    Iterable (not a string, bytes or mapping) of finite, non-negative ``int``,
    ``float`` or ``Decimal`` bids.  Floats are converted through their
    shortest ``repr`` so ``0.1`` is exactly ``Decimal("0.1")``.  A round may be
    empty or hold a single bid; either way its spread is zero.

Any other keys (for example private requester metadata) are ignored and never
reach the result or error messages.

Spread measures
---------------
The *spread* of a round is the distance between its extreme bids::

    spread = max(bids) - min(bids)

It is exact, non-negative, ``0`` for fewer than two bids and independent of
the order of the bids.  ``midpoint`` is ``(max(bids) + min(bids)) / 2``, exact
except that a repeating midpoint is rounded with :data:`ROUNDING` to
:data:`DIVISION_PRECISION` significant digits.  A round without bids reports
``min_bid = max_bid = midpoint = spread = None`` and a ``bid_count`` of zero;
a single bid is both the minimum and the maximum, so it has a midpoint equal
to that bid and a spread of zero.

Reference and convergence
-------------------------
Rounds are analysed and reported in ascending ``round_index`` order, whatever
order they were supplied in.  The non-empty rounds that are not spikes (see
below) form the *pool*.  With at least two pool rounds the *reference spread*
is the pool's median spread: the middle spread for an odd pool, and the exact
mean of the two middle spreads for an even pool.  A lone pool round reports
no reference (``None``) and no convergence.  The *convergence* of a pool
round is its exact distance from the reference::

    convergence = abs(spread - reference_spread)

so ``0`` marks a round sitting right on the converged spread and a larger
value marks a round farther from it.  The earliest pool round only anchors
the measurement: it reports the reference spread with ``convergence = None``.
Spikes and empty rounds report neither a reference nor a convergence.  A
spike, an empty round and the anchoring round all have ``converged`` and
``has_half_life`` set to ``False``.

Half-life
---------
Among the rounds that report a convergence, take the earliest in round-index
order, the *anchor*.  The *half-life* is the first later reporting round whose
convergence is at most half of the anchor's::

    convergence(later) <= convergence(anchor) / 2

It is measured in rounds from the anchor::

    half_life_rounds = half_life_to_round - half_life_from_round

where ``half_life_from_round`` is the anchor (also reported as
``first_round`` of the analysis) and ``half_life_to_round`` is the qualifying
later round.  The round at ``half_life_to_round`` repeats the estimate in its
``half_life_rounds`` field (see :attr:`BidSpreadConvergenceRecord.has_half_life`).
An anchor convergence of zero never halves, so no later round can trigger an
estimate; a later convergence of zero always halves a positive anchor.  When
no halving happens -- a single pool round, every convergence equal,
convergence growing, or no non-empty rounds -- ``half_life_rounds``,
``half_life_from_round``, ``half_life_to_round`` and ``first_round`` are
``None`` and ``converged`` is ``False``.

Spike criterion
---------------
A round with a positive spread sits *above the limit* when its spread is
strictly above ``spike_factor`` times the running reference, the median
spread of the pool rounds before it::

    spread > spike_factor * median

A spread exactly equal to that limit stays in the pool, and a zero spread
(a single bid, a free bid book or no bids at all) is never above the limit.
No round is tested until at least :data:`SPIKE_WINDOW` pool rounds precede
it, so the first two pool rounds can never be flagged.

Large spreads are only flagged while they stay isolated.  The first round
above the limit is held back unflagged for one round, because it may be the
start of a regime shift.  The next round in round-index order decides:

* an empty round or a round that is not itself above the limit (judged
  against the same running reference) confirms the held-back round as a
  *spike*: it is flagged and stays out of the pool (the confirming round
  itself is then judged as usual);
* a second consecutive round above that limit proves a regime shift: the
  held-back round is released into the pool unflagged and the second round is
  judged as usual, so a shifted regime quickly becomes the new running
  reference.

A spike therefore never stands before another above-limit round, and a large
round at the very end of the replay is still confirmed as a spike (nothing
follows it to prove a shift).  Spikes never join the pool and never move the
running reference.

All arithmetic is :class:`~decimal.Decimal` in a local exact context, so
results never depend on the caller's global decimal context, and they depend
only on the set of rounds, never on their input order.

:func:`analyzeBidSpreadConvergence` returns a
:class:`BidSpreadConvergenceRecord` for every input round, in ascending
``round_index`` order.  :func:`analyze_bid_spread_convergence` is a snake_case
alias for the same function.  :func:`convergenceAnalysis` returns the
cohort-level :class:`ConvergenceAnalysis` for the same input (its
``reference_spread`` is the pool's reference spread and its ``spike_rounds``
lists the flagged round indices).
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

__all__ = [
    "DEFAULT_SPIKE_FACTOR",
    "DIVISION_PRECISION",
    "ROUNDING",
    "SPIKE_WINDOW",
    "BidSpreadConvergenceRecord",
    "ConvergenceAnalysis",
    "analyzeBidSpreadConvergence",
    "analyze_bid_spread_convergence",
    "convergenceAnalysis",
]

#: Default number of running references beyond which a spread counts as a spike.
DEFAULT_SPIKE_FACTOR = Decimal(3)
#: Number of earlier pool rounds required before a spread can be flagged.
SPIKE_WINDOW = 2
#: Significant digits kept when dividing the midpoint.
DIVISION_PRECISION = 28
#: Rounding mode applied when quantizing the midpoint.
ROUNDING = decimal.ROUND_HALF_UP

_MISSING = object()
_ZERO = Decimal(0)
_TWO = Decimal(2)
_HALF = Decimal("0.5")

# Additions, subtractions, multiplications, halvings and medians never round
# in this context for any magnitude, whatever the caller's global decimal
# context, precision, rounding mode or exponent range.
_EXACT = decimal.Context(
    prec=decimal.MAX_PREC, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
# Midpoints are divided at a bounded precision so repeating midpoints never
# exhaust memory; 28 significant digits is far wider than any bid precision.
_DIVIDE = decimal.Context(
    prec=DIVISION_PRECISION, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)

_NOT_A_ROUND = (
    str,
    bytes,
    bytearray,
    bool,
    int,
    float,
    complex,
    Decimal,
    list,
    tuple,
    set,
    frozenset,
    type(None),
)


@dataclass(frozen=True)
class ConvergenceAnalysis:
    """Deterministic convergence summary of a sequence of replay rounds."""

    first_round: int | None
    half_life_rounds: int | None
    half_life_from_round: int | None
    half_life_to_round: int | None
    converged: bool
    reference_spread: Decimal | None
    spike_rounds: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """The analysis as a plain dict with a fixed key order."""
        return {
            "first_round": self.first_round,
            "half_life_rounds": self.half_life_rounds,
            "half_life_from_round": self.half_life_from_round,
            "half_life_to_round": self.half_life_to_round,
            "converged": self.converged,
            "reference_spread": self.reference_spread,
            "spike_rounds": list(self.spike_rounds),
        }


@dataclass(frozen=True)
class BidSpreadConvergenceRecord:
    """Bid spread of one replay round and its convergence diagnostics."""

    round_index: int
    bid_count: int
    min_bid: Decimal | None
    max_bid: Decimal | None
    midpoint: Decimal | None
    spread: Decimal | None
    is_spike: bool
    reference_spread: Decimal | None
    convergence: Decimal | None
    half_life_rounds: int | None = None

    @property
    def converged(self) -> bool:
        """Whether the round reports a convergence for the pool's reference spread."""
        return self.convergence is not None

    @property
    def has_half_life(self) -> bool:
        """Whether the convergence half-life was reached at this round."""
        return self.half_life_rounds is not None

    def to_dict(self) -> dict[str, Any]:
        """The record as a plain dict with a fixed key order."""
        return {
            "round_index": self.round_index,
            "bid_count": self.bid_count,
            "min_bid": self.min_bid,
            "max_bid": self.max_bid,
            "midpoint": self.midpoint,
            "spread": self.spread,
            "is_spike": self.is_spike,
            "reference_spread": self.reference_spread,
            "convergence": self.convergence,
            "converged": self.converged,
            "half_life_rounds": self.half_life_rounds,
            "has_half_life": self.has_half_life,
        }


def analyzeBidSpreadConvergence(
    rounds: Iterable[Any], *, spike_factor: Decimal | int | float = DEFAULT_SPIKE_FACTOR
) -> list[BidSpreadConvergenceRecord]:
    """Return one :class:`BidSpreadConvergenceRecord` per round, by round index.

    ``spike_factor`` is the non-negative number of running references beyond
    which a round's spread counts as a spike; the default
    :data:`DEFAULT_SPIKE_FACTOR` flags a spread more than three times the
    running median spread.

    An empty ``rounds`` yields an empty list.  Raises :class:`TypeError` when
    ``rounds`` is not an iterable of mappings or objects, when a round is of
    the wrong type, or when a round index, bids container, bid or
    ``spike_factor`` has the wrong type, and :class:`ValueError` for missing
    fields, negative or duplicate round indices, or non-finite or negative
    bids or ``spike_factor``.
    """
    analysed = _analyse(rounds, spike_factor)
    records: list[BidSpreadConvergenceRecord] = []
    for record in analysed.records:
        if not record.is_spike and record.spread is not None:
            record = replace(
                record,
                reference_spread=analysed.reference,
                convergence=analysed.convergences.get(record.round_index),
            )
        if record.round_index == analysed.analysis.half_life_to_round:
            record = replace(record, half_life_rounds=analysed.analysis.half_life_rounds)
        records.append(record)
    return records


def convergenceAnalysis(
    rounds: Iterable[Any], *, spike_factor: Decimal | int | float = DEFAULT_SPIKE_FACTOR
) -> ConvergenceAnalysis:
    """Return the :class:`ConvergenceAnalysis` of ``rounds``.

    Accepts the same input as :func:`analyzeBidSpreadConvergence` and raises
    the same errors.  ``first_round`` is the round the half-life is measured
    from and is ``None`` whenever there is no half-life.
    """
    return _analyse(rounds, spike_factor).analysis


#: Snake_case alias for :func:`analyzeBidSpreadConvergence`.
analyze_bid_spread_convergence = analyzeBidSpreadConvergence


@dataclass(frozen=True)
class _Analysed:
    """Internal result of one pass over the rounds."""

    records: tuple[BidSpreadConvergenceRecord, ...]
    reference: Decimal | None
    convergences: dict[int, Decimal]
    analysis: ConvergenceAnalysis


def _analyse(rounds: Iterable[Any], spike_factor: Decimal | int | float) -> _Analysed:
    limit = _factor(spike_factor)
    parsed = sorted(_rounds(rounds), key=lambda item: item[0])
    base = [
        BidSpreadConvergenceRecord(
            round_index=round_index,
            bid_count=len(bids),
            min_bid=None if not bids else bids[0],
            max_bid=None if not bids else bids[-1],
            midpoint=None if not bids else _midpoint(bids[0], bids[-1]),
            spread=None if not bids else _EXACT.subtract(bids[-1], bids[0]),
            is_spike=False,
            reference_spread=None,
            convergence=None,
        )
        for round_index, bids in parsed
    ]

    # ``pool`` holds the positions in ``base`` of the pool rounds seen so far.
    # ``pending`` is the position of a round held back as a suspected spike,
    # waiting for the next round to tell a regime shift from an outlier.
    pool: list[int] = []
    pending: int | None = None
    spikes: list[int] = []

    def above_limit(spread: Decimal | None, reference: Decimal) -> bool:
        return spread is not None and spread > 0 and _EXACT.multiply(limit, reference) < spread

    def running_reference() -> Decimal:
        return _median([base[member].spread for member in pool])

    for position, record in enumerate(base):
        if pending is not None:
            if above_limit(record.spread, running_reference()):
                # Two consecutive large spreads: a regime shift, not outliers.
                # The held-back round joins the pool unflagged and this round
                # is judged as usual against the reference it now sees.
                pool.append(pending)
            else:
                # The next round is ordinary (or empty), so the held-back
                # large spread was isolated: it is confirmed as a spike.
                spikes.append(pending)
            pending = None
        if record.spread is None:
            # An empty round is reported but takes no part in the analysis.
            continue
        if len(pool) >= SPIKE_WINDOW and above_limit(record.spread, running_reference()):
            pending = position
            continue
        pool.append(position)
    if pending is not None:
        # A large round at the very end is confirmed by the replay ending.
        spikes.append(pending)

    reference: Decimal | None = None
    convergences: dict[int, Decimal] = {}
    if len(pool) >= 2:
        reference = _median([base[member].spread for member in pool])
        convergences = {
            base[member].round_index: _EXACT.subtract(base[member].spread, reference).copy_abs()
            for member in pool[1:]
        }

    half_life = from_round = to_round = None
    ordered = sorted(convergences)
    if ordered and convergences[ordered[0]] > 0:
        anchor = ordered[0]
        floor = _EXACT.multiply(convergences[anchor], _HALF)
        previous = anchor
        for round_index in ordered[1:]:
            if convergences[round_index] <= floor:
                half_life = round_index - anchor
                from_round = anchor if convergences[anchor] > convergences[round_index] else previous
                to_round = round_index
                break
            previous = round_index

    flagged = set(spikes)
    records = tuple(
        replace(record, is_spike=position in flagged)
        if position in flagged
        else record
        for position, record in enumerate(base)
    )
    analysis = ConvergenceAnalysis(
        first_round=from_round,
        half_life_rounds=half_life,
        half_life_from_round=from_round,
        half_life_to_round=to_round,
        converged=half_life is not None,
        reference_spread=reference,
        spike_rounds=tuple(sorted(base[member].round_index for member in flagged)),
    )
    return _Analysed(records=records, reference=reference, convergences=convergences, analysis=analysis)


def _median(values: Iterable[Decimal]) -> Decimal:
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return _EXACT.multiply(_EXACT.add(ordered[middle - 1], ordered[middle]), _HALF)


def _midpoint(low: Decimal, high: Decimal) -> Decimal:
    return _DIVIDE.divide(_EXACT.add(low, high), _TWO)


def _factor(value: Any) -> Decimal:
    number = _number(value, "spike_factor")
    if number is None:
        raise ValueError(f"spike_factor must be non-negative, got {value!r}")
    return number


def _rounds(source: Any) -> list[tuple[int, list[Decimal]]]:
    if isinstance(source, (Mapping, str, bytes, bytearray)) or not isinstance(source, Iterable):
        raise TypeError(
            f"rounds must be an iterable of mappings or objects, got {type(source).__name__}"
        )
    rounds: list[tuple[int, list[Decimal]]] = []
    seen: set[int] = set()
    for index, round_record in enumerate(source):
        if isinstance(round_record, _NOT_A_ROUND):
            raise TypeError(
                f"round {index} must be a mapping or object, got {type(round_record).__name__}"
            )
        round_index = _field(round_record, "round_index", index)
        if isinstance(round_index, bool) or not isinstance(round_index, int):
            raise TypeError(
                f"round {index}: round_index must be an int, got {type(round_index).__name__}"
            )
        if round_index < 0:
            raise ValueError(f"round {index}: round_index must be non-negative, got {round_index!r}")
        if round_index in seen:
            raise ValueError(f"round {index}: duplicate round_index {round_index!r}")
        seen.add(round_index)
        bids = _field(round_record, "bids", index)
        if isinstance(bids, (str, bytes, bytearray, Mapping)) or not isinstance(bids, Iterable):
            raise TypeError(
                f"round {index}: bids must be an iterable of numbers, got {type(bids).__name__}"
            )
        rounds.append((round_index, sorted(_bid(bid, index) for bid in bids)))
    return rounds


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"round {index}: missing required field {name!r}")
    return value


def _bid(value: Any, index: int) -> Decimal:
    number = _number(value, f"round {index}: bid")
    if number is None:
        raise ValueError(f"round {index}: bid must be non-negative, got {value!r}")
    return number


def _number(value: Any, name: str) -> Decimal | None:
    """Validate a finite number and return it as a ``Decimal``, or ``None`` if negative."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    try:
        # Decimal parsing is exact and never depends on the caller's context.
        number = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        return None
    # Normalize signed zeros so ``Decimal("-0") == Decimal("0")``.
    return _ZERO if number == 0 else number
