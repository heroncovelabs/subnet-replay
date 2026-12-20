"""Cold-start miner ramp-up analysis: time from first bid to first accepted delivery.

Pure Python standard library.  Each record is a mapping or an object
exposing the same attributes:

``miner``
    Non-empty string identifying the miner.  Miners are reported in
    ascending name order, so identical inputs always yield identical output
    whatever order the records were supplied in.
``kind``
    Optional, default :data:`DELIVERY` (case-insensitive, surrounding
    whitespace ignored).  One of :data:`EVENT_KINDS`:

    ``bid``
        The miner placed a bid at the record's ``timestamp``.
    ``delivery``
        One delivery attempt completed at the record's ``timestamp``.  An
        accepted delivery is the first one that counts as the miner's ramp
        finish, so a delivery record must carry a boolean ``accepted``
        verdict and a delivery listed without one is rejected.
    ``rejection`` (alias ``rejected``)
        A delivery the miner attempted and that was rejected at the
        record's ``timestamp``.  It is not required to carry a verdict.
    ``acceptance`` (alias ``accepted``)
        A delivery the miner made that was accepted at the record's
        ``timestamp``.

    Any other kind raises :class:`ValueError`.  Unrecognised extra keys
    (hotkeys, payloads, secrets) are ignored and never reach the result or
    error messages.
``timestamp``
    Unix epoch seconds (finite, non-negative ``int``/``float``, ``bool``
    rejected) or a :class:`~datetime.datetime`; naive datetimes are taken as
    UTC.
``accepted``
    Boolean verdict of a ``delivery`` record (required there).  For an
    ``acceptance`` / ``rejection`` record it is optional; when present it
    must agree with the kind.  It is ignored for ``bid`` records.

Per miner, the *first bid* is the earliest bid timestamp and the *first
accepted delivery* is the earliest accepted delivery timestamp.  The ramp
duration is their difference in seconds, computed from the exact decimal
values of the timestamps (never from a float difference of two epoch
values) so it is ``0.0`` for a miner whose first bid and first accepted
delivery share an instant.

``MinerRamp``
    One record per miner, ordered by miner name:

    ``miner``
        The miner name.
    ``first_bid_at``
        Earliest bid timestamp in epoch seconds, ``None`` when the miner
        never bid.
    ``first_accepted_at``
        Earliest accepted delivery timestamp in epoch seconds, ``None``
        when the miner was never accepted.
    ``ramp_seconds``
        ``first_accepted_at - first_bid_at`` (float), ``None`` unless both
        exist.
    ``ramped``
        ``True`` when the miner bid and was accepted; an accepted delivery
        without any bid, or bids never followed by an accepted delivery,
        do not count as a completed ramp.
    ``bid_count``, ``accepted_count``, ``rejected_count``
        Number of bid, accepted-delivery and rejected-delivery records for
        the miner (a ``delivery`` record counts according to its verdict).
    ``accepted_before_bid``
        ``True`` when the miner's earliest accepted delivery precedes its
        earliest bid; that instant cannot be a cold-start ramp, so
        ``ramp_seconds`` is ``None`` while the flag records the anomaly.

``RampSummary``
    The deterministic cohort summary returned by
    :func:`analyzeColdStartRamp`:

    ``miners``
        One :class:`MinerRamp` per miner, in miner-name order.
    ``ramped_count``
        Number of miners that completed a ramp.
    ``unramped_count``
        Number of miners that did not, i.e. ``len(miners) -
        ramped_count``.
    ``percentiles``
        ``RAMP_PERCENTILES`` mapped to the nearest-rank percentiles of the
        ramped miners' ``ramp_seconds`` (the value at 1-based rank
        ``ceil(p / 100 * n)`` of the sorted durations), so every value is an
        observed duration and never interpolated.  Empty (every value
        ``None``) when no miner completed a ramp.

``analyzeColdStartRamp(records)``
    Returns one :class:`RampSummary`.  Raises :class:`TypeError` when
    ``records`` is not an iterable of mappings or objects, and
    :class:`ValueError` for a malformed record.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Any

__all__ = [
    "ACCEPTANCE",
    "ACCEPTED",
    "BID",
    "DELIVERY",
    "EVENT_KINDS",
    "RAMP_PERCENTILES",
    "REJECTED",
    "REJECTION",
    "MinerRamp",
    "RampSummary",
    "analyzeColdStartRamp",
]

#: Event kinds, as written on records.
BID = "bid"
DELIVERY = "delivery"
ACCEPTANCE = "acceptance"
REJECTION = "rejection"

#: Alternate spellings accepted on records for :data:`ACCEPTANCE` and :data:`REJECTION`.
ACCEPTED = "accepted"
REJECTED = "rejected"

#: Every accepted record kind, in documented order.
EVENT_KINDS = (BID, DELIVERY, ACCEPTANCE, REJECTION, ACCEPTED, REJECTED)

#: Percentiles reported over the ramped miners' durations.
RAMP_PERCENTILES = (50, 90, 95, 99)

_KIND_ALIASES = {
    BID: BID,
    DELIVERY: DELIVERY,
    ACCEPTANCE: ACCEPTANCE,
    ACCEPTED: ACCEPTANCE,
    REJECTION: REJECTION,
    REJECTED: REJECTION,
}

_MISSING = object()

# Additions and subtractions never round in this context, whatever the
# magnitude of the operands or the caller's global decimal context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)


@dataclass(frozen=True)
class MinerRamp:
    """Cold-start ramp of one miner, from first bid to first accepted delivery.

    See the module docstring for the meaning of every field.  Equal inputs
    always produce equal, hashable values.
    """

    miner: str
    first_bid_at: float | None
    first_accepted_at: float | None
    ramp_seconds: float | None
    ramped: bool
    bid_count: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    accepted_before_bid: bool = False


@dataclass(frozen=True)
class RampSummary:
    """Deterministic cohort summary returned by :func:`analyzeColdStartRamp`.

    ``percentiles`` is a read-only mapping holding one entry per percentile
    in :data:`RAMP_PERCENTILES` (``None`` when no miner completed a ramp).
    ``ramp_count`` and ``ramp_seconds`` are the ramped miners' durations in
    miner-name order, the exact sequence the percentiles are taken over.
    """

    miners: tuple[MinerRamp, ...]
    ramped_count: int
    unramped_count: int
    percentiles: Mapping[int, float | None]
    ramp_count: int = 0
    ramp_seconds: tuple[float, ...] = ()

    @property
    def miner_count(self) -> int:
        """Number of miners seen, ramped or not."""
        return len(self.miners)

    def __hash__(self) -> int:
        return hash(
            (
                self.miners,
                self.ramped_count,
                self.unramped_count,
                tuple(self.percentiles.items()),
                self.ramp_count,
                self.ramp_seconds,
            )
        )

    def by_miner(self) -> dict[str, MinerRamp]:
        """The per-miner rows keyed by miner name, in miner-name order."""
        return {row.miner: row for row in self.miners}


class _Accumulator:
    """Mutable per-miner tally (internal)."""

    __slots__ = ("first_bid", "first_accepted", "bid_count", "accepted_count", "rejected_count")

    def __init__(self) -> None:
        self.first_bid: Decimal | None = None
        self.first_accepted: Decimal | None = None
        self.bid_count = 0
        self.accepted_count = 0
        self.rejected_count = 0

    def add_bid(self, moment: Decimal) -> None:
        self.bid_count += 1
        if self.first_bid is None or moment < self.first_bid:
            self.first_bid = moment

    def add_delivery(self, moment: Decimal, accepted: bool) -> None:
        if accepted:
            self.accepted_count += 1
            if self.first_accepted is None or moment < self.first_accepted:
                self.first_accepted = moment
        else:
            self.rejected_count += 1


def analyzeColdStartRamp(records: Iterable[Any]) -> RampSummary:
    """Measure each miner's ramp-up from its first bid to its first accepted delivery.

    ``records`` is an iterable of mappings or objects (see the module
    docstring for the accepted fields).  An empty iterable yields a summary
    with no miners and every percentile ``None``.  The result depends only
    on the set of records, never on their order.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        )

    accumulators: dict[str, _Accumulator] = {}
    for index, record in enumerate(records):
        miner, kind, moment, verdict = _parse(record, index)
        tally = accumulators.get(miner)
        if tally is None:
            tally = _Accumulator()
            accumulators[miner] = tally
        if kind == BID:
            tally.add_bid(moment)
        elif kind == DELIVERY:
            if verdict is None:
                raise ValueError(
                    f"record {index}: delivery record requires boolean 'accepted' (miner {miner!r})"
                )
            tally.add_delivery(moment, verdict)
        else:
            tally.add_delivery(moment, kind == ACCEPTANCE)

    miners = tuple(_ramp(miner, accumulators[miner]) for miner in sorted(accumulators))
    ramp_seconds = tuple(row.ramp_seconds for row in miners if row.ramp_seconds is not None)
    ordered = sorted(ramp_seconds)
    percentiles = {percentile: _nearest_rank(ordered, percentile) for percentile in RAMP_PERCENTILES}
    ramped = len(ramp_seconds)
    return RampSummary(
        miners=miners,
        ramped_count=ramped,
        unramped_count=len(miners) - ramped,
        percentiles=MappingProxyType(percentiles),
        ramp_count=ramped,
        ramp_seconds=ramp_seconds,
    )


def _ramp(miner: str, tally: _Accumulator) -> MinerRamp:
    first_bid = tally.first_bid
    first_accepted = tally.first_accepted
    accepted_before_bid = (
        first_bid is not None and first_accepted is not None and first_accepted < first_bid
    )
    if first_bid is not None and first_accepted is not None and not accepted_before_bid:
        duration: float | None = _duration_seconds(first_bid, first_accepted)
        ramped = True
    else:
        duration = None
        ramped = False
    return MinerRamp(
        miner=miner,
        first_bid_at=None if first_bid is None else float(first_bid),
        first_accepted_at=None if first_accepted is None else float(first_accepted),
        ramp_seconds=duration,
        ramped=ramped,
        bid_count=tally.bid_count,
        accepted_count=tally.accepted_count,
        rejected_count=tally.rejected_count,
        accepted_before_bid=accepted_before_bid,
    )


def _duration_seconds(first_bid: Decimal, first_accepted: Decimal) -> float:
    try:
        duration = float(_EXACT.subtract(first_accepted, first_bid))
    except OverflowError:
        raise ValueError("ramp duration overflows a float") from None
    if not math.isfinite(duration):
        raise ValueError("ramp duration overflows a float")
    return duration


def _nearest_rank(ordered: list[float], percentile: int) -> float | None:
    if not ordered:
        return None
    # Integer arithmetic gives the exact 1-based rank ceil(percentile / 100 * n).
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _parse(record: Any, index: int) -> tuple[str, str, Decimal, bool | None]:
    label = f"record {index}"
    miner = _field(record, index, "miner")
    if not isinstance(miner, str) or not miner.strip():
        raise ValueError(f"{label}: miner must be a non-empty string")
    label = f"record {index} (miner {miner!r})"
    kind = _kind(_field(record, index, "kind", optional=True), label)
    moment = _epoch_seconds(_field(record, index, "timestamp"), label)
    verdict: bool | None = None
    if kind in (DELIVERY, ACCEPTANCE, REJECTION):
        raw = _field(record, index, "accepted", optional=True)
        if raw is _MISSING:
            raw = None
        if raw is not None and not isinstance(raw, bool):
            raise ValueError(f"{label}: accepted must be a bool")
        if kind == DELIVERY:
            verdict = raw
        elif raw is not None and raw != (kind == ACCEPTANCE):
            raise ValueError(f"{label}: 'accepted' contradicts the {kind!r} kind")
    return miner, kind, moment, verdict


def _field(record: Any, index: int, name: str, *, optional: bool = False) -> Any:
    if isinstance(record, Mapping):
        if name in record:
            return record[name]
    elif hasattr(record, name):
        return getattr(record, name)
    if optional:
        return _MISSING
    if isinstance(record, Mapping) or (hasattr(record, "miner") and hasattr(record, "timestamp")):
        raise ValueError(f"record {index}: missing required field {name!r}")
    raise TypeError(f"record {index} must be a mapping or object, got {type(record).__name__}")


def _kind(value: Any, label: str) -> str:
    if value is _MISSING or value is None:
        return DELIVERY
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _KIND_ALIASES:
            return _KIND_ALIASES[normalized]
    raise ValueError(f"{label}: kind must be one of {EVENT_KINDS}, got {value!r}")


def _epoch_seconds(value: Any, label: str) -> Decimal:
    """Validate a timestamp and return its exact decimal epoch seconds."""
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        text = repr(moment.timestamp())
    elif isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(
            f"{label}: timestamp must be epoch seconds or a datetime, got {type(value).__name__}"
        )
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label}: timestamp must be finite and non-negative, got {value!r}")
        text = repr(value)
    else:
        # int and Decimal convert exactly through their decimal text.
        text = str(value)
    try:
        seconds = Decimal(text)
    except decimal.DecimalException:
        raise ValueError(f"{label}: timestamp must be finite and non-negative") from None
    if not seconds.is_finite() or seconds < 0:
        raise ValueError(f"{label}: timestamp must be finite and non-negative, got {value!r}")
    # Normalize negative zero so it compares equal to a plain zero.
    return _ZERO if seconds == 0 else seconds
