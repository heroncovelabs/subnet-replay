"""Finality audit of a settlement streaming log (pure Python standard library).

Each log entry is a mapping or an object exposing the same attributes:

``seq``
    Stream sequence number (non-negative ``int``; ``bool`` rejected), unique
    within the log.
``settlement_id``
    Non-empty ``str`` naming the settlement the entry belongs to.
``status``
    ``"pending"`` when a balance is opened against the settlement, or
    ``"final"`` when the settlement is finalized.
``amount``
    Finite, non-negative ``int``/``float`` (``bool`` rejected).

The audit reports three kinds of :class:`FinalityFinding`:

``finality_gap``
    A run of sequence numbers missing between the lowest and highest observed
    ``seq``; ``first_seq``/``last_seq`` bound the missing run (inclusive),
    ``count`` is its length and ``amount`` is ``None``.
``duplicate_settlement``
    A settlement finalized more than once; ``first_seq``/``last_seq`` are its
    first and last ``final`` entries, ``count`` is the number of ``final``
    entries and ``amount`` sums the redundant (all but the first) finals.
``orphaned_balance``
    A settlement with ``pending`` entries but no ``final`` entry;
    ``first_seq``/``last_seq`` are its first and last ``pending`` entries,
    ``count`` is the number of ``pending`` entries and ``amount`` their sum.

Entries are processed in ``seq`` order, so findings depend only on the set of
entries, never on their input order.  Findings are sorted by ``first_seq``,
which is unique: sequence numbers never repeat, and a gap starts at a ``seq``
absent from the log.

``auditSettlementFinality(entries)`` returns a tuple of findings; it raises
:class:`TypeError` when ``entries`` is not an iterable of mappings or objects and
:class:`ValueError` for a malformed entry or a repeated ``seq``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FinalityFinding",
    "auditSettlementFinality",
]

_STATUSES = ("pending", "final")
_MISSING = object()


@dataclass(frozen=True)
class FinalityFinding:
    """One audit finding; see the module docstring for per-kind field meaning."""

    kind: str
    settlement_id: str | None
    first_seq: int
    last_seq: int
    count: int
    amount: float | None

    def to_dict(self) -> dict[str, Any]:
        """The finding as a plain dict with a fixed key order."""
        return {
            "kind": self.kind,
            "settlement_id": self.settlement_id,
            "first_seq": self.first_seq,
            "last_seq": self.last_seq,
            "count": self.count,
            "amount": self.amount,
        }


@dataclass(frozen=True)
class _Entry:
    seq: int
    settlement_id: str
    status: str
    amount: float


def auditSettlementFinality(entries: Iterable[Any]) -> tuple[FinalityFinding, ...]:
    """Audit ``entries`` for finality gaps, duplicate settlements and orphaned balances."""
    if entries is None or isinstance(entries, (str, bytes, Mapping)):
        raise TypeError(
            f"entries must be an iterable of mappings or objects, got {type(entries).__name__}"
        )
    try:
        iterator = iter(entries)
    except TypeError:
        raise TypeError(
            f"entries must be an iterable of mappings or objects, got {type(entries).__name__}"
        ) from None

    parsed = [_parse(entry, index) for index, entry in enumerate(iterator)]
    parsed.sort(key=lambda entry: entry.seq)
    for previous, current in zip(parsed, parsed[1:]):
        if previous.seq == current.seq:
            raise ValueError(f"duplicate seq {current.seq}")

    findings = _gaps(parsed) + _settlement_findings(parsed)
    findings.sort(key=lambda finding: finding.first_seq)
    return tuple(findings)


def _gaps(ordered: list[_Entry]) -> list[FinalityFinding]:
    gaps = []
    for previous, current in zip(ordered, ordered[1:]):
        if current.seq - previous.seq > 1:
            gaps.append(
                FinalityFinding(
                    kind="finality_gap",
                    settlement_id=None,
                    first_seq=previous.seq + 1,
                    last_seq=current.seq - 1,
                    count=current.seq - previous.seq - 1,
                    amount=None,
                )
            )
    return gaps


def _settlement_findings(ordered: list[_Entry]) -> list[FinalityFinding]:
    pending: dict[str, list[_Entry]] = {}
    final: dict[str, list[_Entry]] = {}
    for entry in ordered:
        target = final if entry.status == "final" else pending
        target.setdefault(entry.settlement_id, []).append(entry)

    findings = []
    for settlement_id, finals in final.items():
        if len(finals) > 1:
            findings.append(
                FinalityFinding(
                    kind="duplicate_settlement",
                    settlement_id=settlement_id,
                    first_seq=finals[0].seq,
                    last_seq=finals[-1].seq,
                    count=len(finals),
                    amount=math.fsum(entry.amount for entry in finals[1:]),
                )
            )
    for settlement_id, opened in pending.items():
        if settlement_id not in final:
            findings.append(
                FinalityFinding(
                    kind="orphaned_balance",
                    settlement_id=settlement_id,
                    first_seq=opened[0].seq,
                    last_seq=opened[-1].seq,
                    count=len(opened),
                    amount=math.fsum(entry.amount for entry in opened),
                )
            )
    return findings


def _parse(entry: Any, index: int) -> _Entry:
    label = f"entry {index}"
    seq = _field(entry, "seq", label)
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(f"{label}: seq must be a non-negative int, got {seq!r}")
    settlement_id = _field(entry, "settlement_id", label)
    if not isinstance(settlement_id, str) or not settlement_id:
        raise ValueError(f"{label}: settlement_id must be a non-empty str, got {settlement_id!r}")
    status = _field(entry, "status", label)
    if status not in _STATUSES:
        raise ValueError(f"{label}: status must be one of {_STATUSES}, got {status!r}")
    amount = _field(entry, "amount", label)
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError(f"{label}: amount must be a number, got {type(amount).__name__}")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"{label}: amount must be finite and non-negative, got {amount!r}")
    return _Entry(seq=seq, settlement_id=settlement_id, status=status, amount=float(amount))


def _field(entry: Any, name: str, label: str) -> Any:
    if isinstance(entry, Mapping):
        value = entry.get(name, _MISSING)
    elif entry is None or isinstance(entry, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(entry).__name__}")
    else:
        value = getattr(entry, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value
