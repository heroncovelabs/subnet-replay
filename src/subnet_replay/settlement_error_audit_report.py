"""Settlement-error receipt audit (pure Python standard library).

A miner should only be scored on what it controls.  When a gateway or the
receipt store fails to settle a delivery, the miner did nothing wrong, yet a
naive reliability score counts that receipt as a miss.  This audit separates
settlement failures from genuine miner delivery misses so reliability scores
stay fair.  It lives in the public repo and reads only receipt fields; it
needs nothing from the private repo.

Each receipt is a mapping or an object exposing the same attributes:

``receipt_id``
    Non-empty ``str``, unique within the input.
``miner_uid``
    Non-negative ``int`` (``bool`` rejected).
``outcome``
    One of:

    ``"delivered"``
        The miner delivered and the receipt settled.
    ``"miner_miss"``
        The miner failed to deliver (timeout, empty or invalid response).
    ``"gateway_error"``
        The miner's delivery could not be settled because the gateway failed.
    ``"store_error"``
        The miner's delivery could not be settled because the receipt store
        failed.

For every miner the audit reports a :class:`MinerSettlementAudit` with two
reliability figures:

``raw_reliability``
    ``delivered / total``: every non-delivered receipt counts against the miner.
``adjusted_reliability``
    ``delivered / (delivered + miner_misses)``: settlement errors are excluded,
    so only misses the miner caused count against it.  ``None`` when every
    receipt of the miner was a settlement error.

``auditSettlementErrors(receipts)`` returns a :class:`SettlementErrorAudit`
with miners sorted by ``miner_uid``, so the result never depends on input
order.  It raises :class:`TypeError` when ``receipts`` is not an iterable of
mappings or objects and :class:`ValueError` for a malformed receipt or a
repeated ``receipt_id``.  ``renderSettlementErrorAudit(audit)`` formats the
audit as Markdown signed by The Ormas team.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MinerSettlementAudit",
    "SettlementErrorAudit",
    "auditSettlementErrors",
    "renderSettlementErrorAudit",
]

OUTCOMES = ("delivered", "miner_miss", "gateway_error", "store_error")
SIGNATURE = "The Ormas team"
_MISSING = object()


@dataclass(frozen=True)
class MinerSettlementAudit:
    """Receipt counts and reliability figures for one miner."""

    miner_uid: int
    total: int
    delivered: int
    miner_misses: int
    gateway_errors: int
    store_errors: int

    @property
    def settlement_errors(self) -> int:
        """Receipts that failed to settle through no fault of the miner."""
        return self.gateway_errors + self.store_errors

    @property
    def raw_reliability(self) -> float:
        """Delivered share of all receipts, settlement errors included."""
        return self.delivered / self.total

    @property
    def adjusted_reliability(self) -> float | None:
        """Delivered share of receipts the miner is accountable for."""
        accountable = self.delivered + self.miner_misses
        return self.delivered / accountable if accountable else None

    def to_dict(self) -> dict[str, Any]:
        """The miner audit as a plain dict with a fixed key order."""
        return {
            "miner_uid": self.miner_uid,
            "total": self.total,
            "delivered": self.delivered,
            "miner_misses": self.miner_misses,
            "gateway_errors": self.gateway_errors,
            "store_errors": self.store_errors,
            "settlement_errors": self.settlement_errors,
            "raw_reliability": self.raw_reliability,
            "adjusted_reliability": self.adjusted_reliability,
        }


@dataclass(frozen=True)
class SettlementErrorAudit:
    """Per-miner audits plus network-wide totals."""

    miners: tuple[MinerSettlementAudit, ...]

    @property
    def total(self) -> int:
        return sum(miner.total for miner in self.miners)

    @property
    def miner_misses(self) -> int:
        return sum(miner.miner_misses for miner in self.miners)

    @property
    def gateway_errors(self) -> int:
        return sum(miner.gateway_errors for miner in self.miners)

    @property
    def store_errors(self) -> int:
        return sum(miner.store_errors for miner in self.miners)

    @property
    def settlement_errors(self) -> int:
        return self.gateway_errors + self.store_errors

    def to_dict(self) -> dict[str, Any]:
        """The audit as a plain dict with a fixed key order."""
        return {
            "total": self.total,
            "miner_misses": self.miner_misses,
            "gateway_errors": self.gateway_errors,
            "store_errors": self.store_errors,
            "settlement_errors": self.settlement_errors,
            "miners": [miner.to_dict() for miner in self.miners],
        }


def auditSettlementErrors(receipts: Iterable[Any]) -> SettlementErrorAudit:
    """Split ``receipts`` into miner misses and settlement errors per miner."""
    if receipts is None or isinstance(receipts, (str, bytes, Mapping)):
        raise TypeError(
            f"receipts must be an iterable of mappings or objects, got {type(receipts).__name__}"
        )
    try:
        iterator = iter(receipts)
    except TypeError:
        raise TypeError(
            f"receipts must be an iterable of mappings or objects, got {type(receipts).__name__}"
        ) from None

    seen: set[str] = set()
    counts: dict[int, dict[str, int]] = {}
    for index, receipt in enumerate(iterator):
        receipt_id, miner_uid, outcome = _parse(receipt, index)
        if receipt_id in seen:
            raise ValueError(f"duplicate receipt_id {receipt_id!r}")
        seen.add(receipt_id)
        tally = counts.setdefault(miner_uid, dict.fromkeys(OUTCOMES, 0))
        tally[outcome] += 1

    return SettlementErrorAudit(
        miners=tuple(
            MinerSettlementAudit(
                miner_uid=miner_uid,
                total=sum(tally.values()),
                delivered=tally["delivered"],
                miner_misses=tally["miner_miss"],
                gateway_errors=tally["gateway_error"],
                store_errors=tally["store_error"],
            )
            for miner_uid, tally in sorted(counts.items())
        )
    )


def renderSettlementErrorAudit(audit: SettlementErrorAudit) -> str:
    """Format ``audit`` as a Markdown report signed by The Ormas team."""
    if not isinstance(audit, SettlementErrorAudit):
        raise TypeError(f"audit must be a SettlementErrorAudit, got {type(audit).__name__}")
    lines = [
        "# Settlement-error audit",
        "",
        f"Receipts: {audit.total}; miner misses: {audit.miner_misses}; "
        f"settlement errors: {audit.settlement_errors} "
        f"(gateway {audit.gateway_errors}, store {audit.store_errors}).",
        "",
        "| Miner | Receipts | Delivered | Miner misses | Gateway errors | Store errors "
        "| Raw reliability | Adjusted reliability |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for miner in audit.miners:
        adjusted = miner.adjusted_reliability
        lines.append(
            f"| {miner.miner_uid} | {miner.total} | {miner.delivered} | {miner.miner_misses} "
            f"| {miner.gateway_errors} | {miner.store_errors} "
            f"| {miner.raw_reliability:.4f} | {'n/a' if adjusted is None else f'{adjusted:.4f}'} |"
        )
    lines += ["", f"— {SIGNATURE}", ""]
    return "\n".join(lines)


def _parse(receipt: Any, index: int) -> tuple[str, int, str]:
    label = f"receipt {index}"
    receipt_id = _field(receipt, "receipt_id", label)
    if not isinstance(receipt_id, str) or not receipt_id:
        raise ValueError(f"{label}: receipt_id must be a non-empty str, got {receipt_id!r}")
    miner_uid = _field(receipt, "miner_uid", label)
    if isinstance(miner_uid, bool) or not isinstance(miner_uid, int) or miner_uid < 0:
        raise ValueError(f"{label}: miner_uid must be a non-negative int, got {miner_uid!r}")
    outcome = _field(receipt, "outcome", label)
    if not isinstance(outcome, str) or outcome not in OUTCOMES:
        raise ValueError(f"{label}: outcome must be one of {OUTCOMES}, got {outcome!r}")
    return receipt_id, miner_uid, outcome


def _field(receipt: Any, name: str, label: str) -> Any:
    if isinstance(receipt, Mapping):
        value = receipt.get(name, _MISSING)
    elif receipt is None or isinstance(receipt, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(receipt).__name__}")
    else:
        value = getattr(receipt, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value
