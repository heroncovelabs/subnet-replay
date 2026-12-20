"""Read-only Gamma-mint batch credit burn-down simulator.

Each :class:`BatchCharge` records how much Gamma credit a batch minted and how
much of it has been spent. :func:`burn_down` turns those charges into
:class:`BurnRow` entries without mutating its input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

STATUS_COMPLETE = "complete"
STATUS_ACTIVE = "active"
STATUS_IDLE = "idle"


@dataclass(frozen=True)
class BatchCharge:
    """Gamma minted for a batch and the amount already spent from it."""

    batch_id: str
    gamma_minted: float
    gamma_spent: float

    def __post_init__(self) -> None:
        if self.gamma_minted < 0:
            raise ValueError(f"gamma_minted must be non-negative for batch {self.batch_id!r}")
        if self.gamma_spent < 0:
            raise ValueError(f"gamma_spent must be non-negative for batch {self.batch_id!r}")


@dataclass(frozen=True)
class BurnRow:
    """Burn-down state of a single batch."""

    batch_id: str
    remaining_gamma: float
    burn_pct: float
    status: str


def _burn_ratio_pct(minted: float, spent: float) -> float:
    """Percentage of minted Gamma that has been spent, capped at 100."""
    if minted == 0:
        return 100.0 if spent > 0 else 0.0
    return min(spent / minted * 100.0, 100.0)


def _status(pct: float) -> str:
    if pct >= 100.0:
        return STATUS_COMPLETE
    if pct > 0.0:
        return STATUS_ACTIVE
    return STATUS_IDLE


def burn_down(charges: Iterable[BatchCharge]) -> list[BurnRow]:
    """Return burn-down rows sorted by descending remaining Gamma, then batch id."""
    rows = []
    for charge in charges:
        pct = _burn_ratio_pct(charge.gamma_minted, charge.gamma_spent)
        rows.append(
            BurnRow(
                batch_id=charge.batch_id,
                remaining_gamma=max(charge.gamma_minted - charge.gamma_spent, 0),
                burn_pct=round(pct, 2),
                status=_status(pct),
            )
        )
    rows.sort(key=lambda row: (-row.remaining_gamma, row.batch_id))
    return rows
