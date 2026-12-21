"""Marketplace decentralization index over public repo miner acceptance shares (pure stdlib).

Each acceptance record is a :class:`AcceptanceRecord` or a mapping / object
supplying:

``miner``
    Non-empty string identifying the miner. It is anonymized with
    :func:`anonymize_miner` before it reaches any output, so raw identifiers
    (hotkeys, handles) never appear in reports or error messages.
``accepted``
    Count of Graded deliveries accepted for the miner: a non-negative
    ``int`` (``bool`` rejected).
``repo``
    Repository visibility, :data:`PUBLIC_REPO` or :data:`PRIVATE_REPO`
    (case-insensitive, surrounding whitespace ignored, ``"public repo"`` and
    ``"private repo"`` accepted as spellings). Only public repo records
    contribute to the index; private repo records are counted in
    ``excluded_private_records`` and otherwise ignored.

Records for the same miner are summed. With ``s_i`` each miner's share of
all public repo accepted deliveries, :func:`compute_concentration` reports:

``gini``
    Gini coefficient of the per-miner accepted counts sorted ascending
    (``x_1 <= ... <= x_n``)::

        gini = 2 * sum(i * x_i) / (n * sum(x)) - (n + 1) / n

    ``0.0`` means every miner won equally; it approaches ``1.0`` as one
    miner takes everything. A single miner scores ``0.0`` (no inequality
    among one participant); read ``hhi`` for that monopoly case.
``hhi``
    Herfindahl-Hirschman index ``sum(s_i ** 2)`` in ``[1/n, 1]``;
    ``hhi_points`` is the same on the conventional ``0..10000`` scale.
``normalized_hhi``
    ``(hhi - 1/n) / (1 - 1/n)`` in ``[0, 1]``; ``1.0`` for a single miner.
``effective_miners``
    ``1 / hhi``, the number of equally sized miners with the same HHI.
``concentration``
    :data:`UNCONCENTRATED` below :data:`MODERATE_HHI_POINTS`,
    :data:`HIGHLY_CONCENTRATED` above :data:`HIGH_HHI_POINTS`, otherwise
    :data:`MODERATELY_CONCENTRATED`.

Miners with zero accepted deliveries count as participants (they raise the
Gini and lower the minimum HHI). An index needs at least one accepted public
repo delivery; otherwise :class:`ValueError` is raised. Sums use
:func:`math.fsum` and miners are ordered by anonymized id, so identical inputs
yield identical output regardless of record order.

The Ormas team
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HIGHLY_CONCENTRATED",
    "HIGH_HHI_POINTS",
    "MODERATELY_CONCENTRATED",
    "MODERATE_HHI_POINTS",
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "UNCONCENTRATED",
    "AcceptanceRecord",
    "ConcentrationReport",
    "MinerShare",
    "anonymize_miner",
    "compute_concentration",
    "gini_coefficient",
    "herfindahl_hirschman_index",
]

#: Repository visibility values a record can carry.
PUBLIC_REPO = "public"
PRIVATE_REPO = "private"
_REPO_ALIASES = {
    "public": PUBLIC_REPO,
    "public repo": PUBLIC_REPO,
    "private": PRIVATE_REPO,
    "private repo": PRIVATE_REPO,
}

#: Concentration bands on the ``0..10000`` HHI point scale.
MODERATE_HHI_POINTS = 1500.0
HIGH_HHI_POINTS = 2500.0
UNCONCENTRATED = "unconcentrated"
MODERATELY_CONCENTRATED = "moderately_concentrated"
HIGHLY_CONCENTRATED = "highly_concentrated"

_ANON_PREFIX = "miner-"
_ANON_DIGEST_CHARS = 12
_MISSING = object()


@dataclass(frozen=True)
class AcceptanceRecord:
    """Graded deliveries accepted for one miner in one repo visibility."""

    miner: str
    accepted: int
    repo: str = PUBLIC_REPO

    def __post_init__(self) -> None:
        object.__setattr__(self, "miner", _miner_name(self.miner, "record"))
        object.__setattr__(self, "accepted", _accepted_count(self.accepted, "record"))
        object.__setattr__(self, "repo", _repo_kind(self.repo, "record"))


@dataclass(frozen=True)
class MinerShare:
    """One anonymized miner's slice of public repo accepted deliveries."""

    miner_id: str
    accepted: int
    share: float


@dataclass(frozen=True)
class ConcentrationReport:
    """Decentralization indices over public repo miner acceptance shares."""

    miner_count: int
    total_accepted: int
    gini: float
    hhi: float
    hhi_points: float
    normalized_hhi: float
    effective_miners: float
    top_share: float
    concentration: str
    shares: tuple[MinerShare, ...]
    excluded_private_records: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready view; miners appear only under anonymized ids."""
        return {
            "repo": PUBLIC_REPO,
            "miner_count": self.miner_count,
            "total_accepted": self.total_accepted,
            "gini": self.gini,
            "hhi": self.hhi,
            "hhi_points": self.hhi_points,
            "normalized_hhi": self.normalized_hhi,
            "effective_miners": self.effective_miners,
            "top_share": self.top_share,
            "concentration": self.concentration,
            "excluded_private_records": self.excluded_private_records,
            "shares": [
                {"miner_id": item.miner_id, "accepted": item.accepted, "share": item.share}
                for item in self.shares
            ],
        }


def anonymize_miner(miner: str) -> str:
    """Return a stable, non-reversible label such as ``miner-1a2b3c4d5e6f``."""
    name = _miner_name(miner, "miner")
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return _ANON_PREFIX + digest[:_ANON_DIGEST_CHARS]


def gini_coefficient(values: Iterable[int | float]) -> float:
    """Gini coefficient of non-negative finite ``values`` with a positive sum."""
    ordered = sorted(_non_negative_values(values, "values"))
    total = math.fsum(ordered)
    if total <= 0:
        raise ValueError("values must have a positive sum")
    n = len(ordered)
    weighted = math.fsum(rank * value for rank, value in enumerate(ordered, start=1))
    return _clamp(2.0 * weighted / (n * total) - (n + 1) / n)


def herfindahl_hirschman_index(values: Iterable[int | float]) -> float:
    """HHI (``sum(share ** 2)`` in ``[1/n, 1]``) of non-negative finite ``values``."""
    items = _non_negative_values(values, "values")
    total = math.fsum(items)
    if total <= 0:
        raise ValueError("values must have a positive sum")
    return _clamp(math.fsum((value / total) ** 2 for value in items))


def compute_concentration(records: Iterable[Any]) -> ConcentrationReport:
    """Compute Gini and HHI concentration over public repo acceptance records.

    Raises :class:`TypeError` when ``records`` is not an iterable of records,
    and :class:`ValueError` for malformed records or when no public repo
    delivery was accepted.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"records must be an iterable of acceptance records, got {type(records).__name__}"
        )

    totals: dict[str, int] = {}
    excluded = 0
    for index, raw in enumerate(records):
        miner, accepted, repo = _extract(raw, index)
        if repo != PUBLIC_REPO:
            excluded += 1
            continue
        miner_id = anonymize_miner(miner)
        totals[miner_id] = totals.get(miner_id, 0) + accepted

    total = sum(totals.values())
    if total == 0:
        raise ValueError("no accepted public repo deliveries to index")

    miner_ids = sorted(totals)
    counts = [totals[miner_id] for miner_id in miner_ids]
    n = len(counts)
    hhi = herfindahl_hirschman_index(counts)
    normalized = 1.0 if n == 1 else _clamp((hhi - 1.0 / n) / (1.0 - 1.0 / n))
    hhi_points = hhi * 10000.0
    shares = tuple(
        MinerShare(miner_id=miner_id, accepted=totals[miner_id], share=totals[miner_id] / total)
        for miner_id in miner_ids
    )
    return ConcentrationReport(
        miner_count=n,
        total_accepted=total,
        gini=gini_coefficient(counts),
        hhi=hhi,
        hhi_points=hhi_points,
        normalized_hhi=normalized,
        effective_miners=1.0 / hhi,
        top_share=max(counts) / total,
        concentration=_band(hhi_points),
        shares=shares,
        excluded_private_records=excluded,
    )


def _band(hhi_points: float) -> str:
    if hhi_points < MODERATE_HHI_POINTS:
        return UNCONCENTRATED
    if hhi_points > HIGH_HHI_POINTS:
        return HIGHLY_CONCENTRATED
    return MODERATELY_CONCENTRATED


def _clamp(value: float) -> float:
    """Clamp float noise into ``[0.0, 1.0]``."""
    return min(1.0, max(0.0, value))


def _non_negative_values(values: Iterable[Any], name: str) -> list[float]:
    if values is None or isinstance(values, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable of numbers, got {type(values).__name__}")
    items: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be a number, got {type(value).__name__}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name}[{index}] must be a finite number >= 0")
        items.append(float(value))
    if not items:
        raise ValueError(f"{name} must not be empty")
    return items


def _extract(raw: Any, index: int) -> tuple[str, int, str]:
    if isinstance(raw, AcceptanceRecord):
        return raw.miner, raw.accepted, raw.repo
    where = f"record {index}"
    miner = _miner_name(_field(raw, index, "miner"), where)
    accepted = _accepted_count(_field(raw, index, "accepted"), where)
    repo = _repo_kind(_field(raw, index, "repo"), where)
    return miner, accepted, repo


def _field(raw: Any, index: int, name: str) -> Any:
    if isinstance(raw, Mapping):
        value = raw.get(name, _MISSING)
    else:
        value = getattr(raw, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"record {index}: missing required field {name!r}")
    return value


def _miner_name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: miner must be a non-empty string")
    return value


def _accepted_count(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: accepted must be an int >= 0, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{where}: accepted must be an int >= 0")
    return value


def _repo_kind(value: Any, where: str) -> str:
    if isinstance(value, str):
        kind = _REPO_ALIASES.get(value.strip().lower())
        if kind is not None:
            return kind
    raise ValueError(f"{where}: repo must be {PUBLIC_REPO!r} or {PRIVATE_REPO!r}")
