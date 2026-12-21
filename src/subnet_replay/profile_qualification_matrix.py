"""Summarize qualified active worker capacity per runtime profile (pure stdlib).

Each worker is a mapping with:

* ``worker_id`` (non-empty str, surrounding whitespace is stripped, unique)
* ``active`` (bool)
* ``capacity`` (int >= 0, concurrent task slots the worker offers)
* ``qualified_profiles`` (iterable of profile names from :data:`PROFILES`,
  matched case-insensitively, each listed at most once)

Only active workers contribute supply. The matrix always holds one
:class:`ProfileSupply` row per profile in :data:`PROFILES` order, so identical
inputs always yield identical output regardless of the order of the workers.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PROFILES", "ProfileSupply", "ProfileSupplyMatrix", "build_profile_supply_matrix"]

PROFILES: tuple[str, ...] = ("python", "node", "pnpm", "go", "cargo")


@dataclass(frozen=True)
class ProfileSupply:
    """Qualified active supply for one runtime profile."""

    profile: str
    qualified_workers: int
    qualified_capacity: int
    active_capacity: int

    @property
    def capacity_share(self) -> float:
        """Fraction of all active capacity qualified for this profile (0.0 when none)."""
        return 0.0 if self.active_capacity == 0 else self.qualified_capacity / self.active_capacity


@dataclass(frozen=True)
class ProfileSupplyMatrix:
    """Per-profile supply rows plus fleet-wide active totals."""

    rows: tuple[ProfileSupply, ...]
    active_workers: int
    inactive_workers: int
    active_capacity: int

    @property
    def uncovered_profiles(self) -> tuple[str, ...]:
        """Profiles with no qualified active capacity, in :data:`PROFILES` order."""
        return tuple(row.profile for row in self.rows if row.qualified_capacity == 0)

    def to_markdown(self) -> str:
        """Render the matrix as a Markdown table ending with a fleet-wide active row."""
        header = ["profile", "qualified workers", "qualified capacity", "capacity share"]
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for row in self.rows:
            values = [row.profile, row.qualified_workers, row.qualified_capacity]
            lines.append("| " + " | ".join(map(str, values)) + f" | {row.capacity_share * 100:.2f}% |")
        lines.append(
            f"| **active** | {self.active_workers} | {self.active_capacity} | "
            f"{'100.00%' if self.active_capacity else 'n/a'} |"
        )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class _Worker:
    worker_id: str
    active: bool
    capacity: int
    profiles: frozenset[str]


def _parse_profiles(value: Any, index: int) -> frozenset[str]:
    if value is None or isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"worker {index}: qualified_profiles must be an iterable of profile names")
    profiles: set[str] = set()
    for name in value:
        if not isinstance(name, str) or name.strip().lower() not in PROFILES:
            raise ValueError(f"worker {index}: unknown profile {name!r}; expected one of {PROFILES}")
        profile = name.strip().lower()
        if profile in profiles:
            raise ValueError(f"worker {index}: duplicate profile {profile!r}")
        profiles.add(profile)
    return frozenset(profiles)


def _parse_worker(worker: Any, index: int) -> _Worker:
    if not isinstance(worker, Mapping):
        raise TypeError(f"worker {index}: must be a mapping, got {type(worker).__name__}")
    worker_id = worker.get("worker_id")
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError(f"worker {index}: worker_id must be a non-empty string, got {worker_id!r}")
    active = worker.get("active")
    if not isinstance(active, bool):
        raise ValueError(f"worker {index}: active must be a bool, got {active!r}")
    capacity = worker.get("capacity")
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
        raise ValueError(f"worker {index}: capacity must be a non-negative int, got {capacity!r}")
    profiles = _parse_profiles(worker.get("qualified_profiles"), index)
    return _Worker(worker_id.strip(), active, capacity, profiles)


def _parse(workers: Iterable[Mapping[str, Any]]) -> list[_Worker]:
    if workers is None or isinstance(workers, (str, bytes, Mapping)) or not isinstance(workers, Iterable):
        raise TypeError("workers must be an iterable of mappings")
    parsed: list[_Worker] = []
    seen: set[str] = set()
    for index, raw in enumerate(workers):
        worker = _parse_worker(raw, index)
        if worker.worker_id in seen:
            raise ValueError(f"worker {index}: duplicate worker_id {worker.worker_id!r}")
        seen.add(worker.worker_id)
        parsed.append(worker)
    return parsed


def build_profile_supply_matrix(workers: Iterable[Mapping[str, Any]]) -> ProfileSupplyMatrix:
    """Build the runtime-profile supply matrix for ``workers``.

    Raises :class:`TypeError` when ``workers`` is not an iterable of mappings
    (or a worker's ``qualified_profiles`` is not an iterable of names) and
    :class:`ValueError` for a malformed worker, an unknown or repeated
    profile, or a duplicate ``worker_id``.
    """
    parsed = _parse(workers)
    active = [worker for worker in parsed if worker.active]
    active_capacity = sum(worker.capacity for worker in active)
    rows = tuple(
        ProfileSupply(
            profile=profile,
            qualified_workers=sum(1 for worker in active if profile in worker.profiles),
            qualified_capacity=sum(worker.capacity for worker in active if profile in worker.profiles),
            active_capacity=active_capacity,
        )
        for profile in PROFILES
    )
    return ProfileSupplyMatrix(
        rows=rows,
        active_workers=len(active),
        inactive_workers=len(parsed) - len(active),
        active_capacity=active_capacity,
    )
