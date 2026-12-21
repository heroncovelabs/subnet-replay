"""Rank runtime profiles by queued demand against qualified active supply (pure stdlib).

Inputs are two iterables of mappings:

* ``tasks`` -- one mapping per queued task with a ``profile`` key naming the
  runtime profile the task needs.
* ``workers`` -- one mapping per worker with ``worker_id`` (non-empty str,
  unique), ``active`` (bool) and ``profiles`` (non-empty list or tuple of
  profile names the worker is qualified for).

Profile names are matched case-insensitively after stripping whitespace and
must be one of :data:`PROFILES` (``python``, ``node``, ``go``, ``rust``). A
worker counts as supply for every profile it is qualified for, but only while
it is active.

Every known profile appears in the report, even with no demand or supply.
Profiles are ranked by pressure: profiles with queued demand and no qualified
active worker come first, then by demand-per-worker ratio (descending), then
by queued count (descending), then by profile name, so identical inputs
always yield identical output regardless of input order.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PROFILES", "ProfileGap", "build_profile_gap_report", "render_profile_gap_markdown"]

PROFILES: tuple[str, ...] = ("python", "node", "go", "rust")

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class ProfileGap:
    """Queued demand and qualified active supply for one runtime profile."""

    profile: str
    queued: int
    qualified_active: int

    @property
    def gap(self) -> int:
        """Queued tasks in excess of qualified active workers (negative means spare supply)."""
        return self.queued - self.qualified_active

    @property
    def unsupplied(self) -> bool:
        """True when tasks are queued but no qualified worker is active."""
        return self.queued > 0 and self.qualified_active == 0

    @property
    def demand_ratio(self) -> float | None:
        """Queued tasks per qualified active worker; ``None`` when there is no supply."""
        if self.qualified_active == 0:
            return None
        return self.queued / self.qualified_active


def _require_iterable(value: Any, name: str) -> None:
    if value is None or isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of mappings")


def _normalize_profile(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: profile must be a non-empty string, got {value!r}")
    profile = value.strip().lower()
    if profile not in PROFILES:
        raise ValueError(f"{where}: unknown profile {value!r}, expected one of {', '.join(PROFILES)}")
    return profile


def _count_demand(tasks: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    _require_iterable(tasks, "tasks")
    queued = dict.fromkeys(PROFILES, 0)
    for index, task in enumerate(tasks):
        if not isinstance(task, Mapping):
            raise TypeError(f"task {index}: must be a mapping, got {type(task).__name__}")
        queued[_normalize_profile(task.get("profile"), f"task {index}")] += 1
    return queued


def _count_supply(workers: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    _require_iterable(workers, "workers")
    supply = dict.fromkeys(PROFILES, 0)
    seen: set[str] = set()
    for index, worker in enumerate(workers):
        where = f"worker {index}"
        if not isinstance(worker, Mapping):
            raise TypeError(f"{where}: must be a mapping, got {type(worker).__name__}")
        worker_id = worker.get("worker_id")
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError(f"{where}: worker_id must be a non-empty string, got {worker_id!r}")
        worker_id = worker_id.strip()
        if worker_id in seen:
            raise ValueError(f"{where}: duplicate worker_id {worker_id!r}")
        seen.add(worker_id)
        active = worker.get("active")
        if not isinstance(active, bool):
            raise ValueError(f"{where}: active must be a bool, got {active!r}")
        raw_profiles = worker.get("profiles")
        if not isinstance(raw_profiles, (list, tuple)) or not raw_profiles:
            raise ValueError(f"{where}: profiles must be a non-empty list or tuple, got {raw_profiles!r}")
        profiles = {_normalize_profile(value, where) for value in raw_profiles}
        if active:
            for profile in profiles:
                supply[profile] += 1
    return supply


def _rank_key(entry: ProfileGap) -> tuple[bool, float, int, str]:
    ratio = entry.demand_ratio
    return (not entry.unsupplied, -(ratio or 0.0), -entry.queued, entry.profile)


def build_profile_gap_report(
    tasks: Iterable[Mapping[str, Any]],
    workers: Iterable[Mapping[str, Any]],
) -> list[ProfileGap]:
    """Return one :class:`ProfileGap` per known profile, ranked by demand pressure.

    Raises :class:`TypeError` when ``tasks`` or ``workers`` is not an iterable
    of mappings and :class:`ValueError` for a malformed task or worker.
    """
    queued = _count_demand(tasks)
    supply = _count_supply(workers)
    entries = [ProfileGap(profile, queued[profile], supply[profile]) for profile in PROFILES]
    return sorted(entries, key=_rank_key)


def _format_ratio(entry: ProfileGap) -> str:
    ratio = entry.demand_ratio
    if ratio is None:
        return "unsupplied" if entry.unsupplied else "n/a"
    return f"{ratio:.2f}"


def render_profile_gap_markdown(report: Iterable[ProfileGap]) -> str:
    """Render a ranked report as a Markdown table signed by the Ormas team."""
    header = ["rank", "profile", "queued", "qualified active", "gap", "demand per worker"]
    lines = [
        "# Runtime profile supply vs demand",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for rank, entry in enumerate(report, start=1):
        if not isinstance(entry, ProfileGap):
            raise TypeError(f"report entry {rank - 1}: must be a ProfileGap, got {type(entry).__name__}")
        values = [rank, entry.profile, entry.queued, entry.qualified_active, entry.gap, _format_ratio(entry)]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"
