"""Estimate how long a post-outage task backlog takes to drain (pure stdlib).

After an outage each repo kind carries a backlog of two parts:

``queued_tasks``
    Tasks that queued up while miners were unavailable.
``recovered_tasks``
    In-flight tasks recovered from the outage and re-queued.  They are put at
    the head of the queue, so they are served before ``queued_tasks``.

Each backlog is described by a :class:`RepoBacklog` (or a mapping / object
carrying the same fields) for either the ``"public repo"`` or the
``"private repo"`` miner pool:

``repo``
    ``"public repo"`` or ``"private repo"``; each may appear at most once.
``queued_tasks``, ``recovered_tasks``, ``active_miners``
    Non-bool integers ``>= 0``.
``tasks_per_miner_hour``
    Finite, non-negative ``int``/``float`` (``bool`` rejected): tasks one
    active miner completes per hour.
``arrival_tasks_per_hour`` (optional, default ``0``)
    Same form: new tasks still arriving while the backlog drains.

The pool's capacity is ``active_miners * tasks_per_miner_hour`` tasks per
hour and its headroom is ``capacity - arrival``.  Arrivals queue behind the
backlog, so:

* recovered tasks clear after ``recovered_tasks / capacity`` hours;
* the queue empties after ``(queued_tasks + recovered_tasks) / headroom``
  hours.

A part that is empty clears at ``0.0`` hours.  A non-empty part that can
never clear (no capacity, or no positive headroom for the whole queue) has a
clear time of ``None``.  The overall clear time is the slowest repo's, and
``None`` when any repo never clears; the ``bottleneck_repo`` is that slowest
repo (``None`` when every backlog is empty).

:func:`estimate_backlog_drain` returns a :class:`BacklogDrainEstimate` whose
rows are always in ``("public repo", "private repo")`` order, so identical
inputs give identical output whatever order they were supplied in.
:func:`render_backlog_drain` renders it as plain ASCII text.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "REPO_KINDS",
    "BacklogDrainEstimate",
    "RepoBacklog",
    "RepoDrainEstimate",
    "estimate_backlog_drain",
    "render_backlog_drain",
]

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
#: Supported repo kinds, in report order.
REPO_KINDS = (PUBLIC_REPO, PRIVATE_REPO)

_SIGNATURE = "The Ormas team"
_MISSING = object()


@dataclass(frozen=True)
class RepoBacklog:
    """One repo kind's post-outage backlog and active miner capacity.

    Values are validated on construction: invalid values raise
    :class:`TypeError` (wrong type) or :class:`ValueError` (out of range).
    """

    repo: str
    queued_tasks: int
    recovered_tasks: int
    active_miners: int
    tasks_per_miner_hour: float
    arrival_tasks_per_hour: float = 0.0

    def __post_init__(self) -> None:
        _repo(self.repo, "repo")
        _count(self.queued_tasks, "queued_tasks")
        _count(self.recovered_tasks, "recovered_tasks")
        _count(self.active_miners, "active_miners")
        object.__setattr__(self, "tasks_per_miner_hour", _rate(self.tasks_per_miner_hour, "tasks_per_miner_hour"))
        object.__setattr__(
            self, "arrival_tasks_per_hour", _rate(self.arrival_tasks_per_hour, "arrival_tasks_per_hour")
        )

    @property
    def backlog_tasks(self) -> int:
        """Queued plus recovered tasks."""
        return self.queued_tasks + self.recovered_tasks

    @property
    def capacity_per_hour(self) -> float:
        """Tasks per hour the active miners complete."""
        return self.active_miners * self.tasks_per_miner_hour


@dataclass(frozen=True)
class RepoDrainEstimate:
    """Drain prediction for one repo kind; clear times are in hours."""

    repo: str
    queued_tasks: int
    recovered_tasks: int
    capacity_per_hour: float
    headroom_per_hour: float
    recovered_clear_hours: float | None
    clear_hours: float | None

    @property
    def backlog_tasks(self) -> int:
        """Queued plus recovered tasks."""
        return self.queued_tasks + self.recovered_tasks

    @property
    def drainable(self) -> bool:
        """``True`` when the whole backlog eventually clears."""
        return self.clear_hours is not None

    def to_dict(self) -> dict[str, Any]:
        """The row as a plain dict with a fixed key order."""
        return {
            "repo": self.repo,
            "queued_tasks": self.queued_tasks,
            "recovered_tasks": self.recovered_tasks,
            "backlog_tasks": self.backlog_tasks,
            "capacity_per_hour": self.capacity_per_hour,
            "headroom_per_hour": self.headroom_per_hour,
            "recovered_clear_hours": self.recovered_clear_hours,
            "clear_hours": self.clear_hours,
            "drainable": self.drainable,
        }


@dataclass(frozen=True)
class BacklogDrainEstimate:
    """Drain prediction across repo kinds; see the module docstring."""

    repos: tuple[RepoDrainEstimate, ...]
    clear_hours: float | None
    bottleneck_repo: str | None

    @property
    def backlog_tasks(self) -> int:
        """Total queued plus recovered tasks across repo kinds."""
        return sum(row.backlog_tasks for row in self.repos)

    @property
    def drainable(self) -> bool:
        """``True`` when every repo's backlog eventually clears."""
        return self.clear_hours is not None

    def to_dict(self) -> dict[str, Any]:
        """The estimate as a plain dict with a fixed key order."""
        return {
            "backlog_tasks": self.backlog_tasks,
            "clear_hours": self.clear_hours,
            "drainable": self.drainable,
            "bottleneck_repo": self.bottleneck_repo,
            "repos": [row.to_dict() for row in self.repos],
        }

    def __str__(self) -> str:
        return render_backlog_drain(self)


def estimate_backlog_drain(backlogs: Iterable[Any]) -> BacklogDrainEstimate:
    """Predict time-to-clear for each repo kind's post-outage backlog.

    ``backlogs`` is a non-empty iterable of :class:`RepoBacklog` instances,
    mappings or objects with the same fields.  Raises :class:`TypeError` when
    ``backlogs`` is not such an iterable or a field has the wrong type, and
    :class:`ValueError` when it is empty, a value is out of range or a repo
    kind appears twice.
    """
    if backlogs is None or isinstance(backlogs, (str, bytes, Mapping)):
        raise TypeError(f"backlogs must be an iterable of backlogs, got {type(backlogs).__name__}")
    try:
        items = list(backlogs)
    except TypeError:
        raise TypeError(f"backlogs must be an iterable of backlogs, got {type(backlogs).__name__}") from None
    if not items:
        raise ValueError("backlogs must contain at least one repo backlog")

    by_repo: dict[str, RepoBacklog] = {}
    for index, item in enumerate(items):
        backlog = _parse_backlog(item, index)
        if backlog.repo in by_repo:
            raise ValueError(f"backlogs[{index}]: duplicate repo {backlog.repo!r}")
        by_repo[backlog.repo] = backlog

    rows = tuple(_drain_row(by_repo[repo]) for repo in REPO_KINDS if repo in by_repo)
    clear_hours: float | None = 0.0
    bottleneck: str | None = None
    for row in rows:
        if row.clear_hours is None:
            if clear_hours is not None:
                clear_hours, bottleneck = None, row.repo
        elif clear_hours is not None and row.clear_hours > clear_hours:
            clear_hours, bottleneck = row.clear_hours, row.repo
    return BacklogDrainEstimate(repos=rows, clear_hours=clear_hours, bottleneck_repo=bottleneck)


def render_backlog_drain(estimate: BacklogDrainEstimate) -> str:
    """Render ``estimate`` as plain ASCII text ending with a newline."""
    if not isinstance(estimate, BacklogDrainEstimate):
        raise TypeError(f"estimate must be a BacklogDrainEstimate, got {type(estimate).__name__}")
    lines = ["Post-outage backlog drain estimate"]
    for row in estimate.repos:
        lines.append(
            f"{row.repo}: {row.backlog_tasks} tasks "
            f"({row.recovered_tasks} recovered, {row.queued_tasks} queued), "
            f"capacity {row.capacity_per_hour:.2f}/h, headroom {row.headroom_per_hour:.2f}/h, "
            f"recovered clear {_hours(row.recovered_clear_hours)}, clear {_hours(row.clear_hours)}"
        )
    lines.append(f"Overall clear: {_hours(estimate.clear_hours)}")
    lines.append(f"Bottleneck: {estimate.bottleneck_repo or 'none'}")
    lines.append(f"-- {_SIGNATURE}")
    return "\n".join(lines) + "\n"


def _drain_row(backlog: RepoBacklog) -> RepoDrainEstimate:
    capacity = backlog.capacity_per_hour
    headroom = capacity - backlog.arrival_tasks_per_hour
    return RepoDrainEstimate(
        repo=backlog.repo,
        queued_tasks=backlog.queued_tasks,
        recovered_tasks=backlog.recovered_tasks,
        capacity_per_hour=capacity,
        headroom_per_hour=headroom,
        recovered_clear_hours=_clear_time(backlog.recovered_tasks, capacity),
        clear_hours=_clear_time(backlog.backlog_tasks, headroom),
    )


def _clear_time(tasks: int, rate_per_hour: float) -> float | None:
    """Hours to clear ``tasks`` at ``rate_per_hour``; ``None`` if never."""
    if tasks == 0:
        return 0.0
    if rate_per_hour <= 0:
        return None
    return tasks / rate_per_hour


def _parse_backlog(item: Any, index: int) -> RepoBacklog:
    if isinstance(item, RepoBacklog):
        return item
    label = f"backlogs[{index}]"
    if item is None or isinstance(item, (str, bytes)):
        raise TypeError(f"{label} must be a mapping or object, got {type(item).__name__}")
    values = {
        name: _field(item, label, name)
        for name in ("repo", "queued_tasks", "recovered_tasks", "active_miners", "tasks_per_miner_hour")
    }
    arrival = _field(item, label, "arrival_tasks_per_hour", optional=True)
    try:
        return RepoBacklog(**values, arrival_tasks_per_hour=0.0 if arrival is _MISSING else arrival)
    except TypeError as exc:
        raise TypeError(f"{label}: {exc}") from None
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from None


def _field(item: Any, label: str, name: str, *, optional: bool = False) -> Any:
    if isinstance(item, Mapping):
        value = item.get(name, _MISSING)
    else:
        value = getattr(item, name, _MISSING)
    if value is _MISSING and not optional:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value


def _repo(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if value not in REPO_KINDS:
        raise ValueError(f"{name} must be one of {REPO_KINDS!r}, got {value!r}")
    return value


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _rate(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


def _hours(value: float | None) -> str:
    return "never" if value is None else f"{value:.2f}h"
