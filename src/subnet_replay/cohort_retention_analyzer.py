"""Cohort retention across successive replay windows (pure stdlib).

Each cohort lists the members seen in a sequence of replay windows. The first
window is the *baseline*: it defines who belongs to the cohort. Every later
window is compared with the baseline and with the window just before it:

``retained_counts``
    Baseline members present in each window. The first entry is the baseline
    size; members that only appear in later windows are never counted.
``retained_shares``
    ``retained_count / baseline_size`` per window, so the first entry is
    ``1.0``. Every share is ``None`` when the baseline is empty.
``step_shares``
    For each window after the baseline, the share of the previous window's
    retained baseline members still present. ``None`` when the previous
    window retained nobody.

Input cohorts
-------------
``cohorts`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other keys are ignored.

``cohort_id``
    Non-empty string uniquely identifying the cohort. Duplicates are rejected.
``windows``
    Non-empty sequence of windows, oldest first. Each window is an iterable
    (not a string or mapping) of member identifiers, which are strings or
    ``int`` values. A member listed twice in one window counts once.

Shares are computed with exact fractions and converted to ``float`` once, so
identical inputs always yield identical reports.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = ["CohortRetentionReport", "analyzeCohortRetention"]

_MISSING = object()


@dataclass(frozen=True)
class CohortRetentionReport:
    """Retention of one cohort; per-window tuples are ordered oldest first."""

    cohort_id: str
    baseline_size: int
    window_count: int
    retained_counts: tuple[int, ...]
    retained_shares: tuple[float | None, ...]
    step_shares: tuple[float | None, ...]

    @property
    def final_retained_share(self) -> float | None:
        return self.retained_shares[-1]


def analyzeCohortRetention(cohorts: Iterable[Any]) -> list[CohortRetentionReport]:
    """Return one :class:`CohortRetentionReport` per cohort, in input order.

    An empty ``cohorts`` yields an empty list. Raises :class:`TypeError` when
    ``cohorts``, a cohort, its windows or a member has the wrong type, and
    :class:`ValueError` for missing fields, blank or duplicate cohort
    identifiers, or an empty window sequence.
    """
    if cohorts is None or isinstance(cohorts, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"cohorts must be an iterable of mappings or objects, got {type(cohorts).__name__}")
    try:
        items = list(cohorts)
    except TypeError:
        raise TypeError(
            f"cohorts must be an iterable of mappings or objects, got {type(cohorts).__name__}"
        ) from None

    reports: list[CohortRetentionReport] = []
    seen: set[str] = set()
    for index, cohort in enumerate(items):
        if cohort is None or isinstance(cohort, (str, bytes, bytearray, int, float, complex)):
            raise TypeError(f"cohort {index} must be a mapping or object, got {type(cohort).__name__}")
        cohort_id = _cohort_id(cohort, index)
        if cohort_id in seen:
            raise ValueError(f"cohort {index}: duplicate cohort_id {cohort_id!r}")
        seen.add(cohort_id)
        reports.append(_build_report(cohort_id, _windows(cohort, index)))
    return reports


def _build_report(cohort_id: str, windows: list[frozenset[str | int]]) -> CohortRetentionReport:
    baseline = windows[0]
    retained = [baseline & window for window in windows]
    counts = tuple(len(members) for members in retained)
    shares = tuple(_share(count, len(baseline)) for count in counts)
    steps = tuple(
        _share(len(previous & current), len(previous))
        for previous, current in zip(retained, retained[1:])
    )
    return CohortRetentionReport(
        cohort_id=cohort_id,
        baseline_size=len(baseline),
        window_count=len(windows),
        retained_counts=counts,
        retained_shares=shares,
        step_shares=steps,
    )


def _share(part: int, whole: int) -> float | None:
    return float(Fraction(part, whole)) if whole else None


def _field(cohort: Any, name: str, index: int) -> Any:
    value = cohort.get(name, _MISSING) if isinstance(cohort, Mapping) else getattr(cohort, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"cohort {index}: missing required field {name!r}")
    return value


def _cohort_id(cohort: Any, index: int) -> str:
    value = _field(cohort, "cohort_id", index)
    if not isinstance(value, str):
        raise TypeError(f"cohort {index}: cohort_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"cohort {index}: cohort_id must be a non-empty string")
    return value


def _windows(cohort: Any, index: int) -> list[frozenset[str | int]]:
    value = _field(cohort, "windows", index)
    if not _is_collection(value):
        raise TypeError(f"cohort {index}: windows must be an iterable of windows, got {type(value).__name__}")
    windows = [_members(window, index, position) for position, window in enumerate(value)]
    if not windows:
        raise ValueError(f"cohort {index}: windows must not be empty")
    return windows


def _members(window: Any, index: int, position: int) -> frozenset[str | int]:
    if not _is_collection(window):
        raise TypeError(
            f"cohort {index}: window {position} must be an iterable of members, got {type(window).__name__}"
        )
    members = list(window)
    for member in members:
        if isinstance(member, bool) or not isinstance(member, (str, int)):
            raise TypeError(
                f"cohort {index}: window {position} members must be strings or ints, got {type(member).__name__}"
            )
    return frozenset(members)


def _is_collection(value: Any) -> bool:
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray, Mapping))
