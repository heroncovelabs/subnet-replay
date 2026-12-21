"""Graded acceptance rate by delivered diff size, and the optimal bounded task size.

Stdlib only. Each delivery may be a mapping or an object and must supply:

``accepted``
    ``bool``: the Graded outcome of the delivery.
``diff_lines``
    Non-negative ``int`` count of changed lines.  When absent, the delivery
    must instead supply ``lines_added`` and ``lines_deleted`` and their sum is
    used.
``repo`` (optional)
    ``"public repo"`` or ``"private repo"``; required only when the analysis
    is restricted to one kind of repo.

Deliveries are bucketed by diff size against strictly increasing positive
``bucket_edges``: the first bucket covers ``[0, edges[0]]``, bucket ``i``
covers ``[edges[i - 1] + 1, edges[i]]`` and a final open bucket holds every
diff larger than the last edge.  All buckets are emitted, including empty
ones, so the output depends only on the multiset of deliveries, never on
their order.  Rates are exact :class:`~fractions.Fraction` values.

The *optimal bounded task size* is the largest finite edge whose cumulative
Graded acceptance rate (over every delivery at or below that edge) reaches
``target_rate`` with at least ``min_samples`` deliveries; the bucket ending at
that edge must itself hold a delivery, so the bound never extends past the
largest observed sizes.  Capping task size at
that bound keeps the acceptance rate on target while admitting as much work as
possible.  The *best bucket* is the bucket with the highest acceptance rate
among those with at least ``min_samples`` deliveries (the smaller bucket wins a
tie).
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Any

__all__ = [
    "DEFAULT_BUCKET_EDGES",
    "DEFAULT_MIN_SAMPLES",
    "DEFAULT_TARGET_RATE",
    "REPO_KINDS",
    "SIGNATURE",
    "AcceptanceCurve",
    "SizeBucket",
    "analyze_patch_size_acceptance",
    "render_curve_md",
]

#: Inclusive upper bounds, in changed lines, of the finite size buckets.
DEFAULT_BUCKET_EDGES: tuple[int, ...] = (25, 50, 100, 200, 400, 800)
#: Deliveries a bucket (or cumulative range) needs before its rate is trusted.
DEFAULT_MIN_SAMPLES = 5
#: Graded acceptance rate the optimal bounded task size must sustain.
DEFAULT_TARGET_RATE = Fraction(4, 5)
#: Accepted values of a delivery's ``repo`` field.
REPO_KINDS = ("public repo", "private repo")
#: Signature closing every rendered report.
SIGNATURE = "The Ormas team"

#: Decimal places used when rendering rates as floats.
_RATE_PLACES = 6
_MISSING = object()


@dataclass(frozen=True)
class SizeBucket:
    """Graded outcomes of deliveries whose diff size lies in ``[lower, upper]``.

    ``upper`` is ``None`` for the final open-ended bucket.
    """

    lower: int
    upper: int | None
    delivered: int
    accepted: int

    @property
    def label(self) -> str:
        return f"{self.lower}+" if self.upper is None else f"{self.lower}-{self.upper}"

    @property
    def acceptance_rate(self) -> Fraction | None:
        """``accepted / delivered``, or ``None`` for an empty bucket."""
        return Fraction(self.accepted, self.delivered) if self.delivered else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "lower": self.lower,
            "upper": self.upper,
            "delivered": self.delivered,
            "accepted": self.accepted,
            "acceptance_rate": _plain(self.acceptance_rate),
        }


@dataclass(frozen=True)
class AcceptanceCurve:
    """Size buckets plus the recommended bound on task size.

    ``optimal_max_lines`` is ``None`` when no finite edge sustains
    ``target_rate`` with ``min_samples`` deliveries; ``best_bucket`` is
    ``None`` when no bucket has ``min_samples`` deliveries.
    """

    buckets: tuple[SizeBucket, ...]
    repo: str | None
    target_rate: Fraction
    min_samples: int
    optimal_max_lines: int | None
    optimal_cumulative_rate: Fraction | None
    best_bucket: SizeBucket | None

    @property
    def delivered(self) -> int:
        return sum(bucket.delivered for bucket in self.buckets)

    @property
    def accepted(self) -> int:
        return sum(bucket.accepted for bucket in self.buckets)

    @property
    def acceptance_rate(self) -> Fraction | None:
        """Overall Graded acceptance rate, or ``None`` without deliveries."""
        return Fraction(self.accepted, self.delivered) if self.delivered else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "target_rate": _plain(self.target_rate),
            "min_samples": self.min_samples,
            "delivered": self.delivered,
            "accepted": self.accepted,
            "acceptance_rate": _plain(self.acceptance_rate),
            "optimal_max_lines": self.optimal_max_lines,
            "optimal_cumulative_rate": _plain(self.optimal_cumulative_rate),
            "best_bucket": None if self.best_bucket is None else self.best_bucket.label,
            "buckets": [bucket.to_dict() for bucket in self.buckets],
        }


def analyze_patch_size_acceptance(
    deliveries: Iterable[Any],
    *,
    bucket_edges: Iterable[int] = DEFAULT_BUCKET_EDGES,
    target_rate: Fraction | float | int = DEFAULT_TARGET_RATE,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    repo: str | None = None,
) -> AcceptanceCurve:
    """Bucket ``deliveries`` by diff size and find the optimal bounded task size.

    ``repo`` restricts the analysis to ``"public repo"`` or ``"private repo"``
    deliveries.  An empty ``deliveries`` yields empty buckets and no optimum.

    Raises :class:`TypeError` when ``deliveries`` is not an iterable of
    mappings or objects, ``accepted`` is not a ``bool``, a size or
    ``min_samples`` is not an ``int`` (``bool`` rejected) or ``target_rate``
    is not a real number.  Raises :class:`ValueError` for a missing field, a
    negative size, edges that are empty, non-positive or not strictly
    increasing, ``target_rate`` outside ``(0, 1]``, ``min_samples < 1`` or an
    unknown ``repo``.
    """
    edges = _validate_edges(bucket_edges)
    target = _validate_target_rate(target_rate)
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError(f"min_samples must be an int, got {type(min_samples).__name__}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples}")
    if repo is not None:
        _validate_repo(repo, "repo")
    if deliveries is None or isinstance(deliveries, (str, bytes, Mapping)):
        raise TypeError(
            f"deliveries must be an iterable of mappings or objects, got {type(deliveries).__name__}"
        )

    delivered = [0] * (len(edges) + 1)
    accepted = [0] * (len(edges) + 1)
    for index, delivery in enumerate(deliveries):
        where = f"delivery {index}"
        if delivery is None or isinstance(delivery, (str, bytes, int, float, list, tuple)):
            raise TypeError(f"{where}: must be a mapping or object, got {type(delivery).__name__}")
        lines, outcome, kind = _parse_delivery(delivery, where)
        if repo is not None and kind != repo:
            continue
        # The first edge >= lines; past the last edge lands in the open bucket.
        slot = bisect_left(edges, lines)
        delivered[slot] += 1
        accepted[slot] += outcome

    buckets = tuple(
        SizeBucket(
            lower=0 if slot == 0 else edges[slot - 1] + 1,
            upper=edges[slot] if slot < len(edges) else None,
            delivered=delivered[slot],
            accepted=accepted[slot],
        )
        for slot in range(len(edges) + 1)
    )

    optimal_max_lines: int | None = None
    optimal_rate: Fraction | None = None
    running_delivered = running_accepted = 0
    for bucket in buckets[:-1]:
        running_delivered += bucket.delivered
        running_accepted += bucket.accepted
        # An empty bucket adds no evidence that its sizes are accepted.
        if bucket.delivered and running_delivered >= min_samples:
            rate = Fraction(running_accepted, running_delivered)
            if rate >= target:
                optimal_max_lines, optimal_rate = bucket.upper, rate

    best_bucket: SizeBucket | None = None
    for bucket in buckets:
        if bucket.delivered < min_samples:
            continue
        if best_bucket is None or bucket.acceptance_rate > best_bucket.acceptance_rate:
            best_bucket = bucket

    return AcceptanceCurve(
        buckets=buckets,
        repo=repo,
        target_rate=target,
        min_samples=min_samples,
        optimal_max_lines=optimal_max_lines,
        optimal_cumulative_rate=optimal_rate,
        best_bucket=best_bucket,
    )


def render_curve_md(curve: AcceptanceCurve) -> str:
    """Render ``curve`` as a Markdown report signed by :data:`SIGNATURE`."""
    scope = curve.repo if curve.repo is not None else "all repos"
    lines = [
        f"## Graded acceptance by patch size ({scope})",
        "",
        "| Diff lines | Delivered | Accepted | Acceptance rate |",
        "|---|---:|---:|---:|",
    ]
    for bucket in curve.buckets:
        lines.append(
            f"| {bucket.label} | {bucket.delivered} | {bucket.accepted} "
            f"| {_percent(bucket.acceptance_rate)} |"
        )
    lines.append("")
    if curve.optimal_max_lines is None:
        lines.append(
            f"No bounded task size sustains a {_percent(curve.target_rate)} Graded "
            f"acceptance rate with at least {curve.min_samples} deliveries."
        )
    else:
        lines.append(
            f"Optimal bounded task size: at most {curve.optimal_max_lines} diff lines "
            f"({_percent(curve.optimal_cumulative_rate)} Graded acceptance, "
            f"target {_percent(curve.target_rate)})."
        )
    if curve.best_bucket is not None:
        lines.append(
            f"Best bucket: {curve.best_bucket.label} diff lines "
            f"({_percent(curve.best_bucket.acceptance_rate)})."
        )
    lines.extend(["", f"— {SIGNATURE}", ""])
    return "\n".join(lines)


def _validate_edges(bucket_edges: Iterable[int]) -> tuple[int, ...]:
    if bucket_edges is None or isinstance(bucket_edges, (str, bytes, Mapping, set, frozenset)):
        raise TypeError(
            f"bucket_edges must be an ordered iterable of ints, got {type(bucket_edges).__name__}"
        )
    edges = tuple(bucket_edges)
    if not edges:
        raise ValueError("bucket_edges must not be empty")
    previous = 0
    for edge in edges:
        if isinstance(edge, bool) or not isinstance(edge, int):
            raise TypeError(f"bucket edge must be an int, got {type(edge).__name__}")
        if edge <= previous:
            raise ValueError(
                f"bucket_edges must be positive and strictly increasing, got {list(edges)}"
            )
        previous = edge
    return edges


def _validate_target_rate(target_rate: Fraction | float | int) -> Fraction:
    if isinstance(target_rate, bool) or not isinstance(target_rate, (int, float, Fraction)):
        raise TypeError(f"target_rate must be a real number, got {type(target_rate).__name__}")
    if isinstance(target_rate, float) and not isfinite(target_rate):
        raise ValueError(f"target_rate must be finite, got {target_rate!r}")
    target = Fraction(target_rate)
    if isinstance(target_rate, float):
        # Recover the intended ratio (``0.8`` -> ``4/5``) from the binary float.
        target = target.limit_denominator(10**9)
    if not 0 < target <= 1:
        raise ValueError(f"target_rate must be in (0, 1], got {target_rate!r}")
    return target


def _validate_repo(value: Any, where: str) -> str:
    if value not in REPO_KINDS:
        raise ValueError(f"{where} must be one of {list(REPO_KINDS)}, got {value!r}")
    return value


def _fetch(source: Any, name: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, _MISSING)
    return getattr(source, name, _MISSING)


def _size(source: Any, name: str, where: str) -> int:
    value = _fetch(source, name)
    if value is _MISSING:
        raise ValueError(f"{where}: missing required field {name!r}")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}: {name!r} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{where}: {name!r} must be >= 0, got {value}")
    return value


def _parse_delivery(delivery: Any, where: str) -> tuple[int, bool, str | None]:
    """Return ``(diff_lines, accepted, repo)`` for one delivery."""
    outcome = _fetch(delivery, "accepted")
    if outcome is _MISSING:
        raise ValueError(f"{where}: missing required field 'accepted'")
    if not isinstance(outcome, bool):
        raise TypeError(f"{where}: 'accepted' must be a bool, got {type(outcome).__name__}")
    if _fetch(delivery, "diff_lines") is not _MISSING:
        lines = _size(delivery, "diff_lines", where)
    else:
        lines = _size(delivery, "lines_added", where) + _size(delivery, "lines_deleted", where)
    kind = _fetch(delivery, "repo")
    if kind is _MISSING or kind is None:
        return lines, outcome, None
    return lines, outcome, _validate_repo(kind, f"{where}: 'repo'")


def _plain(rate: Fraction | None) -> float | None:
    return None if rate is None else round(float(rate), _RATE_PLACES)


def _percent(rate: Fraction | None) -> str:
    return "n/a" if rate is None else f"{float(rate) * 100:.1f}%"
