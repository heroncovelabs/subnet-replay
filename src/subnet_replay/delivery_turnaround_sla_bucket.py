"""Delivery turnaround SLA buckets for public repo and private repo cohorts.

Pure Python standard library.  Each :class:`DeliveryTurnaroundSample` records
the turnaround, in minutes, of one delivered unit for a cohort named with the
Graded vocabulary:

``public repo``
    Deliveries against a public repo cohort.
``private repo``
    Deliveries against a private repo cohort.

:func:`bucket_delivery_turnaround` sorts every sample into one of four SLA
buckets (upper bounds are inclusive):

``under_5m``
    ``turnaround_minutes < 5``.
``from_5m_to_15m``
    ``5 <= turnaround_minutes < 15``.
``from_15m_to_30m``
    ``15 <= turnaround_minutes < 30``.
``over_30m``
    ``turnaround_minutes >= 30``.

Boundary values such as ``5``, ``15`` and ``30`` fall into the higher bucket.
Bucket thresholds are the :class:`SlaThresholds` defaults and may be
overridden per call, as long as ``under < lower < upper``.

:func:`compare_repo_cohorts` returns a :class:`RepoCohortComparison` that
places the ``public repo`` and ``private repo`` distributions side by side:
bucket counts, bucket shares, the in-SLA share (``under_5m`` plus
``from_5m_to_15m``), and the public-minus-private deltas of those shares.
Cohorts are ordered by name and :meth:`RepoCohortComparison.render` emits a
Markdown table, so identical inputs always yield identical output.

Inputs are validated without being mutated: a blank cohort, a negative or
non-finite turnaround, or thresholds that are not strictly increasing raise
:class:`ValueError`, while a non-numeric turnaround, a sample or threshold
object of the wrong type, or a non-iterable (or unordered) collection raises
:class:`TypeError`.

Maintained by The Ormas team.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CohortTurnaroundBuckets",
    "DEFAULT_THRESHOLDS",
    "DeliveryTurnaroundSample",
    "PUBLIC_REPO",
    "PRIVATE_REPO",
    "REPO_COHORTS",
    "RepoCohortComparison",
    "SlaThresholds",
    "TurnaroundSlaReport",
    "bucket_delivery_turnaround",
    "compare_repo_cohorts",
    "turnaround_sla_bucket",
]

#: Vocabulary for a delivery stated against a public repo cohort.
PUBLIC_REPO = "public repo"
#: Vocabulary for a delivery stated against a private repo cohort.
PRIVATE_REPO = "private repo"
#: The two repo cohort names, in canonical report order.
REPO_COHORTS = (PRIVATE_REPO, PUBLIC_REPO)


def _is_number(value: Any) -> bool:
    """True for finite-checkable int/float values, excluding bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class SlaThresholds:
    """Turnaround bucket thresholds, in minutes; each is an exclusive upper bound."""

    under_minutes: float = 5.0
    lower_minutes: float = 15.0
    upper_minutes: float = 30.0

    def __post_init__(self) -> None:
        for name in ("under_minutes", "lower_minutes", "upper_minutes"):
            value = getattr(self, name)
            if not _is_number(value):
                raise TypeError(
                    f"{name} must be an int or float, got {type(value).__name__}"
                )
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if not (self.under_minutes < self.lower_minutes < self.upper_minutes):
            raise ValueError(
                "SlaThresholds must satisfy under_minutes < lower_minutes < upper_minutes, "
                f"got {self.under_minutes!r}, {self.lower_minutes!r}, {self.upper_minutes!r}"
            )


#: Default bucket thresholds (``<5m``, ``5-15m``, ``15-30m``, ``>=30m``).
DEFAULT_THRESHOLDS = SlaThresholds()


@dataclass(frozen=True)
class DeliveryTurnaroundSample:
    """Turnaround, in minutes, of one delivery belonging to ``cohort``."""

    cohort: str
    turnaround_minutes: float

    def __post_init__(self) -> None:
        if not isinstance(self.cohort, str) or not self.cohort.strip():
            raise ValueError(f"cohort must be a non-empty string, got {self.cohort!r}")
        if self.cohort != self.cohort.strip():
            object.__setattr__(self, "cohort", self.cohort.strip())
        if not _is_number(self.turnaround_minutes):
            raise TypeError(
                "turnaround_minutes must be an int or float, "
                f"got {type(self.turnaround_minutes).__name__}"
            )
        if not math.isfinite(self.turnaround_minutes) or self.turnaround_minutes < 0:
            raise ValueError(
                f"turnaround_minutes must be finite and >= 0, got {self.turnaround_minutes!r}"
            )


@dataclass(frozen=True)
class CohortTurnaroundBuckets:
    """SLA bucket counts for one cohort; upper bounds are inclusive."""

    cohort: str
    under_5m: int
    from_5m_to_15m: int
    from_15m_to_30m: int
    over_30m: int

    @property
    def deliveries(self) -> int:
        """Total number of deliveries in the cohort."""
        return self.under_5m + self.from_5m_to_15m + self.from_15m_to_30m + self.over_30m

    @property
    def in_sla(self) -> int:
        """Deliveries that finished under the 15 minute mark (``<5m`` plus ``5-15m``)."""
        return self.under_5m + self.from_5m_to_15m

    @property
    def in_sla_rate(self) -> float | None:
        """Share of deliveries that finished in-SLA, or ``None`` with no deliveries."""
        return self.in_sla / self.deliveries if self.deliveries else None

    def share(self, bucket: str) -> float | None:
        """Share of deliveries in ``bucket``, or ``None`` when there are no deliveries."""
        if bucket not in _BUCKET_FIELDS:
            raise ValueError(f"unknown bucket {bucket!r}")
        return getattr(self, bucket) / self.deliveries if self.deliveries else None

    def to_dict(self) -> dict[str, object]:
        """Return the row as a plain dict with a fixed key order."""
        return {
            "cohort": self.cohort,
            "deliveries": self.deliveries,
            "under_5m": self.under_5m,
            "from_5m_to_15m": self.from_5m_to_15m,
            "from_15m_to_30m": self.from_15m_to_30m,
            "over_30m": self.over_30m,
            "in_sla": self.in_sla,
            "in_sla_rate": self.in_sla_rate,
        }


_BUCKET_FIELDS = ("under_5m", "from_5m_to_15m", "from_15m_to_30m", "over_30m")


@dataclass(frozen=True)
class TurnaroundSlaReport:
    """SLA bucket counts per cohort, ordered by cohort name."""

    thresholds: SlaThresholds
    cohorts: tuple[CohortTurnaroundBuckets, ...]

    @property
    def total(self) -> CohortTurnaroundBuckets:
        """Bucket counts pooled over every cohort."""
        return CohortTurnaroundBuckets(
            cohort="TOTAL",
            under_5m=sum(row.under_5m for row in self.cohorts),
            from_5m_to_15m=sum(row.from_5m_to_15m for row in self.cohorts),
            from_15m_to_30m=sum(row.from_15m_to_30m for row in self.cohorts),
            over_30m=sum(row.over_30m for row in self.cohorts),
        )

    def for_cohort(self, cohort: str) -> CohortTurnaroundBuckets | None:
        """The bucket row for ``cohort``, or ``None`` when the cohort is absent."""
        for row in self.cohorts:
            if row.cohort == cohort:
                return row
        return None

    def render(self) -> str:
        """Render the report as a Markdown table ending with a newline."""
        t = self.thresholds
        lines = [
            f"# Delivery turnaround SLA buckets (<{t.under_minutes:g}m, "
            f"{t.under_minutes:g}-{t.lower_minutes:g}m, "
            f"{t.lower_minutes:g}-{t.upper_minutes:g}m, "
            f">={t.upper_minutes:g}m)",
            "",
            "| Cohort | Deliveries | <5m | 5-15m | 15-30m | >=30m | In-SLA rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in (*self.cohorts, self.total):
            lines.append(
                f"| {_escape_cell(row.cohort)} | {row.deliveries} | {row.under_5m} "
                f"| {row.from_5m_to_15m} | {row.from_15m_to_30m} | {row.over_30m} "
                f"| {_percent(row.in_sla_rate)} |"
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class RepoCohortComparison:
    """Public repo and private repo bucket rows placed side by side."""

    public_repo: CohortTurnaroundBuckets | None
    private_repo: CohortTurnaroundBuckets | None

    @property
    def cohorts(self) -> tuple[CohortTurnaroundBuckets, ...]:
        """Both rows in canonical report order (absent cohorts omitted)."""
        return tuple(row for row in (self.private_repo, self.public_repo) if row is not None)

    @property
    def comparable(self) -> bool:
        """True when both repo cohorts are present and hold at least one delivery."""
        return (
            self.public_repo is not None
            and self.private_repo is not None
            and self.public_repo.deliveries > 0
            and self.private_repo.deliveries > 0
        )

    @property
    def in_sla_rate_delta(self) -> float | None:
        """Public-minus-private in-SLA share, or ``None`` when not comparable."""
        if not self.comparable:
            return None
        public = self.public_repo.in_sla_rate
        private = self.private_repo.in_sla_rate
        assert public is not None and private is not None
        return public - private

    def share_delta(self, bucket: str) -> float | None:
        """Public-minus-private share of ``bucket``, or ``None`` when not comparable."""
        if bucket not in _BUCKET_FIELDS:
            raise ValueError(f"unknown bucket {bucket!r}")
        if not self.comparable:
            return None
        public = self.public_repo.share(bucket)
        private = self.private_repo.share(bucket)
        assert public is not None and private is not None
        return public - private

    def render(self) -> str:
        """Render the comparison as a Markdown table ending with a newline."""
        lines = [
            "| Cohort | Deliveries | <5m | 5-15m | 15-30m | >=30m | In-SLA rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in self.cohorts:
            lines.append(
                f"| {_escape_cell(row.cohort)} | {row.deliveries} | {row.under_5m} "
                f"| {row.from_5m_to_15m} | {row.from_15m_to_30m} | {row.over_30m} "
                f"| {_percent(row.in_sla_rate)} |"
            )
        delta = self.in_sla_rate_delta
        lines.append(f"| Delta (public - private) | | | | | | {_pct_points(delta)} |")
        return "\n".join(lines) + "\n"


def _reject_non_iterable(samples: Any) -> None:
    """Raise :class:`TypeError` unless ``samples`` is a usable iterable of samples."""
    if samples is None or isinstance(samples, (str, bytes, bytearray)):
        raise TypeError("samples must be an iterable of DeliveryTurnaroundSample")
    if isinstance(samples, (set, frozenset)):
        raise TypeError("samples must be an ordered iterable of DeliveryTurnaroundSample")


def _thresholds_for(thresholds: SlaThresholds | None) -> SlaThresholds:
    if thresholds is None:
        return DEFAULT_THRESHOLDS
    if not isinstance(thresholds, SlaThresholds):
        raise TypeError(
            f"thresholds must be a SlaThresholds instance, got {type(thresholds).__name__}"
        )
    return thresholds


def _classify(minutes: float, thresholds: SlaThresholds) -> int:
    """Return the bucket index (0..3) for a validated turnaround value."""
    if minutes < thresholds.under_minutes:
        return 0
    if minutes < thresholds.lower_minutes:
        return 1
    if minutes < thresholds.upper_minutes:
        return 2
    return 3


def _count_buckets(
    samples: Iterable[DeliveryTurnaroundSample], thresholds: SlaThresholds
) -> dict[str, list[int]]:
    """Count samples per cohort and bucket index without mutating the input."""
    _reject_non_iterable(samples)
    counts: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        if not isinstance(sample, DeliveryTurnaroundSample):
            raise TypeError(
                f"sample {index}: expected DeliveryTurnaroundSample, "
                f"got {type(sample).__name__}"
            )
        slot = _classify(float(sample.turnaround_minutes), thresholds)
        counts.setdefault(sample.cohort.strip(), [0, 0, 0, 0])[slot] += 1
    return counts


def bucket_delivery_turnaround(
    samples: Iterable[DeliveryTurnaroundSample], *, thresholds: SlaThresholds | None = None
) -> TurnaroundSlaReport:
    """Bucket ``samples`` into turnaround SLA buckets, per cohort.

    ``samples`` must be an iterable of :class:`DeliveryTurnaroundSample` (a
    generator is consumed once).  ``thresholds`` defaults to
    :data:`DEFAULT_THRESHOLDS`; any other value than a
    :class:`SlaThresholds` instance raises :class:`TypeError`.

    Cohort rows are ordered by cohort name.  An empty ``samples`` collection
    yields a report with no cohort rows and a zeroed ``total``.  The input is
    never mutated and identical inputs always yield identical reports.
    """
    resolved = _thresholds_for(thresholds)
    counts = _count_buckets(samples, resolved)
    cohorts = tuple(
        CohortTurnaroundBuckets(cohort, *counts[cohort]) for cohort in sorted(counts)
    )
    return TurnaroundSlaReport(thresholds=resolved, cohorts=cohorts)


def turnaround_sla_bucket(sample: DeliveryTurnaroundSample) -> str:
    """Return the bucket label for one sample under :data:`DEFAULT_THRESHOLDS`.

    Labels are ``"<5m"``, ``"5-15m"``, ``"15-30m"`` and ``">=30m"``; the
    boundaries ``5``, ``15`` and ``30`` belong to the higher bucket.
    """
    if not isinstance(sample, DeliveryTurnaroundSample):
        raise TypeError(
            "sample must be a DeliveryTurnaroundSample, "
            f"got {type(sample).__name__}"
        )
    return _BUCKET_LABELS[_classify(float(sample.turnaround_minutes), DEFAULT_THRESHOLDS)]


_BUCKET_LABELS = ("<5m", "5-15m", "15-30m", ">=30m")


def compare_repo_cohorts(
    samples: Iterable[DeliveryTurnaroundSample], *, thresholds: SlaThresholds | None = None
) -> RepoCohortComparison:
    """Compare the public repo and private repo turnaround distributions.

    Samples for any cohort other than :data:`PUBLIC_REPO` or :data:`PRIVATE_REPO`
    are ignored, so a mixed stream can be passed through unchanged.  A repo
    cohort with no samples is returned as ``None`` and the comparison is
    :attr:`RepoCohortComparison.comparable` only when both cohorts hold at
    least one delivery; otherwise :attr:`RepoCohortComparison.in_sla_rate_delta`
    and :meth:`RepoCohortComparison.share_delta` return ``None``.
    """
    resolved = _thresholds_for(thresholds)
    counts = _count_buckets(samples, resolved)
    by_cohort = {
        cohort: CohortTurnaroundBuckets(cohort, *counts[cohort])
        for cohort in (PUBLIC_REPO, PRIVATE_REPO)
        if cohort in counts
    }
    return RepoCohortComparison(
        public_repo=by_cohort.get(PUBLIC_REPO),
        private_repo=by_cohort.get(PRIVATE_REPO),
    )


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def _pct_points(delta: float | None) -> str:
    return "n/a" if delta is None else f"{delta * 100:+.1f}pp"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
