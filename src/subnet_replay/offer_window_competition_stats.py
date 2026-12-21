"""Offer-window competition depth analyzer (pure stdlib).

Each offer event records one bid placed by a bidder on a job while the job's
offer window was open. When a bidder bids again on the same job, the later
offer *replaces* the earlier one. The analyzer groups events per job and
reports how deep the competition was:

``average_distinct_bidders``
    Mean number of distinct bidders per job.
``replacement_frequency``
    Share of all offers that replaced an earlier offer by the same bidder on
    the same job, i.e. ``replacement_count / offer_count``.
``single_bidder_rate``
    Share of jobs that received offers from exactly one distinct bidder.

Input events
------------
``events`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other keys are ignored.

``job_id``
    Non-empty string identifying the job the offer was placed on.
``bidder_id``
    Non-empty string identifying the bidder that placed the offer.

Results do not depend on event order: per-job rows are sorted by ``job_id``
and every statistic is derived from integer counts. An empty ``events`` yields
zero jobs and ``0.0`` for every rate.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JobCompetition",
    "OfferWindowCompetitionStats",
    "analyze_offer_window_competition",
]

_MISSING = object()


@dataclass(frozen=True)
class JobCompetition:
    """Competition depth observed within one job's offer window."""

    job_id: str
    offer_count: int
    distinct_bidders: int
    replacement_count: int


@dataclass(frozen=True)
class OfferWindowCompetitionStats:
    """Aggregate competition depth across every job's offer window."""

    job_count: int
    offer_count: int
    average_distinct_bidders: float
    replacement_count: int
    replacement_frequency: float
    single_bidder_job_count: int
    single_bidder_rate: float
    jobs: tuple[JobCompetition, ...]


def analyze_offer_window_competition(events: Iterable[Any]) -> OfferWindowCompetitionStats:
    """Summarize offer-window competition depth for ``events``.

    Raises :class:`TypeError` when ``events`` is not an iterable of mappings or
    objects, or when an identifier is not a string, and :class:`ValueError`
    when a required field is missing or an identifier is blank.
    """
    if events is None or isinstance(events, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"events must be an iterable of mappings or objects, got {type(events).__name__}")
    try:
        items = list(events)
    except TypeError:
        raise TypeError(
            f"events must be an iterable of mappings or objects, got {type(events).__name__}"
        ) from None

    offers_per_job: dict[str, int] = {}
    bidders_per_job: dict[str, set[str]] = {}
    for index, event in enumerate(items):
        if event is None or isinstance(event, (str, bytes, bytearray, bool, int, float, complex)):
            raise TypeError(f"event {index} must be a mapping or object, got {type(event).__name__}")
        job_id = _identifier(event, "job_id", index)
        bidder_id = _identifier(event, "bidder_id", index)
        offers_per_job[job_id] = offers_per_job.get(job_id, 0) + 1
        bidders_per_job.setdefault(job_id, set()).add(bidder_id)

    jobs = tuple(
        JobCompetition(
            job_id=job_id,
            offer_count=offers_per_job[job_id],
            distinct_bidders=len(bidders_per_job[job_id]),
            replacement_count=offers_per_job[job_id] - len(bidders_per_job[job_id]),
        )
        for job_id in sorted(offers_per_job)
    )
    job_count = len(jobs)
    offer_count = len(items)
    distinct_total = sum(job.distinct_bidders for job in jobs)
    replacement_count = offer_count - distinct_total
    single_bidder_job_count = sum(1 for job in jobs if job.distinct_bidders == 1)
    return OfferWindowCompetitionStats(
        job_count=job_count,
        offer_count=offer_count,
        average_distinct_bidders=_ratio(distinct_total, job_count),
        replacement_count=replacement_count,
        replacement_frequency=_ratio(replacement_count, offer_count),
        single_bidder_job_count=single_bidder_job_count,
        single_bidder_rate=_ratio(single_bidder_job_count, job_count),
        jobs=jobs,
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _identifier(event: Any, name: str, index: int) -> str:
    if isinstance(event, Mapping):
        value = event.get(name, _MISSING)
    else:
        value = getattr(event, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"event {index}: missing required field {name!r}")
    if not isinstance(value, str):
        raise TypeError(f"event {index}: {name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"event {index}: {name} must be a non-empty string")
    return value
