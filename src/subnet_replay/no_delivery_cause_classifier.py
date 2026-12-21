"""Classify ``no_delivery`` replay failures into cause groups (pure stdlib).

A ``no_delivery`` failure is a unit of work for which the public repo never
received a delivered verdict: the run ended without an accepted or rejected
outcome.  This module groups every such failure into exactly one cause group
so a replay report can show where deliveries are being lost, and turns the
groups into an hourly rate-of-change alert series.

Events
------
``events`` is any iterable of failure events.  Each event is a mapping (for
example as loaded from JSONL) or an object exposing the same attributes:

``timestamp`` (required)
    The instant the failure was observed: epoch seconds as a finite,
    non-negative ``int`` or ``float`` (``bool`` rejected), or a
    :class:`~datetime.datetime` (naive datetimes are taken as UTC).  Whole
    UTC hours since the epoch define the event's hourly bucket, so the
    result never depends on the wall clock.
``event`` (required)
    Case-insensitive event kind; surrounding whitespace is ignored and
    underscores and hyphens are interchangeable, so ``"setup_failure"`` and
    ``"setup-failure"`` match alike.  The recognised kinds are listed in
    :data:`EVENT_KINDS`, mapped to the cause group each one names;
    :data:`UNKNOWN_EVENT_KINDS` maps kinds to ``unknown`` explicitly.  An
    unrecognised kind (for example ``"no_delivery"``) is accepted and names
    no group, so the ``cause`` field or the ``reason`` text decides, and the
    failure is ``unknown`` without them.
``cause`` (optional)
    Explicit cause group name, compared like ``event``.  It takes precedence
    over ``event`` and may name any of :data:`CAUSE_GROUPS`; when ``event``
    names a specific group the two must agree, otherwise ``ValueError``.
``reason`` (optional)
    Free-text failure message, consulted only when neither ``cause`` nor
    ``event`` names a group.  Keywords are matched case-insensitively in
    :data:`CAUSE_GROUPS` priority order using :data:`REASON_KEYWORDS`.  A
    ``reason`` that is present must be a string; a missing, ``None`` or blank
    reason carries no signal.

Any other keys are ignored and never reach the result or error messages.

Cause groups
------------
:data:`CAUSE_GROUPS` is the canonical priority order.  Every group has the
same standing; the order only breaks a tie when :func:`cause_alerts` flags
several groups in the same hour.

``setup_failure``
    The replay environment or dependency setup failed before the work could
    be attempted in the private repo or Graded.
``queue_timeout``
    The work waited in the queue longer than its wait allowance and timed out
    before a lease was ever issued to the private repo or Graded.
``lease_expiration``
    A lease over the work expired before the work was delivered to the
    private repo or Graded.  A lease timeout is a lease expiration, never a
    queue timeout.
``unknown``
    No event kind, cause or reason keyword identifies a group.  The failure
    is still counted, so totals never under-report deliveries lost.

Alerts
------
:func:`cause_alerts` turns the classified failures into a deterministic
hourly series.  The observation window is every whole UTC hour from the
hour of the earliest classified failure to the hour of the latest one,
inclusive; an hour without failures in a group has a rate of ``0.0``.  The
sorted window hours are the series, and there is no partial trailing hour.

The rate of a group in an hour is its number of failure events in that hour.
For each consecutive pair of window hours ``previous_hour`` and ``hour`` the
rate of change is ``(rate(hour) - rate(previous_hour)) / rate(previous_hour)``.
The first window hour has no previous hour, so its ``rate_of_change`` is
``None``.  A change alerts when its absolute value is at least the
``rate_change_threshold`` option, or, for a jump from a zero rate, when the
new rate is at least ``ALERT_MIN_RATE`` (the rate went from nothing to
something, so there is no ratio to compare).  A ratio only alerts when both
hours meet the ``min_rate`` option; a zero-to-zero hour and an unchanged
rate never alert.  The alert is an ``increase`` when the rate rose and a
``decrease`` when it fell; the threshold applies to the magnitude, so a sharp
drop alerts as well as a jump unless the ``quiet`` option is set.

:func:`classify_no_delivery` returns a :class:`NoDeliverySummary`; its
``groups`` tuple carries one :class:`CauseGroupCount` per group in
:data:`CAUSE_GROUPS` order, zero-filled, so an empty input still yields one
entry per group.

Options
-------
``options`` is ``None`` or a mapping with any of these keys (unknown keys
raise :class:`ValueError`):

``rate_change_threshold``
    Finite, non-negative number, default :data:`DEFAULT_RATE_CHANGE_THRESHOLD`:
    the minimum absolute hourly rate of change that raises an alert.
``min_rate``
    Finite, non-negative number, default :data:`DEFAULT_MIN_RATE` (``0``):
    both hours of a ratio alert must have at least this rate, in failure
    events per hour.  Raise it to ignore small groups.
``quiet``
    ``bool``, default ``False``: when true, :func:`cause_alerts` reports only
    the ``increase`` alerts, so a drop in a failure group never pages.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "ALERT_MIN_RATE",
    "CAUSE_GROUPS",
    "CauseAlert",
    "CauseGroupCount",
    "DECREASE",
    "DEFAULT_MIN_RATE",
    "DEFAULT_RATE_CHANGE_THRESHOLD",
    "EVENT_KINDS",
    "INCREASE",
    "LEASE_EXPIRATION",
    "NoDeliverySummary",
    "QUEUE_TIMEOUT",
    "REASON_KEYWORDS",
    "SETUP_FAILURE",
    "UNKNOWN",
    "UNKNOWN_EVENT_KINDS",
    "cause_alerts",
    "classify_cause",
    "classify_no_delivery",
    "hourly_failure_rates",
]

SETUP_FAILURE = "setup_failure"
QUEUE_TIMEOUT = "queue_timeout"
LEASE_EXPIRATION = "lease_expiration"
UNKNOWN = "unknown"

#: Canonical cause groups in priority order.
CAUSE_GROUPS = (SETUP_FAILURE, QUEUE_TIMEOUT, LEASE_EXPIRATION, UNKNOWN)

#: Groups a failure can be explicitly attributed to (``unknown`` is the fallback).
KNOWN_CAUSE_GROUPS = (SETUP_FAILURE, QUEUE_TIMEOUT, LEASE_EXPIRATION)

INCREASE = "increase"
DECREASE = "decrease"

#: Failure events per hour a jump from zero needs to raise an alert.
ALERT_MIN_RATE = 1.0

#: Default minimum absolute hourly rate of change that raises an alert.
DEFAULT_RATE_CHANGE_THRESHOLD = 0.5

#: Default minimum hourly rate for a ratio alert (no floor).
DEFAULT_MIN_RATE = 0.0

SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24

#: Event kinds mapped to the cause group each one names.
EVENT_KINDS: dict[str, str] = {
    "setup_failure": SETUP_FAILURE,
    "setup_failed": SETUP_FAILURE,
    "setup_error": SETUP_FAILURE,
    "setup_timeout": SETUP_FAILURE,
    "environment_setup_failure": SETUP_FAILURE,
    "queue_timeout": QUEUE_TIMEOUT,
    "queue_timed_out": QUEUE_TIMEOUT,
    "queue_expired": QUEUE_TIMEOUT,
    "enqueue_timeout": QUEUE_TIMEOUT,
    "wait_timeout": QUEUE_TIMEOUT,
    "lease_expiration": LEASE_EXPIRATION,
    "lease_expired": LEASE_EXPIRATION,
    "lease_timeout": LEASE_EXPIRATION,
    "lease_lapsed": LEASE_EXPIRATION,
}

#: Event kinds mapped to the ``unknown`` group explicitly.
UNKNOWN_EVENT_KINDS: dict[str, str] = {
    "no_delivery": UNKNOWN,
    "unclassified": UNKNOWN,
    "other": UNKNOWN,
    "unknown": UNKNOWN,
}

#: Fallback reason keywords, tried in :data:`CAUSE_GROUPS` priority order.
REASON_KEYWORDS: dict[str, tuple[str, ...]] = {
    SETUP_FAILURE: (
        "setup failed",
        "setup failure",
        "setup error",
        "setup timed out",
        "environment setup",
        "bootstrap failed",
        "bootstrap error",
        "no module named",
        "modulenotfounderror",
        "importerror",
        "missing dependency",
        "command not found",
    ),
    QUEUE_TIMEOUT: (
        "queue timeout",
        "queue timed out",
        "queue wait",
        "enqueue timeout",
        "enqueue timed out",
        "wait timeout",
        "wait timed out",
        "waited too long",
        "never dequeued",
    ),
    LEASE_EXPIRATION: (
        "lease expired",
        "lease expiration",
        "lease lapsed",
        "lease timeout",
        "lease timed out",
        "lease lost",
        "lost its lease",
    ),
}

_OPTION_KEYS = frozenset({"rate_change_threshold", "min_rate", "quiet"})
_MISSING = object()
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_HOUR = timedelta(hours=1)


@dataclass(frozen=True)
class CauseGroupCount:
    """Number of ``no_delivery`` failures attributed to one cause group."""

    cause_group: str
    count: int
    share: float


@dataclass(frozen=True)
class NoDeliverySummary:
    """Counts of ``no_delivery`` failures per cause group.

    ``groups`` has one :class:`CauseGroupCount` per group in
    :data:`CAUSE_GROUPS` order, zero-filled.  ``total`` counts every
    classified failure.  ``hours`` is the number of whole UTC hours in the
    observation window: the earliest through the latest classified failure,
    inclusive, so it is ``0`` when there are no failures.
    """

    total: int
    hours: int
    groups: tuple[CauseGroupCount, ...]

    def count(self, cause_group: str) -> int:
        """Number of failures in ``cause_group``; unknown groups raise ``ValueError``."""
        for item in self.groups:
            if item.cause_group == cause_group:
                return item.count
        raise ValueError(
            f"unknown cause group {cause_group!r}; expected one of {CAUSE_GROUPS}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the summary as a plain mapping (friendly to JSON export)."""
        return {
            "total": self.total,
            "hours": self.hours,
            "groups": [
                {
                    "cause_group": item.cause_group,
                    "count": item.count,
                    "share": item.share,
                }
                for item in self.groups
            ],
        }


@dataclass(frozen=True)
class CauseAlert:
    """One hourly rate-of-change alert for a cause group.

    ``hour`` and ``previous_hour`` are whole UTC hours since the Unix epoch,
    consecutive hours of the observation window.  Rates are failure events
    per hour, so ``rate_of_change`` is ``(count - previous_count) /
    previous_count`` when ``previous_count`` is positive and ``None`` when
    it is zero (a jump from zero cannot be expressed as a ratio but still
    alerts).

    ``threshold`` is the ``rate_change_threshold`` the call applied and
    ``min_rate`` its ``min_rate``; ``ALERT_MIN_RATE`` stays fixed.  The
    ``direction`` is ``"increase"`` or ``"decrease"``.  ``previous_count``
    and ``count`` are the two hourly failure-event counts as ``int``.
    """

    hour: int
    previous_hour: int
    cause_group: str
    previous_count: int
    count: int
    previous_rate: float
    rate: float
    rate_of_change: float | None
    threshold: float
    min_rate: float
    direction: str

    @property
    def hour_of_day(self) -> int:
        """UTC hour of day (``0``-``23``) of the alert hour."""
        return self.hour % HOURS_PER_DAY

    def to_dict(self) -> dict[str, Any]:
        """Return the alert as a plain mapping (friendly to JSON export)."""
        return {
            "hour": self.hour,
            "hour_of_day": self.hour_of_day,
            "previous_hour": self.previous_hour,
            "cause_group": self.cause_group,
            "previous_count": self.previous_count,
            "count": self.count,
            "previous_rate": self.previous_rate,
            "rate": self.rate,
            "rate_of_change": self.rate_of_change,
            "threshold": self.threshold,
            "min_rate": self.min_rate,
            "direction": self.direction,
        }


@dataclass(frozen=True)
class _Options:
    """Validated alert options (internal, never exposed)."""

    rate_change_threshold: float
    min_rate: float
    quiet: bool


@dataclass(frozen=True)
class _ClassifiedEvent:
    """One validated failure event (internal, never exposed)."""

    hour: int
    cause_group: str


def classify_cause(event: Any) -> str:
    """Return the cause group of a single ``no_delivery`` failure ``event``.

    See the module docstring for the event format and the precedence between
    ``cause``, ``event`` and ``reason``.  Raises :class:`TypeError` when
    ``event`` is not a mapping or object or a field has the wrong type, and
    :class:`ValueError` when ``timestamp`` is missing or out of range, a text
    field is blank, or ``cause``/``event`` contradict each other or name an
    unknown value.
    """
    return _classify_event(event, "event").cause_group


def classify_no_delivery(
    events: Iterable[Any], options: Mapping[str, Any] | None = None
) -> NoDeliverySummary:
    """Count ``no_delivery`` failures in ``events`` per cause group.

    Returns a :class:`NoDeliverySummary`.  ``options`` is validated (unknown
    keys raise :class:`ValueError`) but no option changes the counts.
    Raises :class:`TypeError` when ``events`` is not an iterable of mappings
    or objects or ``options`` is not a mapping, and :class:`ValueError` for a
    malformed event or option value.
    """
    _parse_options(options)
    classified = _classify_all(events)
    counts = {group: 0 for group in CAUSE_GROUPS}
    for item in classified:
        counts[item.cause_group] += 1
    total = len(classified)
    hours = 0
    if classified:
        hours = max(item.hour for item in classified) - min(item.hour for item in classified) + 1
    groups = tuple(
        CauseGroupCount(
            cause_group=group,
            count=counts[group],
            share=counts[group] / total if total else 0.0,
        )
        for group in CAUSE_GROUPS
    )
    return NoDeliverySummary(total=total, hours=hours, groups=groups)


def hourly_failure_rates(
    events: Iterable[Any], options: Mapping[str, Any] | None = None
) -> dict[int, dict[str, float]]:
    """Return failure events per hour for every group in every window hour.

    The result maps each whole UTC hour since the epoch in the observation
    window (earliest to latest classified failure, inclusive) to
    ``{cause_group: rate}`` with one entry per group in :data:`CAUSE_GROUPS`
    order.  A rate is the number of failure events in that hour; empty hours
    are included as ``0.0`` and an input without failures returns an empty
    mapping.  Raises the same errors as :func:`classify_no_delivery`.
    """
    _parse_options(options)
    return _rate_table(_classify_all(events))


def cause_alerts(
    events: Iterable[Any], options: Mapping[str, Any] | None = None
) -> tuple[CauseAlert, ...]:
    """Raise hourly rate-of-change alerts for ``no_delivery`` cause groups.

    See the module docstring for the alert rule and the option keys.  The
    result is ordered by ascending window hour, then by :data:`CAUSE_GROUPS`
    priority, and is empty when no hour alerts.  Raises :class:`TypeError`
    when ``events`` or ``options`` has the wrong shape and :class:`ValueError`
    for a malformed event or option value.
    """
    parsed = _parse_options(options)
    table = _rate_table(_classify_all(events))
    hours = sorted(table)
    alerts: list[CauseAlert] = []
    for previous_hour, hour in zip(hours, hours[1:]):
        previous_rates = table[previous_hour]
        rates = table[hour]
        for group in CAUSE_GROUPS:
            alert = _alert(
                previous_hour, hour, group, previous_rates[group], rates[group], parsed
            )
            if alert is not None:
                alerts.append(alert)
    return tuple(alerts)


def _alert(
    previous_hour: int,
    hour: int,
    group: str,
    previous_rate: float,
    rate: float,
    parsed: _Options,
) -> CauseAlert | None:
    """The alert for one group between two consecutive window hours, if any."""
    if previous_rate == rate:
        return None
    change = _rate_of_change(previous_rate, rate)
    if change is None:
        # A jump from zero has no ratio: it alerts once the new rate reaches
        # ALERT_MIN_RATE and is not muted by the ratio-only ``min_rate``.
        if rate < ALERT_MIN_RATE:
            return None
        direction = INCREASE
    else:
        if min(previous_rate, rate) < parsed.min_rate:
            return None
        if abs(change) < parsed.rate_change_threshold:
            return None
        direction = INCREASE if change > 0 else DECREASE
    if parsed.quiet and direction != INCREASE:
        return None
    return CauseAlert(
        hour=hour,
        previous_hour=previous_hour,
        cause_group=group,
        previous_count=int(previous_rate),
        count=int(rate),
        previous_rate=previous_rate,
        rate=rate,
        rate_of_change=change,
        threshold=parsed.rate_change_threshold,
        min_rate=parsed.min_rate,
        direction=direction,
    )


def _rate_of_change(previous_rate: float, rate: float) -> float | None:
    """Relative change from ``previous_rate`` to ``rate``; ``None`` from zero."""
    if previous_rate == 0.0:
        return None
    return (rate - previous_rate) / previous_rate


def _rate_table(items: list[_ClassifiedEvent]) -> dict[int, dict[str, float]]:
    if not items:
        return {}
    counts: dict[tuple[int, str], int] = {}
    for item in items:
        key = (item.hour, item.cause_group)
        counts[key] = counts.get(key, 0) + 1
    first = min(item.hour for item in items)
    last = max(item.hour for item in items)
    table: dict[int, dict[str, float]] = {}
    for hour in range(first, last + 1):
        table[hour] = {group: float(counts.get((hour, group), 0)) for group in CAUSE_GROUPS}
    return table


def _classify_all(events: Any) -> list[_ClassifiedEvent]:
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError(
            f"events must be an iterable of failure events, got {type(events).__name__}"
        )
    try:
        iterator = iter(events)
    except TypeError:
        raise TypeError(
            f"events must be an iterable of failure events, got {type(events).__name__}"
        ) from None
    return [_classify_event(event, f"event {index}") for index, event in enumerate(iterator)]


def _classify_event(event: Any, label: str) -> _ClassifiedEvent:
    if event is None or isinstance(event, (str, bytes, int, float)):
        raise TypeError(
            f"{label} must be a mapping or an object, got {type(event).__name__}"
        )
    hour = _hour_bucket(_required(event, "timestamp", label), f"{label}: timestamp")

    kind_text = _required_text(event, "event", label)
    kind_group = _KINDS.get(_normalise(kind_text))

    explicit_text = _optional_text(event, "cause", label)
    explicit_group = None
    if explicit_text is not None:
        explicit_group = _GROUP_NAMES.get(_normalise(explicit_text))
        if explicit_group is None:
            raise ValueError(
                f"{label}: unknown cause {explicit_text!r}; expected one of {CAUSE_GROUPS}"
            )

    group = _resolve_group(explicit_group, explicit_text, kind_group, kind_text, label)
    if group is None:
        # No explicit group: a reason keyword may still identify one.
        reason = _optional_text(event, "reason", label)
        group = _group_from_reason(reason) if reason is not None else None
    return _ClassifiedEvent(hour=hour, cause_group=UNKNOWN if group is None else group)


def _resolve_group(
    explicit_group: str | None,
    explicit_text: str | None,
    kind_group: str | None,
    kind_text: str,
    label: str,
) -> str | None:
    """Reconcile ``cause`` and ``event``; ``None`` means neither names a group."""
    specific_kind = kind_group not in (None, UNKNOWN)
    if explicit_group is None:
        return kind_group if specific_kind else None
    if explicit_group == UNKNOWN:
        if specific_kind:
            raise ValueError(
                f"{label}: cause {explicit_text!r} contradicts event {kind_text!r}"
                f" ({kind_group})"
            )
        return UNKNOWN
    if specific_kind and kind_group != explicit_group:
        raise ValueError(
            f"{label}: cause {explicit_text!r} contradicts event {kind_text!r}"
            f" ({kind_group})"
        )
    return explicit_group


def _group_from_reason(reason: str) -> str | None:
    """First cause group whose keyword appears in ``reason``, in priority order."""
    lowered = reason.casefold()
    for group in CAUSE_GROUPS:
        for keyword in REASON_KEYWORDS.get(group, ()):
            if keyword in lowered:
                return group
    return None


def _normalise(text: str) -> str:
    # Spaces, hyphens and underscores are interchangeable, so "queue timeout",
    # "queue-timeout" and "queue_timeout" all name the same event kind.
    return " ".join(text.replace("-", " ").replace("_", " ").split()).lower()


#: Every recognised event kind mapped to its group, keyed by :func:`_normalise`.
_KINDS: dict[str, str] = {
    _normalise(kind): group for kind, group in {**EVENT_KINDS, **UNKNOWN_EVENT_KINDS}.items()
}
#: Cause group names keyed by :func:`_normalise`.
_GROUP_NAMES: dict[str, str] = {_normalise(group): group for group in CAUSE_GROUPS}


def _required_text(event: Any, name: str, label: str) -> str:
    text = _optional_text(event, name, label)
    if text is None:
        raise ValueError(f"{label}: '{name}' must be a non-empty string")
    return text


def _optional_text(event: Any, name: str, label: str) -> str | None:
    """Return a stripped text field, or ``None`` when absent, ``None`` or blank."""
    value = _field(event, name, label)
    if value is _MISSING or value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{label}: '{name}' must be a string, got {type(value).__name__}")
    text = value.strip()
    return text or None


def _required(event: Any, name: str, label: str) -> Any:
    value = _field(event, name, label)
    if value is _MISSING or value is None:
        raise ValueError(f"{label}: missing '{name}'")
    return value


def _field(event: Any, name: str, label: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name, _MISSING)
    return getattr(event, name, _MISSING)


def _hour_bucket(value: Any, label: str) -> int:
    """Whole UTC hours since the Unix epoch for a failure timestamp."""
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        if moment < _EPOCH:
            raise ValueError(f"{label} must not precede the Unix epoch")
        return (moment - _EPOCH) // _ONE_HOUR
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{label} must be epoch seconds or a datetime, got {type(value).__name__}"
        )
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return int(value // SECONDS_PER_HOUR)


def _parse_options(options: Any) -> _Options:
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping or None, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown options: {', '.join(unknown)}")

    threshold = _number_option("rate_change_threshold", options, DEFAULT_RATE_CHANGE_THRESHOLD)
    min_rate = _number_option("min_rate", options, DEFAULT_MIN_RATE)
    quiet = options.get("quiet", False)
    if not isinstance(quiet, bool):
        raise TypeError(f"quiet must be a bool, got {type(quiet).__name__}")
    return _Options(rate_change_threshold=threshold, min_rate=min_rate, quiet=quiet)


def _number_option(name: str, options: Mapping[str, Any], default: float) -> float:
    value = options.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return number + 0.0
