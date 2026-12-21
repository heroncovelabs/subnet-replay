"""Quote-to-settled completion funnel tracker.

Pure Python standard library with exact :class:`decimal.Decimal` ratios.  The
tracker follows every job through the five funnel stages listed in
:data:`STAGES` (quoted -> enqueued -> leased -> graded -> accepted) and
reports how many jobs reached each stage together with the conversion rate
between consecutive stages.  The report carries only job counts and ratios,
so it is safe to publish from the public repo; no private repo pricing,
reserve or margin data is read or emitted.

Inputs
------
``events`` is any iterable whose items are mappings or objects exposing the
fields below.  A field is read from a mapping key or, failing that, from an
attribute of the same name.  Any other keys are ignored and never reach the
result.

``job_id``
    Non-empty string identifying the job.
``stage``
    One of :data:`STAGES`.  Repeated events for the same job and stage are
    idempotent.

Funnel semantics
----------------
A job counts at every stage up to and including the furthest stage it
reached, so an ``accepted`` event alone implies the job was also quoted,
enqueued, leased and Graded.  Stage counts are therefore non-increasing and
the funnel never depends on event order.

For each stage the tracker reports:

``count``
    Number of jobs that reached the stage.
``conversion_rate``
    ``count / previous_stage_count``, or ``None`` for the first stage and
    whenever the previous stage is empty.
``cumulative_rate``
    ``count / quoted_count``, or ``None`` when no job was quoted.
``dropped``
    Number of jobs that stopped at the previous stage (``0`` for the first
    stage).

Ratios are rounded with :data:`ROUNDING` to :data:`RATIO_PRECISION` decimal
places.  :func:`track_quote_to_settle` raises :class:`TypeError` when the
event stream, an event or a field has the wrong type, and :class:`ValueError`
for missing fields, blank job identifiers or unknown stages.  Inputs are
never mutated and identical inputs always yield identical results.
"""
from __future__ import annotations

import decimal
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

__all__ = [
    "RATIO_PRECISION",
    "ROUNDING",
    "SIGNATURE",
    "STAGES",
    "FunnelStage",
    "QuoteToSettleFunnel",
    "render_funnel_markdown",
    "track_quote_to_settle",
]

#: Funnel stages in order, from the initial quote to the accepted settlement.
STAGES: tuple[str, ...] = ("quoted", "enqueued", "leased", "graded", "accepted")
#: Decimal places kept when rounding ratios.
RATIO_PRECISION = 6
#: Rounding mode applied when quantizing ratios.
ROUNDING = ROUND_HALF_UP
#: Signature appended to rendered external text.
SIGNATURE = "The Ormas team"

_MISSING = object()
_STAGE_INDEX = {stage: index for index, stage in enumerate(STAGES)}
_STAGE_LABELS = {
    "quoted": "Quoted",
    "enqueued": "Enqueued",
    "leased": "Leased",
    "graded": "Graded",
    "accepted": "Accepted",
}
_QUANTUM = Decimal(1).scaleb(-RATIO_PRECISION)
_CONTEXT = decimal.Context(prec=28, rounding=ROUNDING)


@dataclass(frozen=True)
class FunnelStage:
    """Job count and conversion figures for one funnel stage."""

    stage: str
    count: int
    conversion_rate: Decimal | None
    cumulative_rate: Decimal | None
    dropped: int


@dataclass(frozen=True)
class QuoteToSettleFunnel:
    """Deterministic quote-to-settled funnel over a job cohort."""

    job_count: int
    stages: tuple[FunnelStage, ...]

    @property
    def settle_ratio(self) -> Decimal | None:
        """Share of quoted jobs that were accepted, or ``None`` when none were quoted."""
        return self.stages[-1].cumulative_rate

    @property
    def bottleneck(self) -> str | None:
        """Stage with the largest drop from its predecessor (earliest wins ties), or ``None``."""
        worst: FunnelStage | None = None
        for entry in self.stages[1:]:
            if entry.dropped and (worst is None or entry.dropped > worst.dropped):
                worst = entry
        return worst.stage if worst is not None else None

    def stage(self, name: str) -> FunnelStage:
        """Return the :class:`FunnelStage` named ``name``; raise :class:`KeyError` if unknown."""
        if name not in _STAGE_INDEX:
            raise KeyError(name)
        return self.stages[_STAGE_INDEX[name]]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping with ratios rendered as strings."""
        return {
            "job_count": self.job_count,
            "settle_ratio": _text(self.settle_ratio),
            "bottleneck": self.bottleneck,
            "stages": [
                {
                    "stage": entry.stage,
                    "count": entry.count,
                    "conversion_rate": _text(entry.conversion_rate),
                    "cumulative_rate": _text(entry.cumulative_rate),
                    "dropped": entry.dropped,
                }
                for entry in self.stages
            ],
        }


def track_quote_to_settle(events: Iterable[Any]) -> QuoteToSettleFunnel:
    """Build the :class:`QuoteToSettleFunnel` for ``events``.

    Raises :class:`TypeError` for a non-iterable stream, a non-record event or
    a non-string field, and :class:`ValueError` for a missing field, a blank
    ``job_id`` or a stage outside :data:`STAGES`.
    """
    if events is None or isinstance(events, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"events must be an iterable of records, got {type(events).__name__}")
    try:
        items = list(events)
    except TypeError:
        raise TypeError(
            f"events must be an iterable of records, got {type(events).__name__}"
        ) from None

    furthest: dict[str, int] = {}
    for index, event in enumerate(items):
        label = f"event {index}"
        if event is None or isinstance(
            event, (str, bytes, bytearray, int, float, complex, Decimal)
        ):
            raise TypeError(f"{label} must be a mapping or object, got {type(event).__name__}")
        job_id = _string_field(event, "job_id", label)
        if not job_id.strip():
            raise ValueError(f"{label}: job_id must be a non-empty string")
        stage = _string_field(event, "stage", label)
        if stage not in _STAGE_INDEX:
            raise ValueError(f"{label}: unknown stage {stage!r}; expected one of {STAGES}")
        furthest[job_id] = max(furthest.get(job_id, 0), _STAGE_INDEX[stage])

    counts = [0] * len(STAGES)
    for reached in furthest.values():
        for position in range(reached + 1):
            counts[position] += 1

    stages: list[FunnelStage] = []
    for position, name in enumerate(STAGES):
        previous = counts[position - 1] if position else None
        stages.append(
            FunnelStage(
                stage=name,
                count=counts[position],
                conversion_rate=_ratio(counts[position], previous) if previous is not None else None,
                cumulative_rate=_ratio(counts[position], counts[0]),
                dropped=previous - counts[position] if previous is not None else 0,
            )
        )
    return QuoteToSettleFunnel(job_count=len(furthest), stages=tuple(stages))


def render_funnel_markdown(funnel: QuoteToSettleFunnel) -> str:
    """Render ``funnel`` as a public-safe Markdown table signed by :data:`SIGNATURE`."""
    if not isinstance(funnel, QuoteToSettleFunnel):
        raise TypeError(f"funnel must be a QuoteToSettleFunnel, got {type(funnel).__name__}")
    lines = [
        "## Quote-to-settled funnel",
        "",
        f"Jobs tracked: {funnel.job_count}",
        f"Settle ratio: {_percent(funnel.settle_ratio)}",
        f"Bottleneck: {_STAGE_LABELS[funnel.bottleneck] if funnel.bottleneck else 'none'}",
        "",
        "| Stage | Jobs | Step conversion | From quote | Dropped |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for entry in funnel.stages:
        lines.append(
            f"| {_STAGE_LABELS[entry.stage]} | {entry.count} | {_percent(entry.conversion_rate)}"
            f" | {_percent(entry.cumulative_rate)} | {entry.dropped} |"
        )
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)


def _string_field(record: Any, name: str, label: str) -> str:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    if not isinstance(value, str):
        raise TypeError(f"{label}: {name} must be a string, got {type(value).__name__}")
    return value


def _ratio(numerator: int, denominator: int) -> Decimal | None:
    if denominator == 0:
        return None
    return _CONTEXT.quantize(_CONTEXT.divide(Decimal(numerator), Decimal(denominator)), _QUANTUM)


def _text(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def _percent(value: Decimal | None) -> str:
    if value is None:
        return "n/a"
    scaled = _CONTEXT.multiply(value, Decimal(100))
    return f"{_CONTEXT.quantize(scaled, Decimal('0.01'))}%"
