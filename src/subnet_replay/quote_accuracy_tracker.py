"""Quote accuracy tracker over injected job quote and settlement ledgers.

Pure Python standard library with exact :class:`decimal.Decimal` arithmetic.
For every job the tracker compares the amount that was quoted with the amount
that actually settled and reports the per-job errors together with a
deterministic aggregate summary of the whole cohort.

Inputs
------
``quotes`` and ``settlements`` are each any iterable whose items are mappings
or objects exposing the fields below.  A field is read from a mapping key or,
failing that, from an attribute of the same name.  Any other keys (for
example private requester metadata) are ignored and never reach the result.

``job_id``
    Non-empty string uniquely identifying the job.  Duplicate identifiers in
    the same ledger are rejected, and a quote and a settlement are matched
    only when their ``job_id`` values agree exactly.
``quoted_amount``
    Required on a quote record: the amount quoted for the job, a finite
    non-negative ``int``, ``float`` or ``Decimal``.  Floats are converted
    through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``settled_amount``
    Required on a settlement record: the amount the job settled for, in the
    same form.  It may exceed the quoted amount (an over-settlement carries a
    positive error) but may not be negative.

A quote and a settlement are paired by ``job_id`` regardless of input order.
Quotes without a matching settlement and settlements without a matching
quote are reported on their own and are left out of the error aggregates;
they are counted in ``unmatched_quote_count`` and ``unmatched_settlement_count``
respectively.  A job is reported once, at the position of its first
appearance across ``quotes`` followed by ``settlements``, so the report keeps
insertion order and never depends on how the iterables were chunked.

Per-job metrics
---------------
``difference`` (alias ``signed_error``)
    Exact ``settled_amount - quoted_amount`` for a matched job, or ``None``
    when the job is unmatched.  Positive values mean the job settled above
    its quote; negative values mean it settled below.
``absolute_error``
    Exact ``abs(difference)`` for a matched job, or ``None`` when unmatched.
``error_pct``
    ``abs(difference) / quoted_amount * 100`` rounded with :data:`ROUNDING`
    to :data:`PERCENT_PRECISION` decimal places in a local decimal context,
    or ``None`` when the job is unmatched or its quoted amount is zero,
    because a relative error over a zero quote is undefined.  A zero quote
    that settles at zero has zero absolute error and no percentage.
``quoted``, ``settled``
    ``True`` when the job has a quote record and a settlement record.

Per-job flags
-------------
``accurate``
    ``True`` when the job has a finite ``error_pct`` no greater than
    :data:`ACCURATE_THRESHOLD_PCT`.  Unmatched jobs and jobs with a ``None``
    percentage are never accurate.
``over_settled`` / ``under_settled``
    Whether a matched job settled strictly above or strictly below its quote.
    Both are ``False`` for an exact match and for an unmatched job.
``outlier``
    Whether the job's ``error_pct`` lies farther than
    :data:`OUTLIER_MAD_MULTIPLIER` median absolute deviations (MAD) from the
    cohort's median ``error_pct``.  The median and MAD are computed exactly
    over the rounded percentages of every job that has one; jobs without a
    percentage contribute to neither and are never outliers.  When the MAD
    is zero (no or one percentage, a single distinct value, or a majority
    tied at one value) the band collapses onto the median and no record is
    flagged, so a lone large error needs company before it stands out.

Aggregate summary
-----------------
``job_count``
    Number of reported jobs (matched and unmatched together).
``matched_count``
    Number of jobs with both a quote and a settlement.
``unmatched_quote_count`` / ``unmatched_settlement_count``
    Number of quotes without a settlement and settlements without a quote.
``exact_match_count``
    Number of matched jobs whose settled amount equals the quoted amount.
``priced_count``
    Number of jobs that have an ``error_pct`` (matched jobs with a non-zero
    quote).
``accurate_count``
    Number of jobs flagged ``accurate``.
``outlier_count``
    Number of jobs flagged ``outlier``.
``over_settled_count`` / ``under_settled_count``
    Number of matched jobs that settled above or below their quote.
``total_quoted_amount`` / ``total_settled_amount``
    Exact sums over the matched jobs; both are ``0`` when nothing matched.
    Unmatched records carry no comparable amount and are left out.
``total_absolute_error``
    Exact sum of ``absolute_error`` over the matched jobs.
``total_signed_error``
    Exact sum of ``difference`` over the matched jobs; positive over-settlements
    cancel negative under-settlements, so ``total_signed_error`` equals
    ``total_settled_amount - total_quoted_amount``.
``mean_absolute_error``
    ``total_absolute_error / matched_count`` divided in the bounded local
    context (so an exact quotient such as ``6.25`` stays exact and a repeating
    one is rounded to 28 significant digits), or ``None`` when no job matched.
``mean_signed_error``
    ``total_signed_error / matched_count`` divided the same way, or ``None``
    when no job matched.
``mean_absolute_error_pct`` (alias ``overall_error_pct``)
    ``total_absolute_error / total_quoted_amount * 100`` over the quoted
    amounts of the matched jobs, rounded like ``error_pct``; the
    amount-weighted average percentage error, or ``None`` when no matched job
    has a positive quote.  It is the ratio of the summed amounts, not the
    unweighted mean of ``error_pct``.
``max_absolute_error``
    Largest exact ``absolute_error`` over the matched jobs, or ``None`` when
    no job matched.
``max_absolute_error_pct``
    Largest ``error_pct`` over the jobs that have one, or ``None``.
``median_absolute_error``
    Exact median of ``absolute_error`` over the matched jobs (the middle
    value for an odd count, the exact mean of the two middle values for an
    even count), or ``None`` when no job matched.
``median_absolute_error_pct`` / ``median_error_pct``
    Exact median of the rounded ``error_pct`` values, or ``None`` when no
    job has a percentage.

``trackQuoteAccuracy(quotes, settlements)`` returns one immutable
:class:`QuoteAccuracyRecord` per job at its insertion position followed by a
single :class:`QuoteAccuracySummary` as the last element of the returned
list, so the result is directly unpackable as ``*records, summary`` with the
aggregate at ``result[-1]``.  An empty ledger pair yields ``[summary]`` with
zero counts and ``None`` errors.  The tracker raises :class:`TypeError` when
an input ledger, a record, a job identifier, an amount or the threshold has
the wrong type, and :class:`ValueError` for missing fields, invalid or
duplicate job identifiers, or negative or non-finite amounts or thresholds.
Inputs are never mutated and identical inputs always yield identical results,
whatever the caller's global decimal context or rounding mode.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "ACCURATE_THRESHOLD_PCT",
    "OUTLIER_MAD_MULTIPLIER",
    "PERCENT_PRECISION",
    "ROUNDING",
    "QuoteAccuracyRecord",
    "QuoteAccuracySummary",
    "trackQuoteAccuracy",
]

#: Default maximum ``error_pct`` at which a job still counts as ``accurate``.
ACCURATE_THRESHOLD_PCT = Decimal("5")
#: Default number of median absolute deviations beyond which an ``error_pct`` is an outlier.
OUTLIER_MAD_MULTIPLIER = Decimal("3.5")
#: Decimal places kept when rounding ``error_pct`` and ``mean_absolute_error_pct``.
PERCENT_PRECISION = 6
#: Rounding mode applied when quantizing percentages.
ROUNDING = ROUND_HALF_UP

_MISSING = object()
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_TWO = Decimal(2)

# Addition, subtraction and multiplication of decimals are exact given enough
# precision; a maximal context keeps aggregates independent of the caller's
# global decimal context and rounding mode.
_EXACT = decimal.Context(
    prec=decimal.MAX_PREC, rounding=ROUNDING, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
# Divisions may not terminate, so they use a bounded context and percentages
# are quantized immediately afterwards.  28 significant digits leaves a wide
# margin over the 6 decimal places kept by PERCENT_PRECISION.
_DIVIDE = decimal.Context(prec=2 * PERCENT_PRECISION + 16, rounding=ROUNDING)
_QUANTUM = Decimal(1).scaleb(-PERCENT_PRECISION)


@dataclass(frozen=True)
class QuoteAccuracyRecord:
    """Quote-versus-settlement accuracy of one job.

    ``quoted_amount`` is ``None`` for a settlement without a quote and
    ``settled_amount`` is ``None`` for a quote without a settlement.  Every
    error field is ``None`` for an unmatched job.
    """

    job_id: str
    quoted_amount: Decimal | None
    settled_amount: Decimal | None
    difference: Decimal | None
    absolute_error: Decimal | None
    error_pct: Decimal | None
    accurate: bool
    over_settled: bool
    under_settled: bool
    outlier: bool

    @property
    def matched(self) -> bool:
        """``True`` when the job has both a quote and a settlement."""
        return self.quoted_amount is not None and self.settled_amount is not None

    @property
    def quoted(self) -> bool:
        """``True`` when the job has a quote record."""
        return self.quoted_amount is not None

    @property
    def settled(self) -> bool:
        """``True`` when the job has a settlement record."""
        return self.settled_amount is not None

    @property
    def signed_error(self) -> Decimal | None:
        """Alias of :attr:`difference`: ``settled_amount - quoted_amount``."""
        return self.difference


@dataclass(frozen=True)
class QuoteAccuracySummary:
    """Deterministic aggregate accuracy over a whole job cohort.

    The summary is the last element returned by :func:`trackQuoteAccuracy`;
    :attr:`record_count` counts the per-job records that precede it.
    """

    job_count: int
    matched_count: int
    unmatched_quote_count: int
    unmatched_settlement_count: int
    exact_match_count: int
    priced_count: int
    accurate_count: int
    outlier_count: int
    over_settled_count: int
    under_settled_count: int
    total_quoted_amount: Decimal
    total_settled_amount: Decimal
    total_absolute_error: Decimal
    total_signed_error: Decimal
    mean_absolute_error: Decimal | None
    mean_signed_error: Decimal | None
    mean_absolute_error_pct: Decimal | None
    max_absolute_error: Decimal | None
    max_absolute_error_pct: Decimal | None
    median_absolute_error: Decimal | None
    median_absolute_error_pct: Decimal | None
    median_error_pct: Decimal | None

    @property
    def record_count(self) -> int:
        """Number of per-job records covered by the summary."""
        return self.job_count

    @property
    def overall_error_pct(self) -> Decimal | None:
        """Alias of :attr:`mean_absolute_error_pct`, the amount-weighted mean percentage error."""
        return self.mean_absolute_error_pct

    @property
    def unmatched_count(self) -> int:
        """Number of jobs missing a quote or a settlement."""
        return self.unmatched_quote_count + self.unmatched_settlement_count


def trackQuoteAccuracy(
    quotes: Iterable[Any],
    settlements: Iterable[Any],
    *,
    accurate_threshold_pct: Decimal | int | float = ACCURATE_THRESHOLD_PCT,
) -> list[QuoteAccuracyRecord | QuoteAccuracySummary]:
    """Return one :class:`QuoteAccuracyRecord` per job plus a :class:`QuoteAccuracySummary`.

    ``accurate_threshold_pct`` is the inclusive maximum ``error_pct`` at
    which a matched job still counts as ``accurate``; it defaults to
    :data:`ACCURATE_THRESHOLD_PCT` and is validated before any ledger is
    consumed.

    Jobs are reported in first-seen order across ``quotes`` and then
    ``settlements`` and the summary is appended last.  An empty pair of
    ledgers yields ``[summary]`` with zero counts and ``None`` errors.  Raises
    :class:`TypeError` when a ledger, a record, a job identifier, an amount or
    the threshold has the wrong type, and :class:`ValueError` for missing
    fields, blank or duplicate job identifiers, negative or non-finite
    amounts, or a negative or non-finite threshold.
    """
    threshold = _threshold(accurate_threshold_pct)
    quoted = _parse(quotes, "quote", "quoted_amount")
    settled = _parse(settlements, "settlement", "settled_amount")

    jobs: list[str] = []
    quoted_by_job: dict[str, Decimal] = {}
    settled_by_job: dict[str, Decimal] = {}
    for job_id, amount in quoted:
        if job_id not in quoted_by_job and job_id not in settled_by_job:
            jobs.append(job_id)
        quoted_by_job[job_id] = amount
    for job_id, amount in settled:
        if job_id not in quoted_by_job and job_id not in settled_by_job:
            jobs.append(job_id)
        settled_by_job[job_id] = amount

    computed: list[tuple[str, Decimal | None, Decimal | None, Decimal | None, Decimal | None, Decimal | None]] = []
    for job_id in jobs:
        quote = quoted_by_job.get(job_id)
        settle = settled_by_job.get(job_id)
        if quote is None or settle is None:
            computed.append((job_id, quote, settle, None, None, None))
            continue
        difference = _EXACT.subtract(settle, quote)
        absolute = _EXACT.abs(difference)
        computed.append((job_id, quote, settle, difference, absolute, _percent(absolute, quote)))

    percentages = sorted(pct for *_, pct in computed if pct is not None)
    median_pct = _median(percentages) if percentages else None
    mad = None
    if median_pct is not None:
        mad = _median([_EXACT.abs(_EXACT.subtract(pct, median_pct)) for pct in percentages])

    records: list[QuoteAccuracyRecord | QuoteAccuracySummary] = []
    matched_count = exact_match_count = priced_count = 0
    accurate_count = outlier_count = over_settled_count = under_settled_count = 0
    unmatched_quotes = unmatched_settlements = 0
    total_quoted = _ZERO
    total_settled = _ZERO
    total_absolute = _ZERO
    total_signed = _ZERO
    absolute_errors: list[Decimal] = []
    percentage_values: list[Decimal] = []

    for job_id, quote, settle, difference, absolute, pct in computed:
        if quote is None:
            unmatched_settlements += 1
        if settle is None:
            unmatched_quotes += 1
        matched = difference is not None
        if matched:
            matched_count += 1
            total_quoted = _EXACT.add(total_quoted, quote)
            total_settled = _EXACT.add(total_settled, settle)
            total_absolute = _EXACT.add(total_absolute, absolute)
            total_signed = _EXACT.add(total_signed, difference)
            absolute_errors.append(absolute)
        exact = matched and difference == 0
        if exact:
            exact_match_count += 1
        over = matched and difference > 0
        under = matched and difference < 0
        if over:
            over_settled_count += 1
        if under:
            under_settled_count += 1
        accurate = pct is not None and pct <= threshold
        if accurate:
            accurate_count += 1
        outlier = False
        if pct is not None:
            priced_count += 1
            percentage_values.append(pct)
            if median_pct is not None and mad is not None and mad != 0:
                outlier = _EXACT.abs(_EXACT.subtract(pct, median_pct)) > _EXACT.multiply(
                    OUTLIER_MAD_MULTIPLIER, mad
                )
            if outlier:
                outlier_count += 1
        records.append(
            QuoteAccuracyRecord(
                job_id=job_id,
                quoted_amount=quote,
                settled_amount=settle,
                difference=difference,
                absolute_error=absolute,
                error_pct=pct,
                accurate=accurate,
                over_settled=over,
                under_settled=under,
                outlier=outlier,
            )
        )

    absolute_errors.sort()
    percentage_values.sort()
    records.append(
        QuoteAccuracySummary(
            job_count=len(computed),
            matched_count=matched_count,
            unmatched_quote_count=unmatched_quotes,
            unmatched_settlement_count=unmatched_settlements,
            exact_match_count=exact_match_count,
            priced_count=priced_count,
            accurate_count=accurate_count,
            outlier_count=outlier_count,
            over_settled_count=over_settled_count,
            under_settled_count=under_settled_count,
            total_quoted_amount=total_quoted,
            total_settled_amount=total_settled,
            total_absolute_error=total_absolute,
            total_signed_error=total_signed,
            mean_absolute_error=_mean_total(total_absolute, matched_count),
            mean_signed_error=_mean_total(total_signed, matched_count),
            mean_absolute_error_pct=_percent(total_absolute, total_quoted),
            max_absolute_error=absolute_errors[-1] if absolute_errors else None,
            max_absolute_error_pct=percentage_values[-1] if percentage_values else None,
            median_absolute_error=_median(absolute_errors) if absolute_errors else None,
            median_absolute_error_pct=_median(percentage_values) if percentage_values else None,
            median_error_pct=median_pct,
        )
    )
    return records


def _parse(records: Any, kind: str, amount_field: str) -> list[tuple[str, Decimal]]:
    ledger = f"{kind}s"
    if records is None or isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"{ledger} must be an iterable of mappings or objects, got {type(records).__name__}"
        )
    try:
        items = list(records)
    except TypeError:
        raise TypeError(
            f"{ledger} must be an iterable of mappings or objects, got {type(records).__name__}"
        ) from None

    parsed: list[tuple[str, Decimal]] = []
    seen: set[str] = set()
    for index, record in enumerate(items):
        label = f"{kind} {index}"
        _check_record(record, label)
        job_id = _job_id(record, label)
        if job_id in seen:
            raise ValueError(f"{label}: duplicate job_id {job_id!r}")
        seen.add(job_id)
        parsed.append((job_id, _amount(record, amount_field, label)))
    return parsed


def _check_record(record: Any, label: str) -> None:
    if isinstance(record, Mapping):
        return
    if record is None or isinstance(
        record, (str, bytes, bytearray, int, float, complex, Decimal, bool)
    ):
        raise TypeError(f"{label} must be a mapping or object, got {type(record).__name__}")


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    return getattr(record, name, _MISSING)


def _job_id(record: Any, label: str) -> str:
    value = _field(record, "job_id")
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field 'job_id'")
    if not isinstance(value, str):
        raise TypeError(f"{label}: job_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{label}: job_id must be a non-empty string")
    return value


def _amount(record: Any, name: str, label: str) -> Decimal:
    value = _field(record, name)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{label}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        amount = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"{label}: {name} must be a number, got {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{label}: {name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{label}: {name} must be non-negative, got {value!r}")
    # Normalize signed zeros so -0 and 0 compare and report identically.
    return _ZERO if amount == 0 else amount


def _threshold(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(
            f"accurate_threshold_pct must be a number, got {type(value).__name__}"
        )
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"accurate_threshold_pct must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        threshold = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(
            f"accurate_threshold_pct must be a number, got {value!r}"
        ) from None
    if not threshold.is_finite():
        raise ValueError(f"accurate_threshold_pct must be finite, got {value!r}")
    if threshold < 0:
        raise ValueError(
            f"accurate_threshold_pct must be non-negative, got {value!r}"
        )
    return threshold


def _percent(absolute: Decimal, quoted: Decimal) -> Decimal | None:
    if quoted == 0:
        return None
    ratio = _DIVIDE.divide(_EXACT.multiply(absolute, _HUNDRED), quoted)
    # Quantizing appends PERCENT_PRECISION fractional digits, so the result
    # holds every integer digit of the ratio plus those fractional digits.
    # Widening the local precision to exactly that size lets even a ratio near
    # the largest representable magnitude round without overflowing.
    integer_digits = max(ratio.adjusted() + 1, 0)
    width = len(ratio.as_tuple().digits) + PERCENT_PRECISION + 2
    if integer_digits:
        width = max(width, integer_digits + PERCENT_PRECISION + 2)
    with decimal.localcontext(_DIVIDE) as context:
        context.prec = width
        return ratio.quantize(_QUANTUM, rounding=ROUNDING)


def _median(ordered: list[Decimal]) -> Decimal:
    values = sorted(ordered)
    count = len(values)
    middle = count // 2
    if count % 2:
        return values[middle]
    return _EXACT.divide(_EXACT.add(values[middle - 1], values[middle]), _TWO)


def _mean_total(total: Decimal, count: int) -> Decimal | None:
    if count == 0:
        return None
    if total == 0:
        return _ZERO
    # Dividing by an arbitrary integer can produce a non-terminating decimal;
    # the bounded context keeps the result deterministic without the huge
    # precision that an "exact" division would demand.
    return _DIVIDE.divide(total, Decimal(count))
