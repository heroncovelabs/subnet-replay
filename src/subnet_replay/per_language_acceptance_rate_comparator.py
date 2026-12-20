"""Compare per-language acceptance rates across replay runs (pure stdlib).

Each replay *run* is a mapping or an object exposing the same attributes:

``run_id``
    Non-empty string naming the run; surrounding whitespace is stripped.
    Run identifiers are case-sensitive and must be unique within a comparison.
``languages``
    The run's language records: a sequence of record mappings/objects, or a
    mapping of language name to a record mapping/object (a record mapping
    keyed by a language uses that key as the record's language).  ``entries``,
    ``records`` and ``by_language`` are accepted as aliases.

A *record* is a mapping or an object exposing:

``language``
    Non-empty string; surrounding whitespace is stripped and the name is
    case-sensitive.  Sequence records must state it; a mapping container
    supplies it as a key that need not be repeated in the value.
``accepted`` / ``total`` (alias ``samples``)
    Sample counts.  Both are non-negative integers (``bool`` rejected) and
    ``accepted <= total``.  Repeated records for the same language inside one
    run are added together into that run's ``accepted`` and ``total``.  A
    record states at least one of the two: a record stating only ``accepted``
    is understood to have :data:`DEFAULT_SAMPLES_PER_LANGUAGE` samples, and a
    record stating only ``total`` has ``accepted == total``.  A rate over zero
    samples is ``None``.

Other keys are ignored and never reach the output, and the inputs are never
mutated.  Runs are compared in the order supplied.  ``runs`` may also be a
single mapping with one entry per run, ``run_id -> run``: the value is a run
mapping/object (which may omit ``run_id``; it is then the key and an embedded
``run_id`` must match it), or directly a language container (records, a
language-to-record mapping, or a single record mapping).

The result
----------
:func:`compareLanguageAcceptanceRates` returns a list with one
:class:`LanguageAcceptanceComparison` per language named by some run (a
language seen only with zero samples is included).  Rates are exact fractions
of the counts, reported rounded half-even to :data:`DELTA_PLACES` decimal
places.  ``delta = latest_rate - baseline_rate`` and the sequential delta are
rounded the same way; they are kept consistent with the reported rates so a
``delta`` of ``0`` always means ``"unchanged"``, and rates that tie after
rounding are ordered by the language name.  The run with the highest exact
rate is ``source_run``; the latest run wins a tie among equal exact rates.

``total_accepted`` / ``total_samples``
    Counts pooled over every run naming the language; ``acceptance_rate``
    (alias ``rate``) is their ratio.
``baseline_run`` / ``baseline_rate``
    The first run naming the language with samples (``None`` when none has).
``latest_run`` / ``latest_rate``
    The last such run.
``source_run`` / ``source_rate``
    The run holding the language's highest rate; the latest such run wins a
    tie among equal exact rates.  ``previous_rate`` is the rate of the run
    just before ``source_run`` in input order (``None`` when ``source_run``
    is the first such run).
``delta`` / ``delta_pct``
    ``latest_rate - baseline_rate``: the net change between the first and the
    last run with samples.  Percentage deltas multiply the fraction by ``100``
    (``0.05`` -> ``5.0``).
``latest_delta`` / ``latest_delta_pct``
    ``latest_rate`` minus the rate of the preceding run with samples: the
    sequential change into the latest run.  Both are ``None`` when the
    language has a single run with samples.
``trend`` / ``latest_trend``
    ``"improved"`` (positive delta), ``"regressed"`` (negative delta) or
    ``"unchanged"`` (zero delta), and ``None`` when the delta is ``None``.
    Since ``source_rate`` is the highest rate, ``trend != "regressed"`` means
    the latest rate holds the highest rate seen.
``rank``
    The 1-based position of the language in the returned list: descending
    ``source_rate`` with ties broken by ascending language name, languages
    without a rate last in first-seen order.
``runs``
    Per-run :class:`LanguageRunAcceptance` counts for every run naming the
    language, in input order (zero-sample runs included).

A language with no run with samples reports ``None`` rates, deltas and
trends.  An empty ``runs`` collection, or runs without languages, produce an
empty list.  Raises :class:`TypeError` when ``runs`` is not an ordered
iterable of runs or a mapping of runs (sets have no order and are rejected),
a record is not a mapping or object, or a count is not an integer; raises
:class:`ValueError` for a missing or blank ``run_id`` or language, a duplicate
``run_id``, a conflicting embedded ``run_id``, a negative count or
``accepted > total``.
"""
from __future__ import annotations

import dataclasses
import decimal
from collections.abc import Iterable, Mapping
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

__all__ = [
    "DEFAULT_SAMPLES_PER_LANGUAGE",
    "DELTA_PLACES",
    "LANGUAGE_SOURCE_KEYS",
    "ROUNDING",
    "LanguageAcceptanceComparison",
    "LanguageRunAcceptance",
    "compareLanguageAcceptanceRates",
    "compare_language_acceptance_rates",
]

TREND_IMPROVED = "improved"
TREND_REGRESSED = "regressed"
TREND_UNCHANGED = "unchanged"

#: Samples assumed by a record that states only ``accepted``.
DEFAULT_SAMPLES_PER_LANGUAGE = 100
#: Decimal places kept when rounding rates and deltas.
DELTA_PLACES = 6
#: Rounding mode applied to every rounded rate and delta.
ROUNDING = ROUND_HALF_EVEN
#: Run keys searched, in order, for the run's language records.
LANGUAGE_SOURCE_KEYS = ("languages", "entries", "records", "by_language")

_MISSING = object()
_HUNDRED = Decimal(100)
_QUANTUM = Decimal(1).scaleb(-DELTA_PLACES)
#: Wide enough that arithmetic on rounded rates never rounds early.
_EXACT = decimal.Context(
    prec=decimal.MAX_PREC, rounding=ROUND_HALF_EVEN, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
)
#: Precision used to divide two counts; far beyond the rounding step.
_DIVIDE_PRECISION = 60

#: Scalars can never be a run, a record, or a container of records.
_SCALARS = (str, bytes, bytearray, bool, int, float, complex, Decimal)
#: Sequences are containers of records, never records themselves.
_SEQUENCES = (list, tuple)
#: Unordered collections are rejected: they cannot define a chronological order.
_UNORDERED = (set, frozenset)


# --- public records ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LanguageRunAcceptance:
    """Acceptance counts of one language inside one replay run."""

    run_id: str
    language: str
    accepted: int
    total: int

    @property
    def rate(self) -> Decimal | None:
        """``accepted / total`` rounded to :data:`DELTA_PLACES`, or ``None`` without samples."""
        return _rounded_ratio(self.accepted, self.total)

    @property
    def acceptance_rate(self) -> Decimal | None:
        """Alias of :attr:`rate`."""
        return self.rate

    def to_dict(self) -> dict[str, Any]:
        """Return the counts as a plain dict with a fixed key order."""
        return {
            "run_id": self.run_id,
            "language": self.language,
            "accepted": self.accepted,
            "total": self.total,
            "rate": _plain(self.rate),
        }


@dataclasses.dataclass(frozen=True)
class LanguageAcceptanceComparison:
    """Comparison of one language's acceptance rate across replay runs.

    See the module docstring for the meaning of every field; ``runs`` holds
    the per-run counts of the runs naming the language, in input order.
    Rates and deltas are :class:`~decimal.Decimal` values rounded to
    :data:`DELTA_PLACES` (``None`` when unknown); ``to_dict`` renders them as
    plain floats.
    """

    language: str
    total_accepted: int
    total_samples: int
    run_count: int
    runs: tuple[LanguageRunAcceptance, ...]
    baseline_run: str | None
    baseline_rate: Decimal | None
    latest_run: str | None
    latest_rate: Decimal | None
    source_run: str | None
    source_rate: Decimal | None
    previous_rate: Decimal | None
    delta: Decimal | None
    delta_pct: Decimal | None
    latest_delta: Decimal | None
    latest_delta_pct: Decimal | None
    trend: str | None
    latest_trend: str | None
    rank: int

    @property
    def acceptance_rate(self) -> Decimal | None:
        """Pooled acceptance rate over every run naming the language."""
        return _rounded_ratio(self.total_accepted, self.total_samples)

    @property
    def rate(self) -> Decimal | None:
        """Alias of :attr:`acceptance_rate`."""
        return self.acceptance_rate

    @property
    def improved(self) -> bool:
        """True when the latest rate rose above the baseline rate."""
        return self.trend == TREND_IMPROVED

    @property
    def regressed(self) -> bool:
        """True when the latest rate fell below the baseline rate."""
        return self.trend == TREND_REGRESSED

    @property
    def unchanged(self) -> bool:
        """True when the latest rate equals the baseline rate."""
        return self.trend == TREND_UNCHANGED

    def by_run(self) -> dict[str, LanguageRunAcceptance]:
        """Mapping of ``run_id`` to the run's counts, in input order."""
        return {row.run_id: row for row in self.runs}

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as a JSON-friendly dict with a fixed key order."""
        return {
            "language": self.language,
            "acceptance_rate": _plain(self.acceptance_rate),
            "total_accepted": self.total_accepted,
            "total_samples": self.total_samples,
            "run_count": self.run_count,
            "baseline_run": self.baseline_run,
            "baseline_rate": _plain(self.baseline_rate),
            "latest_run": self.latest_run,
            "latest_rate": _plain(self.latest_rate),
            "source_run": self.source_run,
            "source_rate": _plain(self.source_rate),
            "previous_rate": _plain(self.previous_rate),
            "delta": _plain(self.delta),
            "delta_pct": _plain(self.delta_pct),
            "latest_delta": _plain(self.latest_delta),
            "latest_delta_pct": _plain(self.latest_delta_pct),
            "trend": self.trend,
            "latest_trend": self.latest_trend,
            "rank": self.rank,
            "runs": [row.to_dict() for row in self.runs],
        }


def compareLanguageAcceptanceRates(runs: Iterable[Any]) -> list[LanguageAcceptanceComparison]:
    """Compare per-language acceptance rates across replay ``runs``.

    Returns one :class:`LanguageAcceptanceComparison` per language found in
    any run, in rank order (highest ``source_rate`` first, ties by ascending
    language name, languages without a rate last in first-seen order).  An
    empty ``runs`` collection, or runs without languages, yields an empty
    list.

    Raises :class:`TypeError` when ``runs`` is not an ordered iterable of run
    mappings/objects or a mapping of ``run_id`` to runs, when a record is not
    a mapping or object, or when a count is not an integer.  Raises
    :class:`ValueError` for a missing, blank or duplicate ``run_id``, a
    missing or blank language, a negative count or ``accepted > total``.
    """
    parsed = _parse_runs(runs)
    # Per language: (run_id, accepted, total) for each run naming it, in order.
    counts_by_language: dict[str, list[tuple[str, int, int]]] = {}
    for run_id, counts in parsed:
        for language, (accepted, total) in counts.items():
            counts_by_language.setdefault(language, []).append((run_id, accepted, total))

    compared = [_compare_language(language, rows) for language, rows in counts_by_language.items()]
    ranked = sorted(compared, key=_rank_key)
    return [
        dataclasses.replace(comparison, rank=rank)
        for rank, (comparison, _) in enumerate(ranked, start=1)
    ]


#: Snake-case alias for :func:`compareLanguageAcceptanceRates`.
compare_language_acceptance_rates = compareLanguageAcceptanceRates


# --- per-language comparison ------------------------------------------------


def _rounded_ratio(accepted: int, total: int) -> Decimal | None:
    """``accepted / total`` rounded half-even to :data:`DELTA_PLACES`, or ``None``."""
    if total == 0:
        return None
    context = decimal.Context(
        prec=_DIVIDE_PRECISION, rounding=ROUND_HALF_EVEN, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN
    )
    ratio = context.divide(Decimal(accepted), Decimal(total))
    rounded = _EXACT.quantize(ratio, _QUANTUM)
    return Decimal(0) if rounded == 0 else rounded


def _compare_language(
    language: str, rows: list[tuple[str, int, int]]
) -> tuple[LanguageAcceptanceComparison, Decimal | None]:
    run_rows = tuple(
        LanguageRunAcceptance(run_id=run_id, language=language, accepted=accepted, total=total)
        for run_id, accepted, total in rows
    )
    total_accepted = sum(row.accepted for row in run_rows)
    total_samples = sum(row.total for row in run_rows)

    # Runs with zero samples have no rate: they are kept in ``runs`` but do
    # not take part in the rate comparison.
    sample_rows = [row for row in run_rows if row.total]
    if not sample_rows:
        return (
            LanguageAcceptanceComparison(
                language=language,
                total_accepted=total_accepted,
                total_samples=total_samples,
                run_count=len(run_rows),
                runs=run_rows,
                baseline_run=None,
                baseline_rate=None,
                latest_run=None,
                latest_rate=None,
                source_run=None,
                source_rate=None,
                previous_rate=None,
                delta=None,
                delta_pct=None,
                latest_delta=None,
                latest_delta_pct=None,
                trend=None,
                latest_trend=None,
                rank=0,
            ),
            None,
        )

    # Round the difference from the baseline first: it is the reported
    # ``delta``, and ``latest_rate`` is re-anchored to ``baseline + delta`` so
    # that every later comparison agrees with it exactly.
    baseline_row = sample_rows[0]
    baseline_rate = _rounded_ratio(baseline_row.accepted, baseline_row.total)
    assert baseline_rate is not None
    last_row = sample_rows[-1]
    raw_last = _rounded_ratio(last_row.accepted, last_row.total)
    assert raw_last is not None
    delta = _rounded_difference(raw_last, baseline_rate)
    delta_pct = _rounded_difference(raw_last, baseline_rate, percent=True)

    # Rounded rate of every run, the latest one re-anchored to the reported delta.
    rates: list[Decimal] = []
    for row in sample_rows:
        rate = _rounded_ratio(row.accepted, row.total)
        assert rate is not None
        rates.append(rate)
    rates[-1] = _EXACT.add(baseline_rate, delta)

    latest_row, latest_rate = sample_rows[-1], rates[-1]
    # Highest rate wins; the latest run wins a tie.
    source_index = 0
    source_rate = rates[0]
    for index, rate in enumerate(rates[1:], start=1):
        if rate >= source_rate:
            source_index, source_rate = index, rate
    source_row = sample_rows[source_index]
    previous_rate = rates[source_index - 1] if source_index > 0 else None
    if len(rates) < 2:
        latest_delta = latest_delta_pct = None
    else:
        latest_delta = _rounded_difference(latest_rate, rates[-2])
        latest_delta_pct = _rounded_difference(latest_rate, rates[-2], percent=True)

    comparison = LanguageAcceptanceComparison(
        language=language,
        total_accepted=total_accepted,
        total_samples=total_samples,
        run_count=len(run_rows),
        runs=run_rows,
        baseline_run=baseline_row.run_id,
        baseline_rate=baseline_rate,
        latest_run=latest_row.run_id,
        latest_rate=latest_rate,
        source_run=source_row.run_id,
        source_rate=source_rate,
        previous_rate=previous_rate,
        delta=delta,
        delta_pct=delta_pct,
        latest_delta=latest_delta,
        latest_delta_pct=latest_delta_pct,
        trend=_classify(delta),
        latest_trend=_classify(latest_delta),
        rank=0,
    )
    return comparison, source_rate


def _rank_key(
    item: tuple[LanguageAcceptanceComparison, Decimal | None]
) -> tuple[bool, Decimal, str]:
    comparison, rate = item
    # Descending by the rounded rate; negating a Decimal avoids float conversion.
    return (rate is None, Decimal(0) if rate is None else -rate, comparison.language)


def _rounded_difference(left: Decimal, right: Decimal, *, percent: bool = False) -> Decimal:
    """``left - right`` rounded half-even to :data:`DELTA_PLACES` (``percent`` scales by 100)."""
    difference = _EXACT.subtract(left, right)
    if percent:
        difference = _EXACT.multiply(difference, _HUNDRED)
    rounded = _EXACT.quantize(difference, _QUANTUM)
    return Decimal(0) if rounded == 0 else rounded


def _plain(value: Decimal | None) -> float | None:
    """Render a rounded Decimal as a plain float for JSON-friendly output."""
    return None if value is None else float(value)


def _classify(delta: Decimal | None) -> str | None:
    if delta is None:
        return None
    if delta > 0:
        return TREND_IMPROVED
    if delta < 0:
        return TREND_REGRESSED
    return TREND_UNCHANGED


# --- parsing ----------------------------------------------------------------


def _is_plain(value: Any) -> bool:
    """True for a scalar or container that can never carry named fields."""
    return (
        value is None
        or isinstance(value, _SCALARS)
        or isinstance(value, _SEQUENCES)
        or isinstance(value, _UNORDERED)
    )


def _parse_runs(runs: Any) -> list[tuple[str, dict[str, tuple[int, int]]]]:
    if isinstance(runs, _UNORDERED):
        raise TypeError(
            f"runs must be an ordered iterable of run mappings, got {type(runs).__name__}"
        )
    if runs is None or isinstance(runs, _SCALARS):
        raise TypeError(
            f"runs must be an iterable of run mappings or a mapping of run_id to run, "
            f"got {type(runs).__name__}"
        )
    if isinstance(runs, Mapping):
        return [
            _parse_mapping_run(key, value, position)
            for position, (key, value) in enumerate(runs.items())
        ]

    try:
        iterator = iter(runs)
    except TypeError:
        raise TypeError(
            f"runs must be an iterable of run mappings or a mapping of run_id to run, "
            f"got {type(runs).__name__}"
        ) from None

    parsed: list[tuple[str, dict[str, tuple[int, int]]]] = []
    seen: set[str] = set()
    for position, run in enumerate(iterator):
        run_id = _run_id_of(run, f"run {position}")
        if run_id in seen:
            raise ValueError(f"run {position}: duplicate run_id {run_id!r}")
        seen.add(run_id)
        parsed.append((run_id, _parse_language_counts(run, run_id)))
    return parsed


def _parse_mapping_run(key: Any, value: Any, position: int) -> tuple[str, dict[str, tuple[int, int]]]:
    """Parse one ``run_id -> run`` entry of a ``runs`` mapping.

    The value is a run mapping/object (``run_id`` optional, and when present
    it must match the key) or directly a language container: a sequence of
    records, a language-to-record mapping, or one record mapping.
    """
    where = f"runs mapping entry {position}"
    run_id = _strip(key, where, "run_id")
    label = f"run {run_id!r}"

    if isinstance(value, Mapping):
        if _has_language_source(value):
            return run_id, _parse_run_fields(value, run_id, where)
        if "language" in value:
            # One language record: ``{"language": ..., "accepted": ..., "total": ...}``.
            record = _parse_record(value, f"{label} language record", container_key=_MISSING)
            return run_id, {record[0]: (record[1], record[2])}
        # A language-to-record mapping such as ``{"python": {...}, "go": {...}}``.
        return run_id, _collect_counts(_iter_language_records(value, label, "languages"))

    if isinstance(value, _UNORDERED):
        raise TypeError(
            f"{label}: language records must be an ordered sequence, got {type(value).__name__}"
        )
    if isinstance(value, _SEQUENCES):
        return run_id, _collect_counts(_iter_language_records(value, label, "languages"))
    if _is_plain(value):
        raise TypeError(f"{label}: must be a run mapping or object, got {type(value).__name__}")
    if _has_language_source(value) or _fetch(value, "language") is not _MISSING:
        return run_id, _parse_run_fields(value, run_id, where)
    # Any other iterable (generator, custom container) of language records.
    return run_id, _collect_counts(_iter_language_records(value, label, "languages"))


def _has_language_source(source: Any) -> bool:
    """True when a run carries its language records under one of the known keys."""
    return any(_fetch(source, key) is not _MISSING for key in LANGUAGE_SOURCE_KEYS)


def _parse_run_fields(run: Any, run_id: str, where: str) -> dict[str, tuple[int, int]]:
    embedded = _embedded_run_id(run)
    if embedded is not None and embedded != run_id:
        raise ValueError(f"{where}: embedded run_id {embedded!r} differs from its key {run_id!r}")
    return _parse_language_counts(run, run_id)


def _run_id_of(run: Any, where: str) -> str:
    if _is_plain(run):
        raise TypeError(f"{where}: must be a run mapping or object, got {type(run).__name__}")
    value = _fetch(run, "run_id")
    if value is _MISSING:
        raise ValueError(f"{where}: missing required field 'run_id'")
    return _strip(value, where, "run_id")


def _embedded_run_id(run: Any) -> str | None:
    """The run's own ``run_id`` when one is embedded, else ``None``."""
    if _is_plain(run):
        return None
    value = _fetch(run, "run_id")
    if value is _MISSING:
        return None
    return _strip(value, "run", "run_id")


def _strip(value: Any, where: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where}: {name} must be a non-empty string, got {value!r}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{where}: {name} must be a non-empty string, got {value!r}")
    return stripped


def _fetch(source: Any, name: str) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, _MISSING)
    return getattr(source, name, _MISSING)


def _parse_language_counts(run: Any, run_id: str) -> dict[str, tuple[int, int]]:
    label = f"run {run_id!r}"
    if _is_plain(run):
        raise TypeError(f"{label}: must be a run mapping or object, got {type(run).__name__}")
    raw: Any = _MISSING
    source_key = ""
    for key in LANGUAGE_SOURCE_KEYS:
        value = _fetch(run, key)
        if value is not _MISSING:
            raw, source_key = value, key
            break
    if raw is _MISSING:
        if _fetch(run, "language") is not _MISSING:
            # The run itself is a single language record.
            record = _parse_record(run, f"{label} language record", container_key=_MISSING)
            return {record[0]: (record[1], record[2])}
        raise ValueError(
            f"{label}: missing required field 'languages' "
            f"(aliases: {', '.join(LANGUAGE_SOURCE_KEYS[1:])})"
        )
    return _collect_counts(_iter_language_records(raw, label, source_key))


def _collect_counts(triples: Iterable[tuple[str, int, int]]) -> dict[str, tuple[int, int]]:
    counts: dict[str, tuple[int, int]] = {}
    for language, accepted, total in triples:
        previous = counts.get(language, (0, 0))
        counts[language] = (previous[0] + accepted, previous[1] + total)
    return counts


def _iter_language_records(raw: Any, label: str, source_key: str) -> list[tuple[str, int, int]]:
    """Normalize one run's language container into ``(language, accepted, total)`` triples."""
    if raw is None or isinstance(raw, _SCALARS):
        raise TypeError(
            f"{label}: {source_key} must be a sequence or mapping of language records, "
            f"got {type(raw).__name__}"
        )
    if isinstance(raw, Mapping):
        return [
            _parse_record(record, f"{label} language {key!r}", container_key=key)
            for key, record in raw.items()
        ]
    if isinstance(raw, _UNORDERED):
        raise TypeError(
            f"{label}: {source_key} must be an ordered sequence or mapping of language records, "
            f"got {type(raw).__name__}"
        )
    try:
        items = list(raw)
    except TypeError:
        raise TypeError(
            f"{label}: {source_key} must be a sequence or mapping of language records, "
            f"got {type(raw).__name__}"
        ) from None
    return [
        _parse_record(record, f"{label} language record {index}", container_key=_MISSING)
        for index, record in enumerate(items)
    ]


def _parse_record(record: Any, where: str, *, container_key: Any) -> tuple[str, int, int]:
    """Return ``(language, accepted, total)`` for one record or mapping entry.

    ``container_key`` is the language name when the record comes from a
    language-to-records mapping.  A mapping usually holds one record per
    language; a sequence of such records under one key is also summed.
    """
    if container_key is not _MISSING:
        language = _strip(container_key, where, "language")
        if isinstance(record, _SEQUENCES):
            triples = [
                _parse_record_fields(item, f"{where} record {index}")
                for index, item in enumerate(record)
            ]
            return language, sum(item[0] for item in triples), sum(item[1] for item in triples)
        accepted, total = _parse_record_fields(record, where)
        return language, accepted, total

    if _is_plain(record):
        raise TypeError(
            f"{where}: must be a mapping or object with language counts, got {type(record).__name__}"
        )
    declared = _fetch(record, "language")
    if declared is _MISSING:
        raise ValueError(f"{where}: missing required field 'language'")
    language = _strip(declared, where, "language")
    accepted, total = _parse_record_fields(record, where)
    return language, accepted, total


def _parse_record_fields(record: Any, where: str) -> tuple[int, int]:
    """Read and validate the ``accepted`` / ``total`` counts of one record."""
    if _is_plain(record):
        raise TypeError(
            f"{where}: must be a mapping or object with language counts, got {type(record).__name__}"
        )
    accepted = _optional_count(record, "accepted", where)
    total = _optional_count(record, "total", where)
    samples = _optional_count(record, "samples", where)
    if total is not _MISSING and samples is not _MISSING and total != samples:
        raise ValueError(f"{where}: 'total' ({total}) and 'samples' ({samples}) disagree")
    if total is _MISSING:
        total = samples
    if accepted is _MISSING and total is _MISSING:
        raise ValueError(
            f"{where}: missing required fields 'accepted' and 'total' (or its alias 'samples')"
        )
    if total is _MISSING:
        total = DEFAULT_SAMPLES_PER_LANGUAGE
    if accepted is _MISSING:
        accepted = total
    if accepted > total:
        raise ValueError(f"{where}: accepted ({accepted}) exceeds total ({total})")
    return accepted, total


def _optional_count(source: Any, name: str, where: str) -> Any:
    value = _fetch(source, name)
    if value is _MISSING:
        return _MISSING
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}: {name!r} must be a non-negative int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{where}: {name!r} must be >= 0, got {value!r}")
    return value
