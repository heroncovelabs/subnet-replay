"""Deterministic CSV + JSON export of multi-wave benchmark results (stdlib only).

A benchmark wave is one :class:`BenchmarkWave` (or mapping / attribute-bearing
object with the same keys):

``wave_id``
    Unique non-empty string naming the wave.
``cohort``
    Non-empty string identifying the (already anonymized) cohort.
``accepted_count``
    Non-bool integer ``>= 0``: submissions accepted during the wave.
``spend``
    Finite, non-bool number ``>= 0``: total spend of the wave, carried
    through exactly as given.
``p95_latency_ms``
    Finite, non-bool number ``>= 0``: p95 latency in milliseconds.
``pass_rate``
    Finite, non-bool number in ``[0, 1]``: fraction of submissions that
    passed.

Waves are exported in the order given. The pair of artifacts is:

* CSV text with a fixed header (see :data:`CSV_COLUMNS`): the six stable
  input columns followed by three wave-over-wave delta columns
  (``accepted_count_delta``, ``spend_delta``, ``p95_latency_ms_delta``),
  which compare each wave with the wave listed just before it and are empty
  for the first wave. Numbers are rendered with ``repr`` and left unescaped
  so negative deltas stay numeric; cells are quoted with
  :data:`csv.QUOTE_MINIMAL` and ``\n`` line endings. Any string cell (the
  free-text ``wave_id`` and ``cohort`` inputs) starting with a spreadsheet
  formula prefix (``=``, ``+``, ``-``, ``@``, tab or carriage return) has a
  single apostrophe prepended.
* JSON text: canonical (sorted keys, two-space indent, trailing newline)
  holding ``schema_version``, ``columns`` (the CSV header), and ``waves``.

Identical waves always yield byte-identical CSV and JSON output.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "BASE_COLUMNS",
    "CSV_COLUMNS",
    "DELTA_COLUMNS",
    "SCHEMA_VERSION",
    "BenchmarkWave",
    "export_multi_wave_benchmarks",
    "format_cell",
    "neutralize_spreadsheet_cell",
    "render_multi_wave_benchmarks_csv",
    "render_multi_wave_benchmarks_json",
]

SCHEMA_VERSION = "multi_wave_benchmark_exporter.v1"

BASE_COLUMNS: tuple[str, ...] = (
    "wave_id",
    "cohort",
    "accepted_count",
    "spend",
    "p95_latency_ms",
    "pass_rate",
)
DELTA_COLUMNS: tuple[str, ...] = (
    "accepted_count_delta",
    "spend_delta",
    "p95_latency_ms_delta",
)
CSV_COLUMNS: tuple[str, ...] = BASE_COLUMNS + DELTA_COLUMNS

_FIELDS = BASE_COLUMNS
_PROTECTED_STRING_FIELDS = frozenset(("wave_id", "cohort"))

# Deliberately narrow: only plain decimal / scientific number text is turned
# back into a number, so "1_000", " 1", "nan" or "inf" stay invalid.
_NUMBER_TEXT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_INT_TEXT = re.compile(r"[+-]?\d+")

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_ESCAPE = "'"


def _coerce_int(value: Any, field_name: str) -> int:
    """Accept a non-bool int or int text (such as a JSON string id); never floats."""
    if isinstance(value, str) and value == value.strip() and _INT_TEXT.fullmatch(value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    return value


def _coerce_number(value: Any, field_name: str) -> int | float:
    """Accept a finite non-bool number or plain number text; keep ints exact."""
    if isinstance(value, str) and value == value.strip() and _NUMBER_TEXT.fullmatch(value):
        value = int(value) if _INT_TEXT.fullmatch(value) else float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return value


def _normalize_fields(
    wave_id: Any,
    cohort: Any,
    accepted_count: Any,
    spend: Any,
    p95_latency_ms: Any,
    pass_rate: Any,
) -> tuple[str, str, int, int | float, int | float, int | float]:
    """Validate and normalise the six wave fields; raises :class:`ValueError`."""
    for name, value in (("wave_id", wave_id), ("cohort", cohort)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    accepted = _coerce_int(accepted_count, "accepted_count")
    if accepted < 0:
        raise ValueError(f"accepted_count must be >= 0, got {accepted_count!r}")
    spend_value = _coerce_number(spend, "spend")
    if spend_value < 0:
        raise ValueError(f"spend must be >= 0, got {spend!r}")
    p95 = _coerce_number(p95_latency_ms, "p95_latency_ms")
    if p95 < 0:
        raise ValueError(f"p95_latency_ms must be >= 0, got {p95_latency_ms!r}")
    rate = _coerce_number(pass_rate, "pass_rate")
    if not 0 <= rate <= 1:
        raise ValueError(f"pass_rate must be between 0 and 1, got {pass_rate!r}")
    return wave_id, cohort, accepted, spend_value, p95, rate


@dataclass(frozen=True)
class BenchmarkWave:
    """One benchmark wave; see the module docstring for field semantics.

    Values are validated and normalised on construction: integer fields keep
    an ``int`` (integer text such as ``"3"`` is accepted), numeric fields
    become a finite ``int`` or ``float`` (integer text becomes ``int``,
    decimal/exponent text becomes ``float``). Invalid values raise
    :class:`ValueError`.
    """

    wave_id: str
    cohort: str
    accepted_count: int
    spend: float
    p95_latency_ms: float
    pass_rate: float

    def __post_init__(self) -> None:
        wave_id, cohort, accepted, spend, p95, rate = _normalize_fields(
            self.wave_id,
            self.cohort,
            self.accepted_count,
            self.spend,
            self.p95_latency_ms,
            self.pass_rate,
        )
        object.__setattr__(self, "wave_id", wave_id)
        object.__setattr__(self, "cohort", cohort)
        object.__setattr__(self, "accepted_count", accepted)
        object.__setattr__(self, "spend", spend)
        object.__setattr__(self, "p95_latency_ms", p95)
        object.__setattr__(self, "pass_rate", rate)


@dataclass(frozen=True)
class _ExportRow:
    """One validated wave plus the wave-over-wave deltas to its predecessor."""

    wave: BenchmarkWave
    accepted_count_delta: int | None
    spend_delta: int | float | None
    p95_latency_ms_delta: int | float | None

    def table(self) -> dict[str, Any]:
        """Flat, CSV-column-keyed mapping (deltas are ``None`` for wave one)."""
        return {
            "wave_id": self.wave.wave_id,
            "cohort": self.wave.cohort,
            "accepted_count": self.wave.accepted_count,
            "spend": self.wave.spend,
            "p95_latency_ms": self.wave.p95_latency_ms,
            "pass_rate": self.wave.pass_rate,
            "accepted_count_delta": self.accepted_count_delta,
            "spend_delta": self.spend_delta,
            "p95_latency_ms_delta": self.p95_latency_ms_delta,
        }


def _delta(current: int | float, previous: int | float) -> int | float:
    """``current - previous`` without binary-float noise for plain decimals."""
    if isinstance(current, int) and isinstance(previous, int):
        return current - previous
    return float(format(float(current) - float(previous), ".12g"))


def _parse_wave(wave: Any, index: int) -> BenchmarkWave:
    if isinstance(wave, BenchmarkWave):
        return wave
    if dataclasses.is_dataclass(wave) and not isinstance(wave, type):
        source: Mapping[str, Any] = {f.name: getattr(wave, f.name) for f in dataclasses.fields(wave)}
    elif isinstance(wave, Mapping):
        source = wave
    else:
        raise TypeError(f"waves[{index}]: expected a BenchmarkWave, mapping or dataclass, got {type(wave).__name__}")

    missing = [name for name in _FIELDS if name not in source]
    if missing:
        names = ", ".join(repr(name) for name in missing)
        raise ValueError(f"waves[{index}]: missing required field(s) {names}")
    try:
        fields = _normalize_fields(*(source[name] for name in _FIELDS))
    except ValueError as exc:
        raise ValueError(f"waves[{index}]: {exc}") from None
    return BenchmarkWave(*fields)


def _export_rows(waves: Iterable[Any]) -> list[_ExportRow]:
    if isinstance(waves, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"waves must be an iterable of benchmark waves, got {type(waves).__name__}")
    try:
        iterator = iter(waves)
    except TypeError:
        raise TypeError(f"waves must be an iterable of benchmark waves, got {type(waves).__name__}") from None

    rows: list[_ExportRow] = []
    seen_ids: set[str] = set()
    previous: BenchmarkWave | None = None
    for index, raw in enumerate(iterator):
        wave = _parse_wave(raw, index)
        if wave.wave_id in seen_ids:
            raise ValueError(f"waves[{index}]: duplicate wave_id {wave.wave_id!r}")
        seen_ids.add(wave.wave_id)
        if previous is None:
            deltas: tuple[int | None, int | float | None, int | float | None] = (None, None, None)
        else:
            deltas = (
                wave.accepted_count - previous.accepted_count,
                _delta(wave.spend, previous.spend),
                _delta(wave.p95_latency_ms, previous.p95_latency_ms),
            )
        rows.append(_ExportRow(wave, deltas[0], deltas[1], deltas[2]))
        previous = wave
    return rows


def neutralize_spreadsheet_cell(text: str) -> str:
    """Prefix ``text`` with an apostrophe when a spreadsheet could treat it as a formula."""
    if text.startswith(_FORMULA_PREFIXES):
        return _ESCAPE + text
    return text


def format_cell(value: Any, *, protect_strings: bool = True) -> str:
    """Render one cell value as text for the CSV artifact.

    ``None`` becomes an empty cell; ``bool`` becomes ``true``/``false``;
    ``int``/``float`` use :func:`repr` and are never escaped, so numeric
    deltas keep their sign and stay machine-readable numbers; anything else
    uses ``str`` and is neutralized with :func:`neutralize_spreadsheet_cell`
    when ``protect_strings`` is true.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    return neutralize_spreadsheet_cell(text) if protect_strings else text


def render_multi_wave_benchmarks_csv(waves: Iterable[Any]) -> str:
    """Render the waves as CSV text (header always present, ``\\n`` line endings).

    Accepts :class:`BenchmarkWave` instances or mappings / dataclasses with the
    same fields; integer/float numbers and plain number text are accepted for
    numeric fields. Raises :class:`TypeError` for a non-iterable or an
    unsupported wave and :class:`ValueError` for missing or invalid field
    values, duplicate ``wave_id`` or non-finite numbers.
    """
    return _render_csv(_export_rows(waves))


def _render_csv(rows: list[_ExportRow]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow([neutralize_spreadsheet_cell(name) for name in CSV_COLUMNS])
    for row in rows:
        table = row.table()
        writer.writerow(
            [
                format_cell(table[name], protect_strings=name in _PROTECTED_STRING_FIELDS)
                for name in CSV_COLUMNS
            ]
        )
    return buffer.getvalue()


def render_multi_wave_benchmarks_json(waves: Iterable[Any]) -> str:
    """Render the waves as canonical JSON text (sorted keys, two-space indent).

    The document holds ``schema_version``, ``columns`` (the CSV header order)
    and ``waves``: a list of flat objects keyed by :data:`CSV_COLUMNS` in
    input order. Values are JSON-native (no spreadsheet escaping), and
    ``None`` marks the absent deltas of the first wave. Accepts the same
    inputs and raises the same errors as
    :func:`render_multi_wave_benchmarks_csv`.
    """
    return _render_json(_export_rows(waves))


def _render_json(rows: list[_ExportRow]) -> str:
    document = {
        "schema_version": SCHEMA_VERSION,
        "columns": list(CSV_COLUMNS),
        "waves": [row.table() for row in rows],
    }
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def export_multi_wave_benchmarks(
    waves: Iterable[Any], output_dir: str | Path | None = None
) -> tuple[str, str]:
    """Export ``waves`` as a deterministic CSV/JSON pair and return both texts.

    Returns ``(csv_text, json_text)``. ``waves`` may be any iterable, including
    a single-use generator; it is consumed once to build both artifacts. When
    ``output_dir`` is given, the texts are also written as UTF-8 files
    ``multi_wave_benchmarks.csv`` and ``multi_wave_benchmarks.json`` inside it
    (the directory is created if needed, existing files are replaced); both
    files are encoded before anything is written, so invalid input leaves the
    directory untouched.
    """
    if output_dir is not None and not isinstance(output_dir, (str, Path)):
        raise TypeError(f"output_dir must be a path or None, got {type(output_dir).__name__}")
    rows = _export_rows(waves)
    csv_text = _render_csv(rows)
    json_text = _render_json(rows)
    if output_dir is None:
        return csv_text, json_text
    target = Path(output_dir)
    csv_bytes = csv_text.encode("utf-8")
    json_bytes = json_text.encode("utf-8")
    target.mkdir(parents=True, exist_ok=True)
    (target / "multi_wave_benchmarks.csv").write_bytes(csv_bytes)
    (target / "multi_wave_benchmarks.json").write_bytes(json_bytes)
    return csv_text, json_text
