"""Deterministic JSON + self-contained HTML scorecard of wave metrics (stdlib only).

Each wave is one :class:`WaveScorecardRow` or a mapping / attribute-bearing
object supplying the same fields:

``wave_id``
    Non-empty string naming the wave; must be unique within one scorecard.
``accepted``
    Non-bool integer ``>= 0``: submissions accepted during the wave.
``spend``
    Finite, non-bool number ``>= 0``: total spend of the wave.
``p95_wall_time_s``
    Finite, non-bool number ``>= 0``: p95 wall time in seconds.
``pass_rate``
    Finite, non-bool number in ``[0, 1]``: fraction of submissions that
    passed.

``accepted_count`` and ``p95_latency_ms`` are accepted as aliases for
``accepted`` and ``p95_wall_time_s``, so
:class:`~subnet_replay.multi_wave_benchmark_exporter.BenchmarkWave` instances
can be scored directly and
:class:`~subnet_replay.markdown_scorecard_exporter.ScorecardRow` instances fit
as they are.

:func:`build_scorecard_model` validates the rows once and returns a frozen
:class:`ScorecardModel` holding them in input order. The model derives the
totals: ``wave_count``, ``accepted_total`` (sum of ``accepted``),
``spend_total`` (exact ``math.fsum``), ``worst_p95_wall_time_s`` (the maximum
wave p95, since percentiles cannot be summed) and ``mean_pass_rate`` (the
unweighted mean of the wave pass rates). The last two are ``None`` when there
are no waves.

:func:`buildHtmlJsonScorecard` renders that single model as both artifacts, so
the two outputs always agree on every count:

* JSON text (:meth:`ScorecardModel.to_json`): canonical :func:`json.dumps`
  with sorted keys, two-space indent and a trailing newline. It holds
  ``schema_version``, ``title``, ``columns``, ``wave_count``,
  ``accepted_total``, ``spend_total``, ``worst_p95_wall_time_s``,
  ``mean_pass_rate`` and ``rows``.
* Self-contained HTML (:func:`render_scorecard_html`): one static page with an
  inline ``<style>`` block, a Content-Security-Policy forbidding every
  external resource, no JavaScript, KPI cards and one table row per wave.
  Every untrusted string (the title and each ``wave_id``) passes through
  :func:`html.escape`.

Identical inputs always yield byte-identical JSON and HTML.
"""
from __future__ import annotations

import html
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "COLUMNS",
    "DEFAULT_TITLE",
    "SCHEMA_VERSION",
    "ScorecardArtifacts",
    "ScorecardModel",
    "WaveScorecardRow",
    "buildHtmlJsonScorecard",
    "build_scorecard_model",
    "render_scorecard_html",
]

SCHEMA_VERSION = "html_json_scorecard_builder.v1"
DEFAULT_TITLE = "Wave scorecard"

COLUMNS: tuple[str, ...] = (
    "wave_id",
    "accepted",
    "spend",
    "p95_wall_time_s",
    "pass_rate",
)

# Canonical field name followed by the alternative names accepted for it.
_ROW_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wave_id", ("wave_id",)),
    ("accepted", ("accepted", "accepted_count")),
    ("spend", ("spend",)),
    ("p95_wall_time_s", ("p95_wall_time_s", "p95_latency_ms")),
    ("pass_rate", ("pass_rate",)),
)

# Values that are never a wave row even though they are iterable containers.
_NOT_A_ROW = (str, bytes, bytearray, bool, int, float, complex, list, tuple, set, frozenset, type, type(None))

_MISSING = object()
_CSP = "default-src 'none'; style-src 'unsafe-inline'"
_NOT_AVAILABLE = "n/a"

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2933;background:#fff}
h1{margin:0 0 1rem}
.kpis{display:flex;flex-wrap:wrap;gap:1rem;margin:0 0 1.5rem}
.kpi{border:1px solid #cbd2d9;border-radius:6px;padding:.75rem 1rem;min-width:8rem}
.kpi .label{display:block;font-size:.8rem;color:#52606d}
.kpi .value{display:block;font-size:1.4rem;font-weight:600}
table.scorecard{border-collapse:collapse;width:100%}
table.scorecard th,table.scorecard td{padding:.25rem .5rem;text-align:left;border-bottom:1px solid #e4e7eb}
table.scorecard .num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
table.scorecard tfoot th,table.scorecard tfoot td{font-weight:600;border-top:2px solid #cbd2d9}
.empty{color:#52606d;font-style:italic}"""


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    # Adding 0.0 folds -0.0 into 0.0 so it never renders as "-0.00".
    return float(value) + 0.0


@dataclass(frozen=True)
class WaveScorecardRow:
    """Metrics for one wave; see the module docstring for field semantics.

    Values are validated on construction and numeric fields other than
    ``accepted`` are stored as ``float``. Invalid values raise
    :class:`ValueError`.
    """

    wave_id: str
    accepted: int
    spend: float
    p95_wall_time_s: float
    pass_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.wave_id, str) or not self.wave_id.strip():
            raise ValueError(f"wave_id must be a non-empty str, got {self.wave_id!r}")
        if isinstance(self.accepted, bool) or not isinstance(self.accepted, int):
            raise ValueError(f"accepted must be an integer, got {self.accepted!r}")
        if self.accepted < 0:
            raise ValueError(f"accepted must be >= 0, got {self.accepted!r}")
        spend = _number(self.spend, "spend")
        if spend < 0:
            raise ValueError(f"spend must be >= 0, got {self.spend!r}")
        p95 = _number(self.p95_wall_time_s, "p95_wall_time_s")
        if p95 < 0:
            raise ValueError(f"p95_wall_time_s must be >= 0, got {self.p95_wall_time_s!r}")
        pass_rate = _number(self.pass_rate, "pass_rate")
        if not 0 <= pass_rate <= 1:
            raise ValueError(f"pass_rate must be between 0 and 1, got {self.pass_rate!r}")
        object.__setattr__(self, "spend", spend)
        object.__setattr__(self, "p95_wall_time_s", p95)
        object.__setattr__(self, "pass_rate", pass_rate)

    def to_dict(self) -> dict[str, Any]:
        """Return the row as a JSON-native mapping keyed by :data:`COLUMNS`."""
        return {
            "wave_id": self.wave_id,
            "accepted": self.accepted,
            "spend": self.spend,
            "p95_wall_time_s": self.p95_wall_time_s,
            "pass_rate": self.pass_rate,
        }


def _lookup(source: Any, aliases: tuple[str, ...]) -> Any:
    if isinstance(source, Mapping):
        for alias in aliases:
            if alias in source:
                return source[alias]
        return _MISSING
    for alias in aliases:
        value = getattr(source, alias, _MISSING)
        if value is not _MISSING:
            return value
    return _MISSING


def _is_row_object(row: Any) -> bool:
    return (
        not isinstance(row, _NOT_A_ROW)
        and (hasattr(row, "__dict__") or hasattr(type(row), "wave_id"))
    )


def _coerce_row(row: Any, index: int) -> WaveScorecardRow:
    if isinstance(row, WaveScorecardRow):
        return row
    if not isinstance(row, Mapping) and not _is_row_object(row):
        raise TypeError(f"row {index}: expected a mapping or object, got {type(row).__name__}")
    values: dict[str, Any] = {}
    missing: list[str] = []
    for name, aliases in _ROW_FIELDS:
        value = _lookup(row, aliases)
        if value is _MISSING:
            missing.append(name)
        else:
            values[name] = value
    if missing:
        raise ValueError(f"row {index}: missing field(s) {', '.join(missing)}")
    try:
        return WaveScorecardRow(**values)
    except ValueError as exc:
        raise ValueError(f"row {index}: {exc}") from None


def _coerce_rows(rows: Any) -> tuple[WaveScorecardRow, ...]:
    if rows is None or isinstance(rows, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"rows must be an iterable of wave metric rows, got {type(rows).__name__}")
    try:
        iterator = iter(rows)
    except TypeError:
        raise TypeError(f"rows must be an iterable of wave metric rows, got {type(rows).__name__}") from None
    return tuple(_coerce_row(row, index) for index, row in enumerate(iterator))


@dataclass(frozen=True)
class ScorecardModel:
    """Validated waves of one scorecard plus the derived totals.

    Rows are normalised to :class:`WaveScorecardRow` in input order; the
    totals are properties of that single tuple, so the JSON and HTML views
    rendered from this model always report the same counts. Invalid titles or
    rows raise :class:`ValueError`, and duplicate ``wave_id`` values are
    rejected.
    """

    title: str
    rows: tuple[WaveScorecardRow, ...] | Iterable[Any]

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError(f"title must be a non-empty str, got {self.title!r}")
        rows = _coerce_rows(self.rows)
        seen: set[str] = set()
        for row in rows:
            if row.wave_id in seen:
                raise ValueError(f"duplicate wave_id {row.wave_id!r}")
            seen.add(row.wave_id)
        object.__setattr__(self, "rows", rows)

    @property
    def wave_count(self) -> int:
        return len(self.rows)  # type: ignore[arg-type]

    @property
    def accepted_total(self) -> int:
        return sum(row.accepted for row in self.rows)  # type: ignore[union-attr]

    @property
    def spend_total(self) -> float:
        return math.fsum(row.spend for row in self.rows) + 0.0  # type: ignore[union-attr]

    @property
    def worst_p95_wall_time_s(self) -> float | None:
        return max((row.p95_wall_time_s for row in self.rows), default=None)  # type: ignore[union-attr]

    @property
    def mean_pass_rate(self) -> float | None:
        rows = self.rows
        if not rows:
            return None
        return math.fsum(row.pass_rate for row in rows) / len(rows) + 0.0  # type: ignore[union-attr]

    def to_dict(self) -> dict[str, Any]:
        """Return the scorecard as a JSON-native mapping (fresh copy each call)."""
        return {
            "schema_version": SCHEMA_VERSION,
            "title": self.title,
            "columns": list(COLUMNS),
            "wave_count": self.wave_count,
            "accepted_total": self.accepted_total,
            "spend_total": self.spend_total,
            "worst_p95_wall_time_s": self.worst_p95_wall_time_s,
            "mean_pass_rate": self.mean_pass_rate,
            "rows": [row.to_dict() for row in self.rows],  # type: ignore[union-attr]
        }

    def to_json(self) -> str:
        """Return canonical JSON text (sorted keys, two-space indent, trailing newline)."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    def render_html(self) -> str:
        """Return the self-contained HTML page for this scorecard."""
        return render_scorecard_html(self)

    def to_html(self) -> str:
        """Alias of :meth:`render_html`."""
        return render_scorecard_html(self)


@dataclass(frozen=True)
class ScorecardArtifacts:
    """The model and its two rendered views, as returned by :func:`buildHtmlJsonScorecard`.

    Iterating yields ``(html, json)`` so ``html_text, json_text =
    buildHtmlJsonScorecard(rows, title)`` works; the same texts are also
    available as the ``html`` and ``json`` attributes.
    """

    model: ScorecardModel
    html: str
    json: str

    def __iter__(self) -> Iterator[str]:
        yield self.html
        yield self.json

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return (self.html, self.json)[key]
        if key == "html":
            return self.html
        if key == "json":
            return self.json
        if key == "model":
            return self.model
        raise KeyError(key)

    def __len__(self) -> int:
        return 2

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ScorecardArtifacts):
            return (self.model, self.html, self.json) == (other.model, other.html, other.json)
        if isinstance(other, tuple):
            return other == (self.html, self.json)
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def to_html(self) -> str:
        """Alias of the ``html`` attribute."""
        return self.html

    def to_json(self) -> str:
        """Alias of the ``json`` attribute."""
        return self.json


def build_scorecard_model(rows: Iterable[Any], title: str = DEFAULT_TITLE) -> ScorecardModel:
    """Validate ``rows`` and return the frozen :class:`ScorecardModel` for them.

    Raises :class:`TypeError` for a non-iterable, a string, a mapping or a row
    that is neither a mapping nor an object, and :class:`ValueError` for an
    empty title, missing or invalid field values, or duplicate ``wave_id``
    values.
    """
    return ScorecardModel(title=title, rows=rows)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _kpi_section(model: ScorecardModel) -> list[str]:
    worst = model.worst_p95_wall_time_s
    mean_rate = model.mean_pass_rate
    kpis = [
        ("Waves", str(model.wave_count)),
        ("Accepted", str(model.accepted_total)),
        ("Total spend", f"${model.spend_total:.2f}"),
        ("Worst p95 wall time", _NOT_AVAILABLE if worst is None else f"{worst:.2f} s"),
        ("Mean pass rate", _NOT_AVAILABLE if mean_rate is None else f"{mean_rate * 100:.1f}%"),
    ]
    cards = [
        f'<div class="kpi"><span class="label">{label}</span><span class="value">{value}</span></div>'
        for label, value in kpis
    ]
    return ['<section class="kpis">', *cards, "</section>"]


def _table_section(model: ScorecardModel) -> list[str]:
    rows = model.rows
    if not rows:
        return ['<p class="empty">No waves recorded.</p>']
    lines = [
        '<table class="scorecard">',
        "<thead><tr><th>Wave</th><th class=\"num\">Accepted</th><th class=\"num\">Spend</th>"
        "<th class=\"num\">p95 wall time (s)</th><th class=\"num\">Pass rate</th></tr></thead>",
        "<tbody>",
    ]
    for row in rows:
        lines.append(
            "<tr>"
            f"<td>{_esc(row.wave_id)}</td>"
            f'<td class="num">{row.accepted}</td>'
            f'<td class="num">{row.spend:.2f}</td>'
            f'<td class="num">{row.p95_wall_time_s:.2f}</td>'
            f'<td class="num">{row.pass_rate * 100:.1f}%</td>'
            "</tr>"
        )
    worst = model.worst_p95_wall_time_s
    mean_rate = model.mean_pass_rate
    assert worst is not None and mean_rate is not None
    lines += [
        "</tbody>",
        "<tfoot><tr>"
        "<th>Total</th>"
        f'<td class="num">{model.accepted_total}</td>'
        f'<td class="num">{model.spend_total:.2f}</td>'
        f'<td class="num">{worst:.2f}</td>'
        f'<td class="num">{mean_rate * 100:.1f}%</td>'
        "</tr></tfoot>",
        "</table>",
    ]
    return lines


def render_scorecard_html(model: ScorecardModel) -> str:
    """Render ``model`` as a self-contained HTML page ending with a newline.

    Raises :class:`TypeError` when ``model`` is not a :class:`ScorecardModel`.
    """
    if not isinstance(model, ScorecardModel):
        raise TypeError(f"model must be a ScorecardModel, got {type(model).__name__}")
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_CSP}">',
        f"<title>{_esc(model.title)}</title>",
        f"<style>\n{_STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{_esc(model.title)}</h1>",
        *_kpi_section(model),
        *_table_section(model),
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def buildHtmlJsonScorecard(rows: Iterable[Any], title: str = DEFAULT_TITLE) -> ScorecardArtifacts:
    """Build the scorecard for ``rows`` headed by ``title`` as HTML and JSON.

    Returns :class:`ScorecardArtifacts` whose ``html`` and ``json`` texts are
    rendered from the same :class:`ScorecardModel`, so they report identical
    counts. Accepts the same inputs and raises the same errors as
    :func:`build_scorecard_model`.
    """
    model = build_scorecard_model(rows, title)
    return ScorecardArtifacts(model=model, html=model.render_html(), json=model.to_json())
