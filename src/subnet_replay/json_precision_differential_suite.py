"""Differential checks of JSON scalar extraction precision across engines.

Each :class:`PrecisionCase` names one JSON scalar literal and its declared
kind:

``int64``
    An integer literal within ``[-2 ** 63, 2 ** 63 - 1]``.
``real``
    A real literal with a fraction and/or exponent (``"6.02214076e23"``)
    whose value is finite as an IEEE 754 binary64 double.
``boolean``
    ``"true"`` or ``"false"``.
``null``
    ``"null"``.

Every engine reports, per case id, the JSON text it emitted for the
extracted scalar. Reported text is parsed strictly (``NaN`` and
``Infinity`` are rejected) with exact integers and exact decimals, then
classified against the case literal:

``match``
    Same value. Integers must be exactly equal; reals match when both round
    to the same binary64 double, so ``1E2``, ``100`` and ``1.0e+2`` agree.
``precision_loss``
    Numeric but not a match, while still within binary64 rounding: an
    ``int64`` whose double equals the reported double (for example
    ``9007199254740993`` reported as ``9007199254740992``), or a ``real``
    within ``max_ulps`` units in the last place.
``value_mismatch``
    Same kind, different value.
``kind_mismatch``
    A different kind of scalar or container (``1`` for ``true``, ``"null"``
    for ``null``, a quoted number, ...).
``invalid``
    Text that is not a single strict JSON value.
``missing``
    The engine reported nothing for the case.

Results are deterministic: outcomes follow case order and verdicts follow
engine names sorted. :func:`render_summary` produces a Graded plain-text
summary signed by The Ormas team and labelled with where the engine outputs
were captured (``"public repo"`` or ``"private repo"``).

Raises :class:`TypeError` for malformed arguments and :class:`ValueError`
for invalid case literals, duplicate case ids or unknown case ids.
"""
from __future__ import annotations

import dataclasses
import json
import math
import struct
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

__all__ = [
    "INT64_MAX",
    "INT64_MIN",
    "KINDS",
    "ORIGINS",
    "STATUSES",
    "CaseOutcome",
    "DifferentialReport",
    "EngineVerdict",
    "PrecisionCase",
    "compare_engines",
    "render_summary",
    "ulp_distance",
]

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1

KINDS = ("int64", "real", "boolean", "null")
STATUSES = (
    "match",
    "precision_loss",
    "value_mismatch",
    "kind_mismatch",
    "invalid",
    "missing",
)
ORIGINS = ("public repo", "private repo")

_SIGNATURE = "-- The Ormas team"


@dataclasses.dataclass(frozen=True)
class PrecisionCase:
    """One JSON scalar literal whose extraction is compared across engines."""

    case_id: str
    kind: str
    literal: str

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id:
            raise TypeError("case_id must be a non-empty str")
        if not isinstance(self.kind, str):
            raise TypeError("kind must be a str")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not isinstance(self.literal, str):
            raise TypeError("literal must be a str")
        try:
            value = _parse_scalar(self.literal)
        except ValueError as exc:
            raise ValueError(f"case {self.case_id!r}: {exc}") from None
        if _kind_of(value) != self.kind:
            raise ValueError(
                f"case {self.case_id!r}: literal {self.literal!r} is not a {self.kind}"
            )
        if self.kind == "int64" and not INT64_MIN <= value <= INT64_MAX:
            raise ValueError(f"case {self.case_id!r}: literal is outside the int64 range")
        if self.kind == "real" and not math.isfinite(float(value)):
            raise ValueError(f"case {self.case_id!r}: literal overflows binary64")


@dataclasses.dataclass(frozen=True)
class EngineVerdict:
    """How one engine's reported text compares with the case literal."""

    engine: str
    status: str
    reported: str | None


@dataclasses.dataclass(frozen=True)
class CaseOutcome:
    """All engine verdicts for one case, in engine-name order."""

    case: PrecisionCase
    verdicts: tuple[EngineVerdict, ...]

    @property
    def consistent(self) -> bool:
        """True when every engine matched the case literal."""
        return all(verdict.status == "match" for verdict in self.verdicts)


@dataclasses.dataclass(frozen=True)
class DifferentialReport:
    """Outcome of :func:`compare_engines`."""

    engines: tuple[str, ...]
    outcomes: tuple[CaseOutcome, ...]
    max_ulps: int

    @property
    def divergent_case_ids(self) -> tuple[str, ...]:
        """Ids of cases where at least one engine did not match, in case order."""
        return tuple(o.case.case_id for o in self.outcomes if not o.consistent)

    @property
    def passed(self) -> bool:
        """True when every engine matched every case."""
        return not self.divergent_case_ids

    def status_counts(self) -> dict[str, dict[str, int]]:
        """Per-engine counts of every status in :data:`STATUSES` order."""
        counts = {engine: dict.fromkeys(STATUSES, 0) for engine in self.engines}
        for outcome in self.outcomes:
            for verdict in outcome.verdicts:
                counts[verdict.engine][verdict.status] += 1
        return counts


def ulp_distance(a: float, b: float) -> int:
    """Number of binary64 values between finite ``a`` and ``b`` (``0`` if equal)."""
    for value in (a, b):
        if isinstance(value, bool) or not isinstance(value, float):
            raise TypeError("ulp_distance expects float arguments")
        if not math.isfinite(value):
            raise ValueError("ulp_distance expects finite floats")
    return abs(_ordered_bits(a) - _ordered_bits(b))


def compare_engines(
    cases: Sequence[PrecisionCase],
    engine_outputs: Mapping[str, Mapping[str, str]],
    *,
    max_ulps: int = 0,
) -> DifferentialReport:
    """Classify every engine's reported text for every case.

    ``engine_outputs`` maps engine name to a mapping of case id to the JSON
    text that engine emitted. ``max_ulps`` widens ``real`` comparisons:
    reported reals within that many binary64 steps count as
    ``precision_loss`` rather than ``value_mismatch``.
    """
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
        raise TypeError("cases must be a sequence of PrecisionCase")
    if isinstance(max_ulps, bool) or not isinstance(max_ulps, int):
        raise TypeError("max_ulps must be an int")
    if max_ulps < 0:
        raise ValueError("max_ulps must be non-negative")
    case_ids: set[str] = set()
    for case in cases:
        if not isinstance(case, PrecisionCase):
            raise TypeError("cases must contain only PrecisionCase items")
        if case.case_id in case_ids:
            raise ValueError(f"duplicate case_id {case.case_id!r}")
        case_ids.add(case.case_id)

    if not isinstance(engine_outputs, Mapping):
        raise TypeError("engine_outputs must be a mapping")
    if not engine_outputs:
        raise ValueError("engine_outputs must name at least one engine")
    for engine, outputs in engine_outputs.items():
        if not isinstance(engine, str) or not engine:
            raise TypeError("engine names must be non-empty str")
        if not isinstance(outputs, Mapping):
            raise TypeError(f"outputs of engine {engine!r} must be a mapping")
        for case_id, reported in outputs.items():
            if case_id not in case_ids:
                raise ValueError(f"engine {engine!r} reports unknown case {case_id!r}")
            if not isinstance(reported, str):
                raise TypeError(
                    f"engine {engine!r} output for case {case_id!r} must be a str"
                )

    engines = tuple(sorted(engine_outputs))
    outcomes = tuple(
        CaseOutcome(
            case=case,
            verdicts=tuple(
                _verdict(case, engine, engine_outputs[engine].get(case.case_id), max_ulps)
                for engine in engines
            ),
        )
        for case in cases
    )
    return DifferentialReport(engines=engines, outcomes=outcomes, max_ulps=max_ulps)


def render_summary(report: DifferentialReport, *, origin: str = "public repo") -> str:
    """Render a Graded plain-text summary of ``report``.

    ``origin`` states where the engine outputs were captured and must be one
    of :data:`ORIGINS`.
    """
    if not isinstance(report, DifferentialReport):
        raise TypeError("report must be a DifferentialReport")
    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}")
    divergent = report.divergent_case_ids
    lines = [
        "Graded JSON scalar-precision differential",
        f"Engine outputs captured in the {origin}.",
        f"Cases: {len(report.outcomes)}; engines: {len(report.engines)}; "
        f"divergent cases: {len(divergent)}; max_ulps: {report.max_ulps}",
        f"Verdict: {'PASS' if report.passed else 'FAIL'}",
        "",
    ]
    for engine, counts in report.status_counts().items():
        detail = ", ".join(f"{status}={count}" for status, count in counts.items())
        lines.append(f"- {engine}: {detail}")
    for outcome in report.outcomes:
        if outcome.consistent:
            continue
        case = outcome.case
        lines.append(f"* {case.case_id} [{case.kind}] {case.literal}")
        for verdict in outcome.verdicts:
            if verdict.status != "match":
                lines.append(
                    f"    {verdict.engine}: {verdict.status} (reported {verdict.reported!r})"
                )
    lines.extend(["", _SIGNATURE])
    return "\n".join(lines) + "\n"


def _verdict(
    case: PrecisionCase, engine: str, reported: str | None, max_ulps: int
) -> EngineVerdict:
    if reported is None:
        return EngineVerdict(engine, "missing", None)
    try:
        observed = _parse_scalar(reported)
    except ValueError:
        return EngineVerdict(engine, "invalid", reported)
    return EngineVerdict(engine, _classify(case, observed, max_ulps), reported)


def _classify(case: PrecisionCase, observed: Any, max_ulps: int) -> str:
    expected = _parse_scalar(case.literal)
    observed_kind = _kind_of(observed)
    if case.kind in ("boolean", "null"):
        if observed_kind != case.kind:
            return "kind_mismatch"
        return "match" if observed is expected else "value_mismatch"
    if observed_kind not in ("int64", "real"):
        return "kind_mismatch"
    expected_double = _to_double(expected)
    observed_double = _to_double(observed)
    if case.kind == "int64":
        if Decimal(observed) == Decimal(expected):
            return "match"
        if observed_double == expected_double:
            return "precision_loss"
        return "value_mismatch"
    if observed_double == expected_double:
        return "match"
    if (
        max_ulps
        and math.isfinite(observed_double)
        and ulp_distance(observed_double, expected_double) <= max_ulps
    ):
        return "precision_loss"
    return "value_mismatch"


def _parse_scalar(text: str) -> Any:
    """Parse strict JSON keeping exact integers and exact decimals."""
    try:
        return json.loads(text, parse_float=Decimal, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"not strict JSON: {text!r}") from exc


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def _kind_of(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "int64"
    if isinstance(value, Decimal):
        return "real"
    return "other"


def _to_double(value: int | Decimal) -> float:
    # Decimal rounds correctly and saturates to +/-inf instead of raising.
    return float(Decimal(value))


def _ordered_bits(value: float) -> int:
    bits = struct.unpack("<q", struct.pack("<d", value))[0]
    return bits if bits >= 0 else -(bits & 0x7FFFFFFFFFFFFFFF)
