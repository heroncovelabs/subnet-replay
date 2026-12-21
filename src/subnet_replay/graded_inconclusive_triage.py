"""Triage Graded inconclusive verdicts into artifact, platform and verifier causes (pure stdlib).

A Graded verdict record is a mapping or an object with matching attributes.
It must carry a non-empty ``project`` (the public repo or private repo the job
ran against) and a ``verdict`` string. Only verdicts equal to
``"inconclusive"`` (case-insensitive) are triaged; every other verdict counts
towards per-project totals only.

Classification tries the following signals in order and stops at the first
match:

1. ``cause`` naming a canonical cause (confidence ``high``).
2. Structured fields (confidence ``high``), checked in :data:`CAUSES` order:

   ``platform``
       ``timed_out`` is true, ``exit_code`` is 124 or 137, or
       ``status_code`` is 429, 500, 502, 503 or 504.
   ``artifact``
       ``artifact_missing`` is true, non-empty ``artifact_errors``, or
       ``artifact_bytes`` is 0.
   ``verifier``
       ``verifier_crashed`` is true, non-empty ``verifier_errors``, or a
       non-zero integer ``verifier_exit_code``.

3. Keyword markers in the ``reason`` and ``detail`` text (case-insensitive,
   confidence ``medium``), in the same order.
4. Otherwise ``unattributed`` with confidence ``low``.

Platform comes first because an outage usually also leaves a missing artifact
and a failing verifier behind; artifact comes before verifier because a
broken deliverable commonly makes the verifier error out. A record showing
several signals is therefore always triaged the same way.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CAUSES",
    "CONFIDENCE_LEVELS",
    "INCONCLUSIVE",
    "SIGNATURE",
    "TriageResult",
    "classify_inconclusive",
    "render_triage_markdown",
    "summarize_inconclusive_triage",
]

PLATFORM = "platform"
ARTIFACT = "artifact"
VERIFIER = "verifier"
UNATTRIBUTED = "unattributed"

ATTRIBUTED_CAUSES = (PLATFORM, ARTIFACT, VERIFIER)
CAUSES = (*ATTRIBUTED_CAUSES, UNATTRIBUTED)
CONFIDENCE_LEVELS = ("high", "medium", "low")

INCONCLUSIVE = "inconclusive"
SIGNATURE = "The Ormas team"
TEXT_FIELDS = ("reason", "detail")
PLATFORM_EXIT_CODES = frozenset({124, 137})
PLATFORM_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

KEYWORDS = {
    PLATFORM: (
        "timed out",
        "timeout",
        "out of memory",
        "connection reset",
        "service unavailable",
        "sandbox unavailable",
        "rate limit",
    ),
    ARTIFACT: (
        "artifact missing",
        "missing artifact",
        "no artifact",
        "empty artifact",
        "corrupt artifact",
        "artifact corrupt",
        "malformed artifact",
    ),
    VERIFIER: (
        "verifier crashed",
        "verifier error",
        "verifier failed",
        "checker crashed",
        "no tests collected",
        "acceptance check errored",
    ),
}


@dataclass(frozen=True)
class TriageResult:
    """The cause of one Graded inconclusive verdict and why it was chosen."""

    project: str
    cause: str
    confidence: str
    evidence: str


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _int_field(record: Any, name: str) -> int | None:
    value = _field(record, name)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _non_empty(record: Any, name: str) -> bool:
    value = _field(record, name)
    return isinstance(value, (list, tuple, set, frozenset)) and len(value) > 0


def _project(record: Any) -> str:
    if record is None:
        raise TypeError("record must be a mapping or an object, got None")
    project = _field(record, "project")
    if not isinstance(project, str) or not project.strip():
        raise ValueError(f"record project must be a non-empty string, got {project!r}")
    return project.strip()


def _is_inconclusive(record: Any) -> bool:
    verdict = _field(record, "verdict")
    if not isinstance(verdict, str) or not verdict.strip():
        raise ValueError(f"record verdict must be a non-empty string, got {verdict!r}")
    return verdict.strip().lower() == INCONCLUSIVE


def _structured_evidence(record: Any, cause: str) -> str | None:
    if cause == PLATFORM:
        if _field(record, "timed_out") is True:
            return "timed_out"
        exit_code = _int_field(record, "exit_code")
        if exit_code in PLATFORM_EXIT_CODES:
            return f"exit_code={exit_code}"
        status_code = _int_field(record, "status_code")
        if status_code in PLATFORM_STATUS_CODES:
            return f"status_code={status_code}"
    if cause == ARTIFACT:
        if _field(record, "artifact_missing") is True:
            return "artifact_missing"
        if _non_empty(record, "artifact_errors"):
            return "artifact_errors"
        if _int_field(record, "artifact_bytes") == 0:
            return "artifact_bytes=0"
    if cause == VERIFIER:
        if _field(record, "verifier_crashed") is True:
            return "verifier_crashed"
        if _non_empty(record, "verifier_errors"):
            return "verifier_errors"
        verifier_exit = _int_field(record, "verifier_exit_code")
        if verifier_exit is not None and verifier_exit != 0:
            return f"verifier_exit_code={verifier_exit}"
    return None


def _record_text(record: Any) -> str:
    parts = [value for value in (_field(record, name) for name in TEXT_FIELDS) if isinstance(value, str)]
    return " ".join(parts).lower()


def classify_inconclusive(record: Any) -> TriageResult:
    """Return the :class:`TriageResult` of one Graded inconclusive ``record``.

    Raises :class:`TypeError` when ``record`` is ``None`` and
    :class:`ValueError` when the project or verdict is missing or blank, the
    verdict is not inconclusive, or ``cause`` names a value outside
    :data:`CAUSES`.
    """
    project = _project(record)
    if not _is_inconclusive(record):
        raise ValueError("record verdict is not inconclusive; only inconclusive verdicts can be triaged")

    explicit = _field(record, "cause")
    if explicit is not None:
        if explicit not in CAUSES:
            raise ValueError(f"unknown cause {explicit!r}; expected one of {CAUSES}")
        return TriageResult(project, explicit, "high", "cause")

    for cause in ATTRIBUTED_CAUSES:
        evidence = _structured_evidence(record, cause)
        if evidence is not None:
            return TriageResult(project, cause, "high", evidence)

    text = _record_text(record)
    for cause in ATTRIBUTED_CAUSES:
        for keyword in KEYWORDS[cause]:
            if keyword in text:
                return TriageResult(project, cause, "medium", f"text:{keyword}")

    return TriageResult(project, UNATTRIBUTED, "low", "no cause signal")


def _empty_counts() -> dict[str, int]:
    return {cause: 0 for cause in CAUSES}


def _rate(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def summarize_inconclusive_triage(records: Iterable[Any]) -> dict[str, Any]:
    """Triage every inconclusive record in ``records`` and summarize per project.

    Returns ``{"total", "inconclusive", "incidence", "causes", "projects"}``.
    ``incidence`` is the inconclusive share of all verdicts rounded to four
    decimals (``0.0`` when there are none). ``causes`` maps every cause in
    :data:`CAUSES` to its count, zero-filled. ``projects`` maps each project,
    sorted by name, to the same ``total`` / ``inconclusive`` / ``incidence`` /
    ``causes`` fields. Invalid records raise as in :func:`classify_inconclusive`.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of verdict records")
    per_project: dict[str, dict[str, Any]] = {}
    for record in records:
        project = _project(record)
        bucket = per_project.setdefault(project, {"total": 0, "inconclusive": 0, "causes": _empty_counts()})
        bucket["total"] += 1
        if _is_inconclusive(record):
            bucket["inconclusive"] += 1
            bucket["causes"][classify_inconclusive(record).cause] += 1

    projects: dict[str, dict[str, Any]] = {}
    totals = _empty_counts()
    total = inconclusive = 0
    for name in sorted(per_project):
        bucket = per_project[name]
        projects[name] = {
            "total": bucket["total"],
            "inconclusive": bucket["inconclusive"],
            "incidence": _rate(bucket["inconclusive"], bucket["total"]),
            "causes": bucket["causes"],
        }
        total += bucket["total"]
        inconclusive += bucket["inconclusive"]
        for cause, count in bucket["causes"].items():
            totals[cause] += count
    return {
        "total": total,
        "inconclusive": inconclusive,
        "incidence": _rate(inconclusive, total),
        "causes": totals,
        "projects": projects,
    }


def render_triage_markdown(summary: Mapping[str, Any]) -> str:
    """Render a :func:`summarize_inconclusive_triage` result as signed markdown."""
    header = "| Project | Verdicts | Inconclusive | Incidence | " + " | ".join(c.capitalize() for c in CAUSES) + " |"
    lines = [
        "# Graded inconclusive-verdict triage",
        "",
        f"{summary['inconclusive']} of {summary['total']} Graded verdicts were inconclusive "
        f"(incidence {summary['incidence']:.2%}).",
        "",
        header,
        "|" + " --- |" * (4 + len(CAUSES)),
    ]
    for name, row in summary["projects"].items():
        cells = [name, str(row["total"]), str(row["inconclusive"]), f"{row['incidence']:.2%}"]
        cells += [str(row["causes"][cause]) for cause in CAUSES]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"— {SIGNATURE}", ""]
    return "\n".join(lines)
