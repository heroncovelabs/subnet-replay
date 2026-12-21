"""Anonymized miner rejection and no-delivery failure-class rollup.

Stdlib only. Each event is a mapping with:

``miner``
    Non-empty string miner identifier. It is never emitted: only a stable
    anonymous label (``miner-`` plus 8 hex characters of a SHA-256 digest) and
    distinct-miner counts appear in the output.
``outcome``
    ``"rejected"`` (a delivery was Graded and rejected) or ``"no_delivery"``
    (nothing reached the public repo).
``reason``
    Non-empty free-text reason, classified case-insensitively into a failure
    class: ``setup failure``, ``test failure``, ``timeout``,
    ``grading mismatch`` or ``other``. The first matching class in
    :data:`FAILURE_CLASSES` order wins.

:func:`rollup_rejections` returns a :class:`RejectionRollup` with per-class
counts ordered by descending count then class name, plus setup-vs-test totals
that help operators tell setup failures from test failures. Output is
deterministic and inputs are never mutated.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "FAILURE_CLASSES",
    "NO_DELIVERY",
    "OTHER",
    "OUTCOMES",
    "REJECTED",
    "SETUP_FAILURE",
    "TEST_FAILURE",
    "ClassCount",
    "RejectionRollup",
    "anonymize_miner",
    "classify_reason",
    "render_rollup_markdown",
    "rollup_rejections",
]

SETUP_FAILURE = "setup failure"
TEST_FAILURE = "test failure"
TIMEOUT = "timeout"
GRADING_MISMATCH = "grading mismatch"
OTHER = "other"

REJECTED = "rejected"
NO_DELIVERY = "no_delivery"
OUTCOMES = (REJECTED, NO_DELIVERY)

#: Failure classes in match priority order, each with its keywords.
_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        SETUP_FAILURE,
        (
            "setup",
            "install",
            "dependency",
            "dependencies",
            "build failed",
            "import error",
            "importerror",
            "modulenotfound",
            "environment",
            "clone failed",
            "missing file",
            "no patch",
            "empty patch",
            "patch does not apply",
        ),
    ),
    (
        TEST_FAILURE,
        ("test failure", "tests failed", "test failed", "failing test", "assertion", "pytest", "exit code 1"),
    ),
    (TIMEOUT, ("timeout", "timed out", "time out", "deadline exceeded", "took too long")),
    (GRADING_MISMATCH, ("graded", "grading", "grader", "score mismatch", "rubric mismatch")),
)

FAILURE_CLASSES = tuple(name for name, _ in _KEYWORDS) + (OTHER,)


@dataclass(frozen=True)
class ClassCount:
    """One failure class with its event, rejection, no-delivery and miner counts."""

    failure_class: str
    count: int
    rejected: int
    no_delivery: int
    miners: int
    percentage: float


@dataclass(frozen=True)
class RejectionRollup:
    """Rollup result: per-class counts and setup-vs-test totals."""

    total: int
    classes: tuple[ClassCount, ...]
    setup_failures: int
    test_failures: int
    miner_labels: tuple[str, ...]


def anonymize_miner(miner: str) -> str:
    """Return a stable anonymous label for ``miner``."""
    if not isinstance(miner, str):
        raise TypeError(f"miner must be a string, got {type(miner).__name__}")
    if not miner.strip():
        raise ValueError("miner must be a non-empty string")
    digest = hashlib.sha256(miner.strip().encode("utf-8")).hexdigest()
    return f"miner-{digest[:8]}"


def classify_reason(reason: str) -> str:
    """Classify free-text ``reason`` into one of :data:`FAILURE_CLASSES`."""
    if not isinstance(reason, str):
        raise TypeError(f"reason must be a string, got {type(reason).__name__}")
    if not reason.strip():
        raise ValueError("reason must be a non-empty string")
    text = " ".join(reason.split()).lower()
    for name, words in _KEYWORDS:
        if any(word in text for word in words):
            return name
    return OTHER


def rollup_rejections(events: Iterable[Mapping[str, Any]]) -> RejectionRollup:
    """Roll ``events`` up by failure class.

    Raises :class:`TypeError` for a non-iterable or non-mapping event or
    non-string fields, and :class:`ValueError` for a blank miner or reason or
    an outcome outside :data:`OUTCOMES`.
    """
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError(f"events must be an iterable of mappings, got {type(events).__name__}")
    counts = {name: {REJECTED: 0, NO_DELIVERY: 0} for name in FAILURE_CLASSES}
    miners: dict[str, set[str]] = {name: set() for name in FAILURE_CLASSES}
    all_miners: set[str] = set()
    total = 0
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise TypeError(f"event {index} must be a mapping, got {type(event).__name__}")
        try:
            label = anonymize_miner(event.get("miner"))  # type: ignore[arg-type]
            outcome = event.get("outcome")
            if not isinstance(outcome, str):
                raise TypeError(f"outcome must be a string, got {type(outcome).__name__}")
            outcome = outcome.strip().lower()
            if outcome not in OUTCOMES:
                raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
            name = classify_reason(event.get("reason"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"event {index}: {exc}") from None
        counts[name][outcome] += 1
        miners[name].add(label)
        all_miners.add(label)
        total += 1
    rows = []
    for name in FAILURE_CLASSES:
        rej, nod = counts[name][REJECTED], counts[name][NO_DELIVERY]
        if rej + nod == 0:
            continue
        rows.append(
            ClassCount(name, rej + nod, rej, nod, len(miners[name]), round(100.0 * (rej + nod) / total, 1))
        )
    rows.sort(key=lambda row: (-row.count, row.failure_class))
    by_name = {row.failure_class: row.count for row in rows}
    return RejectionRollup(
        total=total,
        classes=tuple(rows),
        setup_failures=by_name.get(SETUP_FAILURE, 0),
        test_failures=by_name.get(TEST_FAILURE, 0),
        miner_labels=tuple(sorted(all_miners)),
    )


def render_rollup_markdown(rollup: RejectionRollup, *, title: str = "Miner rejection rollup") -> str:
    """Render ``rollup`` as a Markdown table ending with a newline."""
    if not isinstance(rollup, RejectionRollup):
        raise TypeError(f"expected RejectionRollup, got {type(rollup).__name__}")
    if not isinstance(title, str):
        raise TypeError(f"title must be a string, got {type(title).__name__}")
    lines = [f"## {title.replace('|', '/')}", ""]
    if not rollup.classes:
        lines.append("_No rejections or no-delivery events._")
        return "\n".join(lines) + "\n"
    lines += ["| Failure class | Count | Rejected | No delivery | Miners | Share |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rollup.classes:
        lines.append(
            f"| {row.failure_class} | {row.count} | {row.rejected} | {row.no_delivery} | {row.miners} | {row.percentage:.1f}% |"
        )
    lines += ["", f"Setup failures: {rollup.setup_failures}; test failures: {rollup.test_failures}.", "", "The Ormas team"]
    return "\n".join(lines) + "\n"
