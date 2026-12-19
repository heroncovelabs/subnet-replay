"""Classify failed replay traces into a canonical failure taxonomy (pure stdlib).

A trace is a mapping or an object with matching attributes. Classification
tries the following signals in order and stops at the first match:

1. ``failure_category`` naming a canonical category (confidence ``high``).
2. Structured fields (confidence ``high``), checked in :data:`CATEGORIES`
   priority order:

   ``scope_violation``
       non-empty ``scope_violations``.
   ``dependency_missing``
       non-empty ``missing_dependencies``.
   ``timeout``
       ``timed_out`` is true, ``exit_code`` is 124, ``status_code`` is 408 or
       504, or ``duration_ms >= timeout_ms``.
   ``infra_transient``
       ``status_code`` is 429, 502 or 503.
   ``judge_criterion_unmet``
       non-empty ``unmet_criteria``.
   ``deterministic_test_fail``
       non-empty ``failed_tests``.

3. Keyword markers in the ``error``, ``message``, ``reason`` and ``stderr``
   text (case-insensitive, confidence ``medium``), in the same priority order.
4. A non-zero integer ``exit_code`` means ``deterministic_test_fail``
   (confidence ``medium``).
5. Otherwise ``deterministic_test_fail`` with confidence ``low``.

The priority order puts root causes (a scope breach, a missing dependency, a
timeout) ahead of the symptoms they usually produce (unmet criteria, failing
tests), so a trace showing several signals is always classified the same way.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CATEGORIES",
    "CONFIDENCE_LEVELS",
    "FailureClassification",
    "classify_trace_failure",
    "summarize_failure_taxonomy",
]

SCOPE_VIOLATION = "scope_violation"
DEPENDENCY_MISSING = "dependency_missing"
TIMEOUT = "timeout"
INFRA_TRANSIENT = "infra_transient"
JUDGE_CRITERION_UNMET = "judge_criterion_unmet"
DETERMINISTIC_TEST_FAIL = "deterministic_test_fail"

CATEGORIES = (
    SCOPE_VIOLATION,
    DEPENDENCY_MISSING,
    TIMEOUT,
    INFRA_TRANSIENT,
    JUDGE_CRITERION_UNMET,
    DETERMINISTIC_TEST_FAIL,
)
CONFIDENCE_LEVELS = ("high", "medium", "low")

TEXT_FIELDS = ("error", "message", "reason", "stderr")
PASSED_STATUSES = frozenset({"pass", "passed", "success", "succeeded", "ok"})
TIMEOUT_EXIT_CODE = 124
TIMEOUT_STATUS_CODES = frozenset({408, 504})
TRANSIENT_STATUS_CODES = frozenset({429, 502, 503})

KEYWORDS = {
    SCOPE_VIOLATION: ("scope violation", "out of scope", "outside allowed paths", "forbidden path"),
    DEPENDENCY_MISSING: (
        "no module named",
        "modulenotfounderror",
        "importerror",
        "command not found",
        "missing dependency",
    ),
    TIMEOUT: ("timed out", "timeout", "deadline exceeded"),
    INFRA_TRANSIENT: (
        "connection reset",
        "connection refused",
        "temporarily unavailable",
        "service unavailable",
        "rate limit",
    ),
    JUDGE_CRITERION_UNMET: ("criterion unmet", "criteria unmet", "criterion not met", "judge rejected"),
    DETERMINISTIC_TEST_FAIL: ("assertionerror", "test failed", "tests failed"),
}

@dataclass(frozen=True)
class FailureClassification:
    """The canonical category of one failed trace and why it was chosen."""

    category: str
    confidence: str
    evidence: str


def _field(trace: Any, name: str) -> Any:
    if isinstance(trace, Mapping):
        return trace.get(name)
    return getattr(trace, name, None)


def _int_field(trace: Any, name: str) -> int | None:
    value = _field(trace, name)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _number_field(trace: Any, name: str) -> float | None:
    value = _field(trace, name)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _non_empty(trace: Any, name: str) -> bool:
    value = _field(trace, name)
    return isinstance(value, (list, tuple, set, frozenset)) and len(value) > 0


def _is_passed(trace: Any) -> bool:
    passed = _field(trace, "passed")
    if isinstance(passed, bool):
        return passed
    status = _field(trace, "status")
    return isinstance(status, str) and status.strip().lower() in PASSED_STATUSES


def _structured_evidence(trace: Any, category: str) -> str | None:
    status_code = _int_field(trace, "status_code")
    if category == SCOPE_VIOLATION and _non_empty(trace, "scope_violations"):
        return "scope_violations"
    if category == DEPENDENCY_MISSING and _non_empty(trace, "missing_dependencies"):
        return "missing_dependencies"
    if category == TIMEOUT:
        if _field(trace, "timed_out") is True:
            return "timed_out"
        if _int_field(trace, "exit_code") == TIMEOUT_EXIT_CODE:
            return f"exit_code={TIMEOUT_EXIT_CODE}"
        if status_code in TIMEOUT_STATUS_CODES:
            return f"status_code={status_code}"
        duration = _number_field(trace, "duration_ms")
        limit = _number_field(trace, "timeout_ms")
        if duration is not None and limit is not None and duration >= limit:
            return "duration_ms>=timeout_ms"
    if category == INFRA_TRANSIENT and status_code in TRANSIENT_STATUS_CODES:
        return f"status_code={status_code}"
    if category == JUDGE_CRITERION_UNMET and _non_empty(trace, "unmet_criteria"):
        return "unmet_criteria"
    if category == DETERMINISTIC_TEST_FAIL and _non_empty(trace, "failed_tests"):
        return "failed_tests"
    return None


def _failure_text(trace: Any) -> str:
    parts = [str(value) for value in (_field(trace, name) for name in TEXT_FIELDS) if value]
    return " ".join(parts).lower()


def classify_trace_failure(trace: Any) -> FailureClassification:
    """Return the canonical :class:`FailureClassification` of a failed ``trace``.

    Raises :class:`TypeError` when ``trace`` is ``None`` and :class:`ValueError`
    when the trace passed (``passed`` is true or ``status`` is a passing
    status) or names a ``failure_category`` outside :data:`CATEGORIES`.
    """
    if trace is None:
        raise TypeError("trace must be a mapping or an object, got None")
    if _is_passed(trace):
        raise ValueError("trace did not fail; only failed traces can be classified")

    explicit = _field(trace, "failure_category")
    if explicit is not None:
        if explicit not in CATEGORIES:
            raise ValueError(f"unknown failure_category {explicit!r}; expected one of {CATEGORIES}")
        return FailureClassification(explicit, "high", "failure_category")

    for category in CATEGORIES:
        evidence = _structured_evidence(trace, category)
        if evidence is not None:
            return FailureClassification(category, "high", evidence)

    text = _failure_text(trace)
    for category in CATEGORIES:
        for keyword in KEYWORDS[category]:
            if keyword in text:
                return FailureClassification(category, "medium", f"text:{keyword}")

    exit_code = _int_field(trace, "exit_code")
    if exit_code is not None and exit_code != 0:
        return FailureClassification(DETERMINISTIC_TEST_FAIL, "medium", f"exit_code={exit_code}")
    return FailureClassification(DETERMINISTIC_TEST_FAIL, "low", "no failure signal")


def summarize_failure_taxonomy(traces: Iterable[Any]) -> dict[str, Any]:
    """Classify every failed trace in ``traces`` and count the results.

    Passing traces are counted but not classified. Returns ``{"total",
    "passed", "failed", "counts", "confidence"}`` where ``counts`` maps every
    category in :data:`CATEGORIES` to its number of failed traces and
    ``confidence`` maps every category to ``{"high", "medium", "low"}``
    counts. All categories and levels are present, zero-filled.
    """
    counts = {category: 0 for category in CATEGORIES}
    confidence = {category: {level: 0 for level in CONFIDENCE_LEVELS} for category in CATEGORIES}
    total = passed = 0
    for trace in traces:
        total += 1
        if trace is not None and _is_passed(trace):
            passed += 1
            continue
        result = classify_trace_failure(trace)
        counts[result.category] += 1
        confidence[result.category][result.confidence] += 1
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "counts": counts,
        "confidence": confidence,
    }
