from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from subnet_replay.failure_taxonomy_classifier import (
    CATEGORIES,
    CONFIDENCE_LEVELS,
    FailureClassification,
    classify_trace_failure,
    summarize_failure_taxonomy,
)


def test_categories_are_the_canonical_six():
    assert set(CATEGORIES) == {
        "deterministic_test_fail",
        "timeout",
        "scope_violation",
        "dependency_missing",
        "judge_criterion_unmet",
        "infra_transient",
    }
    assert CONFIDENCE_LEVELS == ("high", "medium", "low")


@pytest.mark.parametrize(
    "trace, category, evidence",
    [
        ({"scope_violations": ["/etc/passwd"]}, "scope_violation", "scope_violations"),
        ({"missing_dependencies": ["numpy"]}, "dependency_missing", "missing_dependencies"),
        ({"timed_out": True}, "timeout", "timed_out"),
        ({"exit_code": 124}, "timeout", "exit_code=124"),
        ({"status_code": 408}, "timeout", "status_code=408"),
        ({"status_code": 504}, "timeout", "status_code=504"),
        ({"duration_ms": 5000, "timeout_ms": 5000}, "timeout", "duration_ms>=timeout_ms"),
        ({"status_code": 429}, "infra_transient", "status_code=429"),
        ({"status_code": 502}, "infra_transient", "status_code=502"),
        ({"status_code": 503}, "infra_transient", "status_code=503"),
        ({"unmet_criteria": ["C1"]}, "judge_criterion_unmet", "unmet_criteria"),
        ({"failed_tests": ["test_x"]}, "deterministic_test_fail", "failed_tests"),
    ],
)
def test_structured_signals_are_high_confidence(trace, category, evidence):
    assert classify_trace_failure(trace) == FailureClassification(category, "high", evidence)


@pytest.mark.parametrize(
    "text, category",
    [
        ("Scope violation: wrote README.md", "scope_violation"),
        ("ModuleNotFoundError: No module named 'yaml'", "dependency_missing"),
        ("bash: jq: command not found", "dependency_missing"),
        ("Request timed out after 30s", "timeout"),
        ("Deadline exceeded", "timeout"),
        ("Connection reset by peer", "infra_transient"),
        ("judge rejected: criterion not met", "judge_criterion_unmet"),
        ("AssertionError: 1 != 2", "deterministic_test_fail"),
    ],
)
def test_text_markers_are_medium_confidence(text, category):
    result = classify_trace_failure({"error": text})
    assert result.category == category
    assert result.confidence == "medium"
    assert result.evidence.startswith("text:")


@pytest.mark.parametrize("field", ["error", "message", "reason", "stderr"])
def test_every_text_field_is_scanned(field):
    assert classify_trace_failure({field: "TIMEOUT"}).category == "timeout"


def test_explicit_category_wins_over_other_signals():
    trace = {"failure_category": "infra_transient", "timed_out": True, "error": "AssertionError"}
    assert classify_trace_failure(trace) == FailureClassification("infra_transient", "high", "failure_category")


def test_unknown_explicit_category_raises():
    with pytest.raises(ValueError, match="unknown failure_category"):
        classify_trace_failure({"failure_category": "flaky"})


def test_structured_priority_root_cause_beats_symptom():
    trace = {
        "failed_tests": ["test_a"],
        "unmet_criteria": ["C2"],
        "status_code": 503,
        "timed_out": True,
        "missing_dependencies": ["requests"],
    }
    assert classify_trace_failure(trace).category == "dependency_missing"
    trace["scope_violations"] = ["pyproject.toml"]
    assert classify_trace_failure(trace).category == "scope_violation"


def test_structured_signal_beats_text_marker():
    result = classify_trace_failure({"failed_tests": ["t"], "error": "connection refused"})
    assert result == FailureClassification("deterministic_test_fail", "high", "failed_tests")


def test_text_priority_follows_category_order():
    result = classify_trace_failure({"error": "AssertionError", "stderr": "ImportError: cannot import"})
    assert result.category == "dependency_missing"


def test_nonzero_exit_code_without_other_signal():
    assert classify_trace_failure({"exit_code": 1}) == FailureClassification(
        "deterministic_test_fail", "medium", "exit_code=1"
    )


def test_no_signal_falls_back_to_low_confidence():
    expected = FailureClassification("deterministic_test_fail", "low", "no failure signal")
    assert classify_trace_failure({}) == expected
    assert classify_trace_failure({"exit_code": 0, "error": ""}) == expected
    assert classify_trace_failure({"error": "something odd happened"}) == expected


def test_malformed_structured_values_are_ignored():
    trace = {
        "timed_out": "yes",
        "exit_code": True,
        "status_code": "504",
        "duration_ms": float("nan"),
        "timeout_ms": 10,
        "failed_tests": "test_a",
        "scope_violations": [],
    }
    assert classify_trace_failure(trace).confidence == "low"


def test_duration_below_timeout_is_not_a_timeout():
    result = classify_trace_failure({"duration_ms": 999, "timeout_ms": 1000})
    assert result == FailureClassification("deterministic_test_fail", "low", "no failure signal")


def test_object_traces_are_supported():
    trace = SimpleNamespace(status="failed", unmet_criteria=("C3",))
    assert classify_trace_failure(trace).category == "judge_criterion_unmet"


@pytest.mark.parametrize(
    "trace",
    [{"passed": True}, {"status": "PASSED"}, {"status": " ok "}, SimpleNamespace(passed=True)],
)
def test_passed_trace_cannot_be_classified(trace):
    with pytest.raises(ValueError, match="did not fail"):
        classify_trace_failure(trace)


def test_passed_flag_overrides_status():
    assert classify_trace_failure({"passed": False, "status": "ok", "timed_out": True}).category == "timeout"


def test_none_trace_raises_type_error():
    with pytest.raises(TypeError):
        classify_trace_failure(None)


def test_classification_is_frozen():
    result = classify_trace_failure({"timed_out": True})
    with pytest.raises(FrozenInstanceError):
        result.category = "infra_transient"


def test_summary_of_empty_input_is_zero_filled():
    summary = summarize_failure_taxonomy([])
    assert summary == {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "counts": {category: 0 for category in CATEGORIES},
        "confidence": {category: {"high": 0, "medium": 0, "low": 0} for category in CATEGORIES},
    }


def test_summary_counts_categories_and_confidence():
    traces = [
        {"passed": True},
        {"timed_out": True},
        {"error": "Timed out waiting for miner"},
        {"status_code": 503},
        {"missing_dependencies": ["torch"]},
        {"exit_code": 2},
        {},
        {"status": "success"},
    ]
    summary = summarize_failure_taxonomy(iter(traces))
    assert summary["total"] == 8
    assert summary["passed"] == 2
    assert summary["failed"] == 6
    assert summary["counts"] == {
        "scope_violation": 0,
        "dependency_missing": 1,
        "timeout": 2,
        "infra_transient": 1,
        "judge_criterion_unmet": 0,
        "deterministic_test_fail": 2,
    }
    assert summary["confidence"]["timeout"] == {"high": 1, "medium": 1, "low": 0}
    assert summary["confidence"]["deterministic_test_fail"] == {"high": 0, "medium": 1, "low": 1}
    assert sum(summary["counts"].values()) == summary["failed"]


def test_summary_is_deterministic_and_order_independent():
    traces = [{"timed_out": True}, {"failed_tests": ["a"]}, {"error": "rate limit hit"}]
    first = summarize_failure_taxonomy(traces)
    assert summarize_failure_taxonomy(list(reversed(traces))) == first
    assert list(first["counts"]) == list(CATEGORIES)


def test_summary_propagates_invalid_trace_errors():
    with pytest.raises(TypeError):
        summarize_failure_taxonomy([{"timed_out": True}, None])
    with pytest.raises(ValueError):
        summarize_failure_taxonomy([{"failure_category": "bogus"}])
