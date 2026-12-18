import copy

import pytest

from subnet_replay.diff import FINDING_KINDS, diff_trace_runs, summarize_diff


def _span(trace_id, span_id, output=None, latency_ms=10.0):
    return {"trace_id": trace_id, "span_id": span_id, "output": output, "latency_ms": latency_ms}


def _baseline():
    return [
        _span("t1", "s1", {"price": 1.5, "symbol": "TAO"}, 100.0),
        _span("t1", "s2", {"items": [1, 2]}, 50.0),
        _span("t2", "s1", "ok", 20.0),
    ]


def _kinds(report):
    return [(f["kind"], f["trace_id"], f["span_id"]) for f in report["findings"]]


def test_identical_runs_have_no_findings():
    report = diff_trace_runs(_baseline(), _baseline())
    assert report["ok"] is True
    assert report["findings"] == []
    assert report["baseline_span_count"] == 3
    assert report["candidate_span_count"] == 3
    assert report["matched_span_count"] == 3
    assert report["counts"] == {kind: 0 for kind in FINDING_KINDS}
    assert report["latency_regression_pct"] == 25.0


def test_matching_is_by_ids_not_order():
    report = diff_trace_runs(_baseline(), list(reversed(_baseline())))
    assert report["ok"] is True


def test_missing_and_extra_spans():
    candidate = _baseline()[:2] + [_span("t3", "s9", "ok", 20.0)]
    report = diff_trace_runs(_baseline(), candidate)
    assert _kinds(report) == [("missing_span", "t2", "s1"), ("extra_span", "t3", "s9")]
    assert report["matched_span_count"] == 2
    assert report["counts"]["missing_span"] == 1
    assert report["counts"]["extra_span"] == 1
    assert report["ok"] is False


def test_output_mismatch_with_same_schema():
    candidate = _baseline()
    candidate[0]["output"] = {"price": 2.0, "symbol": "TAO"}
    report = diff_trace_runs(_baseline(), candidate)
    (finding,) = report["findings"]
    assert finding == {
        "kind": "output_mismatch",
        "trace_id": "t1",
        "span_id": "s1",
        "detail": {"baseline": {"price": 1.5, "symbol": "TAO"}, "candidate": {"price": 2.0, "symbol": "TAO"}},
    }


def test_int_and_float_share_a_schema():
    report = diff_trace_runs([_span("t", "s", {"n": 1})], [_span("t", "s", {"n": 1.5})])
    assert _kinds(report) == [("output_mismatch", "t", "s")]


def test_list_length_change_is_mismatch_not_drift():
    report = diff_trace_runs([_span("t", "s", [1, 2])], [_span("t", "s", [1, 2, 3])])
    assert _kinds(report) == [("output_mismatch", "t", "s")]


def test_schema_drift_reports_added_removed_and_changed_paths():
    baseline = [_span("t", "s", {"a": 1, "b": "x", "nested": {"keep": True}})]
    candidate = [_span("t", "s", {"a": "1", "c": None, "nested": {"keep": True}})]
    report = diff_trace_runs(baseline, candidate)
    (finding,) = report["findings"]
    assert finding["kind"] == "schema_drift"
    assert finding["detail"] == {
        "added": ["$.c"],
        "removed": ["$.b"],
        "changed": [{"path": "$.a", "baseline": ["number"], "candidate": ["string"]}],
    }


def test_schema_drift_suppresses_output_mismatch_and_detects_bool_vs_number():
    report = diff_trace_runs([_span("t", "s", {"flag": 1})], [_span("t", "s", {"flag": True})])
    assert _kinds(report) == [("schema_drift", "t", "s")]


def test_schema_drift_inside_list_elements():
    baseline = [_span("t", "s", {"rows": [{"id": 1}]})]
    candidate = [_span("t", "s", {"rows": [{"id": 1, "extra": 2}]})]
    (finding,) = diff_trace_runs(baseline, candidate)["findings"]
    assert finding["detail"]["added"] == ["$.rows[].extra"]


def test_missing_output_key_is_treated_as_null():
    baseline = [{"trace_id": "t", "span_id": "s"}]
    candidate = [{"trace_id": "t", "span_id": "s", "output": None}]
    assert diff_trace_runs(baseline, candidate)["ok"] is True


def test_latency_regression_above_threshold():
    candidate = _baseline()
    candidate[0]["latency_ms"] = 130.0
    report = diff_trace_runs(_baseline(), candidate)
    (finding,) = report["findings"]
    assert finding["kind"] == "latency_regression"
    assert finding["detail"] == {"baseline_ms": 100.0, "candidate_ms": 130.0, "regression_pct": 30.0}


def test_latency_at_threshold_or_faster_is_not_a_regression():
    candidate = _baseline()
    candidate[0]["latency_ms"] = 125.0
    candidate[1]["latency_ms"] = 1.0
    assert diff_trace_runs(_baseline(), candidate)["ok"] is True


def test_custom_latency_threshold():
    candidate = _baseline()
    candidate[0]["latency_ms"] = 110.0
    assert diff_trace_runs(_baseline(), candidate)["ok"] is True
    report = diff_trace_runs(_baseline(), candidate, latency_regression_pct=5)
    assert _kinds(report) == [("latency_regression", "t1", "s1")]
    assert report["latency_regression_pct"] == 5.0


def test_latency_skipped_when_absent_or_zero_baseline():
    baseline = [_span("t", "a", latency_ms=0.0), _span("t", "b", latency_ms=None)]
    candidate = [_span("t", "a", latency_ms=500.0), _span("t", "b", latency_ms=500.0)]
    assert diff_trace_runs(baseline, candidate)["ok"] is True


def test_findings_are_sorted_and_deterministic():
    baseline = [_span("t2", "s1", 1, 10.0), _span("t1", "s2", {"a": 1}, 10.0), _span("t1", "s1", 1, 10.0)]
    candidate = [_span("t1", "s2", {"a": 2}, 20.0), _span("t0", "s5"), _span("t1", "s1", 1, 10.0)]
    report = diff_trace_runs(baseline, candidate)
    assert _kinds(report) == [
        ("extra_span", "t0", "s5"),
        ("latency_regression", "t1", "s2"),
        ("output_mismatch", "t1", "s2"),
        ("missing_span", "t2", "s1"),
    ]
    assert diff_trace_runs(list(reversed(baseline)), list(reversed(candidate))) == report


def test_inputs_are_not_mutated():
    baseline = _baseline()
    candidate = _baseline()
    candidate[0]["output"] = {"price": 9}
    before = (copy.deepcopy(baseline), copy.deepcopy(candidate))
    diff_trace_runs(baseline, candidate)
    assert (baseline, candidate) == before


def test_empty_runs():
    report = diff_trace_runs([], [])
    assert report["ok"] is True
    assert report["matched_span_count"] == 0
    assert diff_trace_runs(_baseline(), [])["counts"]["missing_span"] == 3
    assert diff_trace_runs([], _baseline())["counts"]["extra_span"] == 3


def test_accepts_generators():
    report = diff_trace_runs((r for r in _baseline()), iter(_baseline()))
    assert report["matched_span_count"] == 3


@pytest.mark.parametrize("records", [None, "abc", {"trace_id": "t", "span_id": "s"}])
def test_rejects_non_iterable_record_collections(records):
    with pytest.raises(TypeError):
        diff_trace_runs(records, [])


@pytest.mark.parametrize(
    "record",
    [
        ["t", "s"],
        {"span_id": "s"},
        {"trace_id": "", "span_id": "s"},
        {"trace_id": "t", "span_id": 3},
        {"trace_id": "t", "span_id": "s", "latency_ms": -1},
        {"trace_id": "t", "span_id": "s", "latency_ms": float("nan")},
        {"trace_id": "t", "span_id": "s", "latency_ms": True},
        {"trace_id": "t", "span_id": "s", "latency_ms": "5"},
    ],
)
def test_rejects_invalid_records(record):
    with pytest.raises((TypeError, ValueError)):
        diff_trace_runs([], [record])


def test_rejects_duplicate_span_ids():
    with pytest.raises(ValueError, match="duplicate"):
        diff_trace_runs([_span("t", "s"), _span("t", "s")], [])


@pytest.mark.parametrize("threshold", [-1, float("inf"), float("nan"), True, "25"])
def test_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        diff_trace_runs([], [], latency_regression_pct=threshold)


def test_summarize_clean_report():
    text = summarize_diff(diff_trace_runs(_baseline(), _baseline()))
    assert text == (
        "spans: baseline=3 candidate=3 matched=3\n"
        "findings: 0 (extra_span=0, latency_regression=0, missing_span=0, output_mismatch=0, schema_drift=0)\n"
        "no differences found"
    )


def test_summarize_lists_every_finding():
    baseline = [
        _span("t1", "s1", {"a": 1}, 100.0),
        _span("t1", "s2", {"a": 1, "b": 2}),
        _span("t1", "s3", "x"),
    ]
    candidate = [
        _span("t1", "s1", {"a": 2}, 150.0),
        _span("t1", "s2", {"a": "1", "c": 2}),
        _span("t1", "s4", "x"),
    ]
    text = summarize_diff(diff_trace_runs(baseline, candidate))
    assert text.splitlines() == [
        "spans: baseline=3 candidate=3 matched=2",
        "findings: 5 (extra_span=1, latency_regression=1, missing_span=1, output_mismatch=1, schema_drift=1)",
        "- latency_regression t1/s1: 100ms -> 150ms (+50.00%)",
        "- output_mismatch t1/s1: {'a': 1} -> {'a': 2}",
        "- schema_drift t1/s2: added $.c; removed $.b; changed $.a number -> string",
        "- missing_span t1/s3",
        "- extra_span t1/s4",
    ]
