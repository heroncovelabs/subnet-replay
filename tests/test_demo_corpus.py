import json

from subnet_replay import TraceRecord, canonical_step_key
from subnet_replay.demo_corpus import build_demo_trace_corpus
from subnet_replay.diff import diff_trace_runs, summarize_diff
from subnet_replay.flamegraph import build_folded_stacks, top_slowest_paths
from subnet_replay.html_timeline import render_trace_timeline_html
from subnet_replay.slo import evaluate_slo_budget


def span_keys(records):
    return [(r["trace_id"], r["span_id"]) for r in records]


def test_corpus_has_expected_top_level_shape():
    corpus = build_demo_trace_corpus()
    assert set(corpus) == {
        "name", "subnets", "slo", "latency_regression_pct", "baseline", "candidate", "expected_findings",
    }
    assert corpus["name"] == "multi-subnet-demo"
    assert corpus["subnets"] == [1, 18, 76]
    assert len(corpus["baseline"]) == len(corpus["candidate"]) == 6


def test_corpus_is_deterministic_and_json_serializable():
    first = json.dumps(build_demo_trace_corpus(), sort_keys=True)
    second = json.dumps(build_demo_trace_corpus(), sort_keys=True)
    assert first == second


def test_each_call_returns_independent_objects():
    corpus = build_demo_trace_corpus()
    corpus["baseline"][0]["output"]["text"] = "mutated"
    corpus["candidate"].clear()
    corpus["slo"]["p95_limit_ms"] = 1.0
    fresh = build_demo_trace_corpus()
    assert fresh["baseline"][0]["output"]["text"] == "Block summary"
    assert len(fresh["candidate"]) == 6
    assert fresh["slo"]["p95_limit_ms"] == 500.0


def test_baseline_and_candidate_output_objects_are_not_shared():
    corpus = build_demo_trace_corpus()
    for base, cand in zip(corpus["baseline"], corpus["candidate"]):
        assert base["output"] is not cand["output"]


def test_runs_are_paired_and_span_ids_unique():
    corpus = build_demo_trace_corpus()
    keys = span_keys(corpus["baseline"])
    assert keys == span_keys(corpus["candidate"])
    assert len(set(keys)) == len(keys)
    assert {r["trace_id"] for r in corpus["baseline"]} == {"wf-0001", "wf-0002"}


def test_every_trace_spans_all_subnets():
    corpus = build_demo_trace_corpus()
    for run in (corpus["baseline"], corpus["candidate"]):
        for trace_id in ("wf-0001", "wf-0002"):
            subnets = sorted(r["subnet_uid"] for r in run if r["trace_id"] == trace_id)
            assert subnets == corpus["subnets"]


def test_records_are_consistent_across_tool_field_aliases():
    corpus = build_demo_trace_corpus()
    for record in corpus["baseline"] + corpus["candidate"]:
        assert record["netuid"] == record["subnet_uid"]
        assert record["method"] == record["operation"]
        assert record["duration_us"] == round(record["latency_ms"] * 1000)
        assert isinstance(record["duration_us"], int)
        assert record["status_code"] == 200
        assert len(record["request_digest"]) == 64


def test_records_convert_to_trace_records():
    corpus = build_demo_trace_corpus()
    first = corpus["baseline"][0]
    rec = TraceRecord(**{name: first[name] for name in TraceRecord.__dataclass_fields__})
    assert rec.subnet_uid == 1
    assert rec.request_digest == canonical_step_key(1, "prompt", {"prompt": "Summarize the latest block"})


def test_request_digests_match_between_runs():
    corpus = build_demo_trace_corpus()
    assert [r["request_digest"] for r in corpus["baseline"]] == [r["request_digest"] for r in corpus["candidate"]]


def test_start_times_are_sequential_without_gaps():
    corpus = build_demo_trace_corpus()
    for run in (corpus["baseline"], corpus["candidate"]):
        assert run[0]["start_ms"] == 0.0
        for prev, cur in zip(run, run[1:]):
            assert cur["start_ms"] == prev["start_ms"] + prev["latency_ms"]


def test_candidate_differs_only_at_seeded_spans():
    corpus = build_demo_trace_corpus()
    changed = []
    for base, cand in zip(corpus["baseline"], corpus["candidate"]):
        diff_fields = sorted(k for k in base if k != "start_ms" and base[k] != cand[k])
        if diff_fields:
            changed.append((base["trace_id"], base["span_id"], diff_fields))
    assert changed == [
        ("wf-0001", "s3", ["duration_us", "latency_ms"]),
        ("wf-0002", "s2", ["output"]),
    ]


def test_baseline_diffed_against_itself_is_clean():
    corpus = build_demo_trace_corpus()
    report = diff_trace_runs(corpus["baseline"], build_demo_trace_corpus()["baseline"])
    assert report["ok"] is True
    assert report["matched_span_count"] == 6


def test_diff_reports_exactly_the_seeded_findings():
    corpus = build_demo_trace_corpus()
    report = diff_trace_runs(
        corpus["baseline"], corpus["candidate"], latency_regression_pct=corpus["latency_regression_pct"]
    )
    assert report["ok"] is False
    assert report["counts"] == {
        "extra_span": 0, "latency_regression": 1, "missing_span": 0, "output_mismatch": 0, "schema_drift": 1,
    }
    found = [{k: f[k] for k in ("kind", "trace_id", "span_id")} for f in report["findings"]]
    assert found == corpus["expected_findings"]


def test_diff_finding_details():
    corpus = build_demo_trace_corpus()
    findings = {f["kind"]: f["detail"] for f in diff_trace_runs(corpus["baseline"], corpus["candidate"])["findings"]}
    assert findings["latency_regression"] == {"baseline_ms": 141.25, "candidate_ms": 612.0, "regression_pct": 333.27}
    assert findings["schema_drift"] == {
        "added": ["$.best_uid"],
        "removed": ["$.top_uid"],
        "changed": [{"path": "$.scores[]", "baseline": ["number"], "candidate": ["string"]}],
    }
    text = summarize_diff(diff_trace_runs(corpus["baseline"], corpus["candidate"]))
    assert "latency_regression wf-0001/s3" in text
    assert "schema_drift wf-0002/s2" in text


def test_latency_regression_hidden_by_loose_threshold():
    corpus = build_demo_trace_corpus()
    report = diff_trace_runs(corpus["baseline"], corpus["candidate"], latency_regression_pct=400.0)
    assert [f["kind"] for f in report["findings"]] == ["schema_drift"]


def test_slo_passes_for_baseline_and_fails_for_candidate():
    corpus = build_demo_trace_corpus()
    baseline = evaluate_slo_budget(corpus["baseline"], **corpus["slo"])
    candidate = evaluate_slo_budget(corpus["candidate"], **corpus["slo"])
    assert baseline["status"] == "pass"
    assert baseline["p95_ms"] == 182.5
    assert candidate["status"] == "fail"
    assert candidate["latency_ok"] is False and candidate["budget_ok"] is True
    assert candidate["p95_ms"] == 612.0


def test_flamegraph_folds_both_runs():
    corpus = build_demo_trace_corpus()
    assert build_folded_stacks(corpus["baseline"]) == (
        "18;score;rank_miners 200500\n"
        "1;prompt;query_axons 357500\n"
        "76;quote;fetch_price 280000\n"
    )
    top = top_slowest_paths(corpus["candidate"], limit=1)
    assert top == [{"path": "76;quote;fetch_price", "duration_us": 750750, "count": 2}]


def test_html_timeline_renders_both_runs():
    corpus = build_demo_trace_corpus()
    base_html = render_trace_timeline_html(corpus["baseline"], title="baseline")
    cand_html = render_trace_timeline_html(corpus["candidate"], title="candidate")
    assert "6 records, total span 838.00 ms" in base_html
    assert "6 records, total span 1308.75 ms" in cand_html
    assert 'class="bar error"' not in cand_html
    assert render_trace_timeline_html(build_demo_trace_corpus()["candidate"], title="candidate") == cand_html
