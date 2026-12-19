import json
import math

import pytest

from subnet_replay.replay_bundle_diff import BundleDiffSummary, diff_replay_bundles, format_bundle_diff_md

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def step(name, status=200, latency=10.0, verifier="pass"):
    return {"step": name, "status_code": status, "latency_ms": latency, "verifier": verifier}


def bundle(steps, artifacts=None):
    return {"steps": steps, "artifacts": {} if artifacts is None else artifacts}


def baseline_bundle():
    return bundle(
        [step("fetch", latency=10.0), step("score", latency=20.0), step("verify", latency=30.0)],
        {"report.json": HASH_A, "trace.jsonl": HASH_B},
    )


def kinds(summary):
    return [(r["kind"], r["name"]) for r in summary.regressions]


def test_identical_bundles_have_no_differences():
    summary = diff_replay_bundles(baseline_bundle(), baseline_bundle())
    assert isinstance(summary, BundleDiffSummary)
    assert summary.passed is True
    assert summary.to_dict() == {
        "passed": True,
        "steps_added": [],
        "steps_removed": [],
        "status_changes": [],
        "latency": {
            "baseline_p95_ms": 30.0,
            "candidate_p95_ms": 30.0,
            "p95_delta_pct": 0.0,
            "threshold_pct": 20.0,
            "regressed": False,
            "steps": [
                {"step": "fetch", "baseline_ms": 10.0, "candidate_ms": 10.0, "delta_ms": 0.0},
                {"step": "score", "baseline_ms": 20.0, "candidate_ms": 20.0, "delta_ms": 0.0},
                {"step": "verify", "baseline_ms": 30.0, "candidate_ms": 30.0, "delta_ms": 0.0},
            ],
        },
        "verifier_changes": [],
        "artifacts": {"added": [], "removed": [], "changed": []},
        "regressions": [],
    }


def test_status_regression_only_when_crossing_into_error():
    candidate = bundle(
        [step("fetch", status=503), step("score", status=201), step("verify", latency=30.0)],
        {"report.json": HASH_A, "trace.jsonl": HASH_B},
    )
    base = bundle(
        [step("fetch"), step("score"), step("verify", latency=30.0)],
        {"report.json": HASH_A, "trace.jsonl": HASH_B},
    )
    summary = diff_replay_bundles(base, candidate)
    assert list(summary.status_changes) == [
        {"step": "fetch", "baseline": 200, "candidate": 503},
        {"step": "score", "baseline": 200, "candidate": 201},
    ]
    assert kinds(summary) == [("status", "fetch")]
    assert summary.passed is False


def test_status_change_between_errors_or_recovery_is_not_a_regression():
    base = bundle([step("a", status=500), step("b", status=404)])
    candidate = bundle([step("a", status=502), step("b", status=200)])
    summary = diff_replay_bundles(base, candidate)
    assert len(summary.status_changes) == 2
    assert summary.regressions == ()


def test_p95_regression_above_threshold():
    base = bundle([step("a", latency=100.0)])
    candidate = bundle([step("a", latency=121.0)])
    summary = diff_replay_bundles(base, candidate)
    assert summary.latency["p95_delta_pct"] == pytest.approx(21.0)
    assert summary.latency["regressed"] is True
    assert summary.regressions == (
        {"kind": "latency_p95", "name": "p95_latency_ms", "baseline": 100.0, "candidate": 121.0},
    )


def test_p95_exactly_at_threshold_passes():
    base = bundle([step("a", latency=100.0)])
    candidate = bundle([step("a", latency=120.0)])
    summary = diff_replay_bundles(base, candidate)
    assert summary.latency["regressed"] is False
    assert summary.passed is True


def test_custom_threshold_is_applied():
    base = bundle([step("a", latency=100.0)])
    candidate = bundle([step("a", latency=105.0)])
    assert diff_replay_bundles(base, candidate, p95_regression_pct=4.0).latency["regressed"] is True
    assert diff_replay_bundles(base, candidate, p95_regression_pct=5.0).latency["regressed"] is False
    summary = diff_replay_bundles(base, base, p95_regression_pct=0)
    assert summary.latency["threshold_pct"] == 0.0 and summary.passed


def test_p95_uses_nearest_rank_over_all_steps():
    base = bundle([step(f"s{i:02d}", latency=float(i)) for i in range(1, 21)])
    candidate = bundle([step(f"s{i:02d}", latency=float(i)) for i in range(1, 20)] + [step("s20", latency=500.0)])
    summary = diff_replay_bundles(base, candidate)
    # ceil(0.95 * 20) = 19th value, so the single outlier does not move p95.
    assert summary.latency["baseline_p95_ms"] == 19.0
    assert summary.latency["candidate_p95_ms"] == 19.0
    assert summary.latency["regressed"] is False


def test_zero_baseline_p95():
    zero = bundle([step("a", latency=0)])
    assert diff_replay_bundles(zero, zero).latency["p95_delta_pct"] is None
    assert diff_replay_bundles(zero, zero).passed is True
    summary = diff_replay_bundles(zero, bundle([step("a", latency=1)]))
    assert summary.latency["p95_delta_pct"] is None
    assert summary.latency["regressed"] is True


def test_step_latency_deltas_are_rounded():
    base = bundle([step("a", latency=0.1)])
    candidate = bundle([step("a", latency=0.4)])
    summary = diff_replay_bundles(base, candidate, p95_regression_pct=1000)
    assert summary.latency["steps"] == [{"step": "a", "baseline_ms": 0.1, "candidate_ms": 0.4, "delta_ms": 0.3}]


def test_verifier_regression_and_changes():
    base = bundle([step("a"), step("b", verifier="fail"), step("c", verifier=None), step("d")])
    candidate = bundle([step("a", verifier="fail"), step("b", verifier="pass"), step("c", verifier="pass"),
                        step("d", verifier=None)])
    summary = diff_replay_bundles(base, candidate)
    assert [c["step"] for c in summary.verifier_changes] == ["a", "b", "c", "d"]
    assert kinds(summary) == [("verifier", "a"), ("verifier", "d")]


def test_missing_verifier_field_is_none():
    base = bundle([{"step": "a", "status_code": 200, "latency_ms": 1.0}])
    summary = diff_replay_bundles(base, bundle([step("a", latency=1.0, verifier=None)]))
    assert summary.verifier_changes == ()


def test_artifact_hash_changes():
    candidate = bundle(
        [step("fetch", latency=10.0), step("score", latency=20.0), step("verify", latency=30.0)],
        {"report.json": HASH_C, "summary.md": HASH_A},
    )
    summary = diff_replay_bundles(baseline_bundle(), candidate)
    assert summary.artifacts_added == ("summary.md",)
    assert summary.artifacts_removed == ("trace.jsonl",)
    assert summary.artifacts_changed == ({"artifact": "report.json", "baseline": HASH_A, "candidate": HASH_C},)
    assert kinds(summary) == [("artifact_changed", "report.json"), ("artifact_missing", "trace.jsonl")]


def test_added_and_removed_steps():
    base = bundle([step("a"), step("b")])
    candidate = bundle([step("b"), step("c")])
    summary = diff_replay_bundles(base, candidate)
    assert summary.steps_added == ("c",)
    assert summary.steps_removed == ("a",)
    assert kinds(summary) == [("step_missing", "a")]
    assert [s["step"] for s in summary.latency["steps"]] == ["b"]


def test_empty_bundles():
    summary = diff_replay_bundles({}, {"steps": []})
    assert summary.passed is True
    assert summary.latency["baseline_p95_ms"] is None
    assert summary.latency["candidate_p95_ms"] is None
    assert summary.latency["regressed"] is False
    assert "p95: - ms -> - ms (n/a; threshold 20.0%)" in format_bundle_diff_md(summary)


def test_regression_order_is_fixed():
    base = bundle([step("b"), step("a", latency=10.0), step("z")], {"x": HASH_A})
    candidate = bundle([step("a", status=500, latency=50.0, verifier="fail")], {"x": HASH_B})
    summary = diff_replay_bundles(base, candidate)
    assert [r["kind"] for r in summary.regressions] == [
        "step_missing", "step_missing", "status", "latency_p95", "verifier", "artifact_changed",
    ]
    assert [r["name"] for r in summary.regressions[:2]] == ["b", "z"]


def test_output_is_independent_of_input_order():
    steps = [step("c", latency=3.0), step("a", status=500), step("b", verifier="fail")]
    artifacts = {"z": HASH_A, "y": HASH_B}
    one = diff_replay_bundles(baseline_bundle(), bundle(steps, artifacts))
    two = diff_replay_bundles(baseline_bundle(), bundle(list(reversed(steps)), dict(reversed(artifacts.items()))))
    assert one.to_json() == two.to_json()
    assert format_bundle_diff_md(one) == format_bundle_diff_md(two)


def test_to_json_is_sorted_and_round_trips():
    summary = diff_replay_bundles(baseline_bundle(), bundle([step("fetch", status=500)]))
    text = summary.to_json()
    assert text.endswith("\n")
    data = json.loads(text)
    assert data == summary.to_dict()
    assert list(data) == sorted(data)
    assert data["passed"] is False


def test_summary_is_frozen():
    summary = diff_replay_bundles(baseline_bundle(), baseline_bundle())
    with pytest.raises(AttributeError):
        summary.regressions = ()


def test_markdown_pass_report():
    md = format_bundle_diff_md(diff_replay_bundles(baseline_bundle(), baseline_bundle()))
    assert md.startswith("# Replay Bundle Diff\n\n**Verdict:** PASS (0 regression(s))\n")
    assert "## Regressions\n\nNone.\n" in md
    assert "## Status codes\n\nNo changes.\n" in md
    assert "- p95: 30.0 ms -> 30.0 ms (+0.0%; threshold 20.0%)" in md
    assert "| fetch | 10.0 | 10.0 | +0.0 |" in md
    assert md.endswith("No changes.\n")


def test_markdown_fail_report_lists_every_section():
    candidate = bundle(
        [step("fetch", status=503, latency=40.0, verifier="fail"), step("new|step")],
        {"report.json": HASH_C, "extra.bin": HASH_A},
    )
    md = format_bundle_diff_md(diff_replay_bundles(baseline_bundle(), candidate))
    assert "**Verdict:** FAIL (7 regression(s))" in md
    assert "| status | fetch | 200 | 503 |" in md
    assert "| step_missing | score | - | - |" in md
    assert "- Added: `new|step`" in md
    assert "- Removed: `score`, `verify`" in md
    assert "| fetch | 200 | 503 |" in md
    assert "| fetch | pass | fail |" in md
    assert f"| report.json | {HASH_A} | {HASH_C} |" in md
    assert "- Added: `extra.bin`" in md
    assert "(+33.333333%; threshold 20.0%)" in md


def test_markdown_escapes_pipes_in_table_cells():
    base = bundle([step("a|b")])
    md = format_bundle_diff_md(diff_replay_bundles(base, bundle([step("a|b", status=500)])))
    assert "| a\\|b | 200 | 500 |" in md


def test_format_rejects_non_summary():
    with pytest.raises(TypeError):
        format_bundle_diff_md({"regressions": []})


@pytest.mark.parametrize("pct, error", [
    (True, TypeError), ("20", TypeError), (None, TypeError),
    (-1, ValueError), (math.inf, ValueError), (math.nan, ValueError),
])
def test_invalid_threshold(pct, error):
    with pytest.raises(error):
        diff_replay_bundles(baseline_bundle(), baseline_bundle(), p95_regression_pct=pct)


@pytest.mark.parametrize("bad, error", [
    ([], TypeError),
    ({"steps": "abc"}, TypeError),
    ({"steps": [1]}, TypeError),
    ({"steps": [step("")]}, ValueError),
    ({"steps": [step("a"), step("a")]}, ValueError),
    ({"steps": [step("a", status="200")]}, ValueError),
    ({"steps": [step("a", status=True)]}, ValueError),
    ({"steps": [step("a", latency=-1)]}, ValueError),
    ({"steps": [step("a", latency=math.nan)]}, ValueError),
    ({"steps": [step("a", latency=None)]}, ValueError),
    ({"steps": [step("a", verifier=1)]}, ValueError),
    ({"artifacts": ["x"]}, TypeError),
    ({"artifacts": {"x": ""}}, ValueError),
    ({"artifacts": {"": HASH_A}}, ValueError),
])
def test_malformed_bundles_rejected(bad, error):
    with pytest.raises(error):
        diff_replay_bundles(bad, baseline_bundle())
    with pytest.raises(error):
        diff_replay_bundles(baseline_bundle(), bad)


def test_inputs_are_not_mutated():
    base, candidate = baseline_bundle(), bundle([step("fetch", status=500)], {"report.json": HASH_C})
    snapshot = json.dumps([base, candidate], sort_keys=True)
    diff_replay_bundles(base, candidate)
    assert json.dumps([base, candidate], sort_keys=True) == snapshot
