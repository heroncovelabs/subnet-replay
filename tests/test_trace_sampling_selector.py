import copy

import pytest

from subnet_replay.trace_sampling_selector import (
    GallerySelection,
    SamplingPolicy,
    select_gallery_traces,
)


def _trace(trace_id, latency=100.0, size=1_000, outcome="accepted", failure_class=None, netuid=1, method="quote"):
    trace = {
        "trace_id": trace_id,
        "latency_ms": latency,
        "size_bytes": size,
        "outcome": outcome,
        "netuid": netuid,
        "method": method,
    }
    if failure_class is not None:
        trace["failure_class"] = failure_class
    return trace


def _corpus():
    traces = [_trace(f"ok-{i}", latency=100.0 + i, netuid=1 + i % 2) for i in range(20)]
    traces.append(_trace("slow", latency=9_000.0))
    traces += [_trace(f"timeout-{i}", outcome="failed", failure_class="timeout") for i in range(6)]
    traces.append(_trace("oom", outcome="failed", failure_class="oom"))
    return traces


def test_happy_path_covers_all_tiers():
    policy = SamplingPolicy(tail_quantile=0.95, max_outliers=1, representatives_per_stratum=2)
    result = select_gallery_traces(_corpus(), policy)
    assert isinstance(result, GallerySelection)
    assert result.reasons["slow"] == "outlier"
    assert result.reasons["oom"] == "rare_failure"
    assert not any(tid.startswith("timeout-") for tid in result.trace_ids)
    reps = [tid for tid, reason in result.reasons.items() if reason == "representative"]
    assert len(reps) == 4
    assert all(tid.startswith("ok-") for tid in reps)
    assert result.total_bytes == 1_000 * len(result.traces)
    assert result.skipped == ()


def test_selection_order_follows_tier_priority():
    result = select_gallery_traces(_corpus(), SamplingPolicy(tail_quantile=0.95, max_outliers=1))
    tiers = [result.reasons[tid] for tid in result.trace_ids]
    assert tiers == sorted(tiers, key=["outlier", "rare_failure", "representative"].index)


def test_deterministic_and_input_order_independent():
    policy = SamplingPolicy(seed="gallery", max_traces=6)
    first = select_gallery_traces(_corpus(), policy)
    second = select_gallery_traces(list(reversed(_corpus())), policy)
    assert first.trace_ids == second.trace_ids
    assert first == select_gallery_traces(_corpus(), policy)


def test_seed_changes_representative_choice():
    traces = [_trace(f"ok-{i:02d}") for i in range(40)]
    picks = {
        select_gallery_traces(traces, SamplingPolicy(seed=seed, max_outliers=0, representatives_per_stratum=1)).trace_ids
        for seed in range(5)
    }
    assert len(picks) > 1


def test_representatives_round_robin_across_strata():
    traces = [_trace(f"a-{i}", method="quote") for i in range(5)]
    traces += [_trace(f"b-{i}", method="score") for i in range(5)]
    policy = SamplingPolicy(max_outliers=0, representatives_per_stratum=3, max_traces=2)
    result = select_gallery_traces(traces, policy)
    assert sorted(tid[0] for tid in result.trace_ids) == ["a", "b"]


def test_representatives_limited_by_stratum_size():
    traces = [_trace("only-a", method="quote")] + [_trace(f"b-{i}", method="score") for i in range(4)]
    policy = SamplingPolicy(max_outliers=0, representatives_per_stratum=3)
    result = select_gallery_traces(traces, policy)
    assert "only-a" in result.trace_ids
    assert len(result.traces) == 4


def test_custom_stratum_fields():
    traces = [_trace(f"t-{i}", method="quote", netuid=i % 3) for i in range(9)]
    policy = SamplingPolicy(max_outliers=0, representatives_per_stratum=1, stratum_fields=("netuid",))
    result = select_gallery_traces(traces, policy)
    assert sorted(trace["netuid"] for trace in result.traces) == [0, 1, 2]


def test_outliers_capped_and_slowest_first():
    traces = [_trace(f"t-{i}", latency=float(i)) for i in range(100)]
    policy = SamplingPolicy(tail_quantile=0.9, max_outliers=3, representatives_per_stratum=0)
    result = select_gallery_traces(traces, policy)
    assert result.trace_ids == ("t-99", "t-98", "t-97")


def test_outlier_ties_broken_by_trace_id():
    traces = [_trace("b", latency=500.0), _trace("a", latency=500.0), _trace("c", latency=1.0)]
    policy = SamplingPolicy(tail_quantile=1.0, max_outliers=5, representatives_per_stratum=0)
    assert select_gallery_traces(traces, policy).trace_ids == ("a", "b")


def test_rare_failures_rarest_first_and_missing_class_is_unknown():
    traces = [
        _trace("net-1", outcome="failed", failure_class="network"),
        _trace("net-2", outcome="failed", failure_class="network"),
        _trace("bad-sig", outcome="failed", failure_class="bad_signature"),
        _trace("mystery", outcome="failed"),
        _trace("common-1", outcome="failed", failure_class="timeout"),
        _trace("common-2", outcome="failed", failure_class="timeout"),
        _trace("common-3", outcome="failed", failure_class="timeout"),
    ]
    policy = SamplingPolicy(max_outliers=0, rare_failure_max_count=2)
    result = select_gallery_traces(traces, policy)
    assert result.trace_ids[:2] == ("bad-sig", "mystery")
    assert result.trace_ids[2] in {"net-1", "net-2"}
    assert len(result.traces) == 3
    assert set(result.reasons.values()) == {"rare_failure"}


def test_rare_failure_threshold_zero_disables_tier():
    traces = [_trace("oom", outcome="failed", failure_class="oom")]
    policy = SamplingPolicy(max_outliers=0, rare_failure_max_count=0)
    assert select_gallery_traces(traces, policy).traces == ()


def test_byte_budget_skips_large_trace_but_keeps_smaller_ones():
    traces = [
        _trace("huge-slow", latency=10_000.0, size=900),
        _trace("small-a", size=100),
        _trace("small-b", size=100),
        _trace("small-c", size=100),
    ]
    policy = SamplingPolicy(tail_quantile=1.0, max_outliers=1, max_total_bytes=250, representatives_per_stratum=3)
    result = select_gallery_traces(traces, policy)
    assert "huge-slow" in result.skipped
    assert len(result.traces) == 2
    assert result.total_bytes == 200 <= policy.max_total_bytes


def test_max_traces_caps_selection_and_reports_skipped():
    policy = SamplingPolicy(tail_quantile=0.95, max_outliers=1, max_traces=2)
    result = select_gallery_traces(_corpus(), policy)
    assert result.trace_ids == ("slow", "oom")
    assert len(result.skipped) == 4


def test_zero_budgets_select_nothing():
    assert select_gallery_traces(_corpus(), SamplingPolicy(max_traces=0)).traces == ()
    assert select_gallery_traces(_corpus(), SamplingPolicy(max_total_bytes=0)).traces == ()


def test_unlimited_budgets():
    policy = SamplingPolicy(max_traces=None, max_total_bytes=None, representatives_per_stratum=100)
    result = select_gallery_traces(_corpus(), policy)
    accepted = [t for t in _corpus() if t["outcome"] == "accepted"]
    assert len([r for r in result.reasons.values() if r == "representative"]) + 1 == len(accepted)


def test_trace_in_multiple_tiers_is_selected_once():
    traces = [_trace("oom-slow", latency=5_000.0, outcome="failed", failure_class="oom"), _trace("ok")]
    policy = SamplingPolicy(tail_quantile=1.0)
    result = select_gallery_traces(traces, policy)
    assert result.trace_ids == ("oom-slow", "ok")
    assert result.reasons == {"oom-slow": "outlier", "ok": "representative"}


def test_empty_input_and_default_policy():
    result = select_gallery_traces([])
    assert result == GallerySelection((), {}, 0, ())


def test_inputs_not_mutated_and_outputs_are_copies():
    traces = _corpus()
    snapshot = copy.deepcopy(traces)
    result = select_gallery_traces(traces, SamplingPolicy())
    assert traces == snapshot
    result.traces[0]["latency_ms"] = -1
    assert traces == snapshot


def test_accepts_generators():
    result = select_gallery_traces((t for t in _corpus()), SamplingPolicy(max_traces=3))
    assert len(result.traces) == 3


@pytest.mark.parametrize(
    "bad, error",
    [
        ({"trace_id": ""}, ValueError),
        ({"latency_ms": -1.0}, ValueError),
        ({"latency_ms": float("nan")}, ValueError),
        ({"latency_ms": True}, ValueError),
        ({"size_bytes": 1.5}, ValueError),
        ({"size_bytes": -1}, ValueError),
        ({"outcome": None}, ValueError),
    ],
)
def test_invalid_trace_fields_rejected(bad, error):
    trace = _trace("t")
    trace.update(bad)
    with pytest.raises(error):
        select_gallery_traces([trace])


def test_duplicate_trace_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        select_gallery_traces([_trace("x"), _trace("x")])


@pytest.mark.parametrize("bad", ["traces", {"trace_id": "x"}, [["not", "a", "mapping"]]])
def test_non_mapping_inputs_rejected(bad):
    with pytest.raises(TypeError):
        select_gallery_traces(bad)


def test_policy_type_checked():
    with pytest.raises(TypeError):
        select_gallery_traces([], {"max_traces": 1})


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"max_traces": -1}, ValueError),
        ({"max_total_bytes": 1.0}, ValueError),
        ({"max_outliers": True}, ValueError),
        ({"rare_failure_max_count": -2}, ValueError),
        ({"representatives_per_stratum": None}, ValueError),
        ({"tail_quantile": 0}, ValueError),
        ({"tail_quantile": 1.5}, ValueError),
        ({"stratum_fields": "netuid"}, TypeError),
        ({"stratum_fields": ("netuid", 1)}, TypeError),
        ({"seed": 1.5}, TypeError),
    ],
)
def test_invalid_policy_rejected(kwargs, error):
    with pytest.raises(error):
        SamplingPolicy(**kwargs)


def test_policy_normalises_stratum_fields_to_tuple():
    assert SamplingPolicy(stratum_fields=["method"]).stratum_fields == ("method",)
