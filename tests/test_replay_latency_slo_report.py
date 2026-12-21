import math

import pytest

from subnet_replay.replay_latency_slo_report import (
    PERCENTILES,
    SIGNATURE,
    EnginePercentiles,
    build_latency_slo_report,
    render_latency_slo_report_md,
)


def _samples(tenant, latencies, parallelism=None):
    out = []
    for latency in latencies:
        sample = {"tenant": tenant, "latency_ms": latency}
        if parallelism is not None:
            sample["parallelism"] = parallelism
        out.append(sample)
    return out


ONE_TO_HUNDRED = list(range(1, 101))


def test_nearest_rank_percentiles_per_engine():
    report = build_latency_slo_report(
        _samples("public-repo-tenant", ONE_TO_HUNDRED),
        _samples("public-repo-tenant", [v * 2 for v in ONE_TO_HUNDRED]),
    )
    (group,) = report.groups
    assert group.tenant == "public-repo-tenant" and group.parallelism == 1
    assert group.baseline == EnginePercentiles(count=100, p50_ms=50.0, p95_ms=95.0, p99_ms=99.0)
    assert group.candidate == EnginePercentiles(count=100, p50_ms=100.0, p95_ms=190.0, p99_ms=198.0)
    assert group.delta_ms(99) == 99.0
    assert group.delta_pct(50) == 100.0
    assert group.regressed_percentiles == PERCENTILES
    assert group.status == "regressed"
    assert not report.passed


def test_small_sample_percentiles_are_observed_values():
    report = build_latency_slo_report(_samples("t", [3.0, 1.0, 2.0]), _samples("t", [5]))
    (group,) = report.groups
    assert (group.baseline.p50_ms, group.baseline.p95_ms, group.baseline.p99_ms) == (2.0, 3.0, 3.0)
    assert group.candidate.count == 1 and group.candidate.p99_ms == 5.0


def test_groups_by_tenant_and_parallelism_sorted():
    baseline = (
        _samples("private-repo", [10, 12], parallelism=8)
        + _samples("public-repo", [5, 6], parallelism=4)
        + _samples("private-repo", [4, 5], parallelism=2)
    )
    candidate = (
        _samples("public-repo", [5, 6], parallelism=4)
        + _samples("private-repo", [4, 5], parallelism=2)
        + _samples("private-repo", [10, 12], parallelism=8)
    )
    report = build_latency_slo_report(baseline, candidate)
    keys = [(g.tenant, g.parallelism) for g in report.groups]
    assert keys == [("private-repo", 2), ("private-repo", 8), ("public-repo", 4)]
    assert report.tenants == ("private-repo", "public-repo")
    assert report.passed
    assert all(g.status == "pass" for g in report.groups)


def test_order_independent_and_deterministic():
    baseline = _samples("a", [9, 1, 5, 7]) + _samples("b", [2, 4])
    candidate = _samples("b", [3, 1]) + _samples("a", [8, 2, 6, 4])
    first = build_latency_slo_report(baseline, candidate)
    second = build_latency_slo_report(list(reversed(baseline)), list(reversed(candidate)))
    assert first == second
    assert render_latency_slo_report_md(first) == render_latency_slo_report_md(second)


def test_regression_tolerance_boundary():
    baseline = _samples("t", [100])
    at_limit = build_latency_slo_report(baseline, _samples("t", [110]), max_regression_pct=10)
    assert at_limit.groups[0].status == "pass"
    over_limit = build_latency_slo_report(baseline, _samples("t", [110.5]), max_regression_pct=10)
    assert over_limit.groups[0].regressed_percentiles == (50, 95, 99)


def test_improvement_is_not_regression():
    report = build_latency_slo_report(_samples("t", [100, 200]), _samples("t", [50, 80]))
    group = report.groups[0]
    assert group.status == "pass"
    assert group.delta_pct(99) == -60.0


def test_zero_baseline_delta_pct_is_none_and_regresses():
    report = build_latency_slo_report(_samples("t", [0, 0]), _samples("t", [0, 1]))
    group = report.groups[0]
    assert group.delta_pct(50) is None
    assert group.regressed_percentiles == (95, 99)
    assert group.baseline.at(50) == 0.0


def test_slo_breach_takes_precedence():
    report = build_latency_slo_report(
        _samples("t", ONE_TO_HUNDRED),
        _samples("t", [v * 2 for v in ONE_TO_HUNDRED]),
        slo_ms={99: 150, 50: 200},
    )
    group = report.groups[0]
    assert report.slo_ms == ((50, 200.0), (99, 150.0))
    assert group.breached_percentiles == (99,)
    assert group.status == "slo_breach"


def test_slo_breach_without_regression():
    report = build_latency_slo_report(_samples("t", [40]), _samples("t", [40]), slo_ms={95: 30})
    group = report.groups[0]
    assert group.regressed_percentiles == ()
    assert group.status == "slo_breach"
    assert not report.passed


def test_render_markdown_table_and_signature():
    report = build_latency_slo_report(
        _samples("public-repo", [1, 2], parallelism=4),
        _samples("public-repo", [1, 4], parallelism=4),
        slo_ms={99: 10},
    )
    text = render_latency_slo_report_md(report)
    lines = text.splitlines()
    assert lines[0] == "# Parallel write latency SLO report"
    assert "Graded verdict: **FAIL** (regression tolerance 10.00%)" in lines
    assert "Candidate SLO ceilings: p99 <= 10.000 ms" in lines
    row = next(line for line in lines if line.startswith("| public-repo"))
    assert row == (
        "| public-repo | 4 | 2/2 | 1.000 | 1.000 | +0.00% | 2.000 | 4.000 | +100.00%"
        " | 2.000 | 4.000 | +100.00% | regressed |"
    )
    assert text.endswith(f"{SIGNATURE}\n")
    assert SIGNATURE == "The Ormas team"


def test_render_zero_baseline_and_pass_verdict():
    report = build_latency_slo_report(_samples("t", [0]), _samples("t", [0]))
    text = render_latency_slo_report_md(report)
    assert "Graded verdict: **PASS**" in text
    assert "n/a" in text
    assert "SLO ceilings" not in text


def test_engine_percentiles_rejects_unknown_percentile():
    with pytest.raises(ValueError, match="unsupported percentile"):
        EnginePercentiles(1, 1.0, 1.0, 1.0).at(90)


def test_mismatched_groups_rejected():
    with pytest.raises(ValueError, match=r"missing from candidate: b@1; missing from baseline: c@2"):
        build_latency_slo_report(
            _samples("a", [1]) + _samples("b", [1]),
            _samples("a", [1]) + _samples("c", [1], parallelism=2),
        )


@pytest.mark.parametrize("samples", [None, "tenant", b"x", {"tenant": "t"}])
def test_non_iterable_samples_rejected(samples):
    with pytest.raises(TypeError, match="baseline samples"):
        build_latency_slo_report(samples, _samples("t", [1]))


def test_non_mapping_sample_rejected():
    with pytest.raises(TypeError, match="candidate sample 1: must be a mapping"):
        build_latency_slo_report(_samples("t", [1]), [{"tenant": "t", "latency_ms": 1}, 5])


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_empty_side_rejected(side):
    sides = {"baseline": _samples("t", [1]), "candidate": _samples("t", [1])}
    sides[side] = []
    with pytest.raises(ValueError, match=f"{side} samples must not be empty"):
        build_latency_slo_report(sides["baseline"], sides["candidate"])


@pytest.mark.parametrize(
    ("sample", "message"),
    [
        ({"latency_ms": 1}, "tenant must be a non-empty string"),
        ({"tenant": "  ", "latency_ms": 1}, "tenant must be a non-empty string"),
        ({"tenant": 7, "latency_ms": 1}, "tenant must be a non-empty string"),
        ({"tenant": "t"}, "missing required field 'latency_ms'"),
        ({"tenant": "t", "latency_ms": "1"}, "latency_ms must be a number"),
        ({"tenant": "t", "latency_ms": True}, "latency_ms must be a number"),
        ({"tenant": "t", "latency_ms": -1}, "finite and non-negative"),
        ({"tenant": "t", "latency_ms": math.nan}, "finite and non-negative"),
        ({"tenant": "t", "latency_ms": math.inf}, "finite and non-negative"),
        ({"tenant": "t", "latency_ms": 1, "parallelism": 0}, "parallelism must be a positive int"),
        ({"tenant": "t", "latency_ms": 1, "parallelism": 2.0}, "parallelism must be a positive int"),
        ({"tenant": "t", "latency_ms": 1, "parallelism": True}, "parallelism must be a positive int"),
    ],
)
def test_malformed_sample_rejected(sample, message):
    with pytest.raises(ValueError, match=message):
        build_latency_slo_report([sample], _samples("t", [1]))


@pytest.mark.parametrize("tolerance", [-1, math.nan, math.inf, True, "10"])
def test_invalid_tolerance_rejected(tolerance):
    with pytest.raises(ValueError, match="max_regression_pct"):
        build_latency_slo_report(_samples("t", [1]), _samples("t", [1]), max_regression_pct=tolerance)


@pytest.mark.parametrize(
    ("slo", "message"),
    [
        ({90: 10}, "percentile must be one of"),
        ({True: 10}, "percentile must be one of"),
        ({99: 0}, "finite and positive"),
        ({99: math.inf}, "finite and positive"),
        ({99: "10"}, "must be a number"),
    ],
)
def test_invalid_slo_rejected(slo, message):
    with pytest.raises(ValueError, match=message):
        build_latency_slo_report(_samples("t", [1]), _samples("t", [1]), slo_ms=slo)


def test_non_mapping_slo_rejected():
    with pytest.raises(TypeError, match="slo_ms must be a mapping"):
        build_latency_slo_report(_samples("t", [1]), _samples("t", [1]), slo_ms=[(99, 10)])
