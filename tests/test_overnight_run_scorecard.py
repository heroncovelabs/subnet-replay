from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay.overnight_run_scorecard import (
    SIGNATURE,
    AnomalySummary,
    TierSpend,
    build_scorecard,
    render_scorecard_markdown,
)

WINDOW = {"window_start_s": 0, "window_end_s": 28_800}


def jobs():
    return [
        {"job_id": "j1", "tier": "Graded", "repo": "public", "status": "accepted", "settled_usd": "1.25"},
        {"job_id": "j2", "tier": "Graded", "repo": "private", "status": "accepted", "settled_usd": 0.1},
        {"job_id": "j3", "tier": "Graded", "repo": "private", "status": "rejected", "settled_usd": Decimal("0.2")},
        SimpleNamespace(job_id="j4", tier="Standard", repo="public", status="failed", settled_usd=0),
        {"job_id": "j5", "tier": "Standard", "repo": "public", "status": "accepted", "settled_usd": 2},
    ]


def anomalies():
    return [
        {"kind": "retry_storm", "severity": "warning", "detail": "private repo job retried 4x"},
        SimpleNamespace(kind="settle_lag", severity="critical", detail="settlement over 30 min"),
        {"kind": "slow_queue", "severity": "info"},
    ]


def scorecard(items=None, **overrides):
    kwargs = {"run_id": "night-01", **WINDOW, "outages": [(100, 400), (300, 700)], "anomalies": anomalies()}
    kwargs.update(overrides)
    return build_scorecard(jobs() if items is None else items, **kwargs)


def test_counts_and_acceptance():
    card = scorecard()
    assert card.status_counts == (("accepted", 3), ("rejected", 1), ("failed", 1))
    assert card.total_jobs == 5
    assert card.accepted == 3
    assert card.acceptance_rate == pytest.approx(0.6)
    assert card.accepted_by_repo == (("public repo", 2), ("private repo", 1))


def test_settled_spend_by_tier_is_exact_and_sorted():
    card = scorecard()
    assert card.tiers == (
        TierSpend("Graded", 3, 2, Decimal("1.55")),
        TierSpend("Standard", 2, 1, Decimal("2")),
    )
    assert card.total_settled_usd == Decimal("3.55")


def test_anomalies_sorted_by_severity_then_kind():
    card = scorecard()
    assert card.anomalies == (
        AnomalySummary("settle_lag", "critical", "settlement over 30 min"),
        AnomalySummary("retry_storm", "warning", "private repo job retried 4x"),
        AnomalySummary("slow_queue", "info", ""),
    )
    assert card.anomaly_counts == (("critical", 1), ("warning", 1), ("info", 1))


def test_uptime_merges_overlapping_outages():
    card = scorecard()
    assert card.window_s == 28_800
    assert card.downtime_s == 600
    assert card.uptime_ratio == pytest.approx(1 - 600 / 28_800)


def test_uptime_clips_outages_to_window():
    card = scorecard(outages=[(-50, 50), (28_700, 30_000), (40_000, 41_000), (10, 10)])
    assert card.downtime_s == 150


def test_uptime_handles_nested_outages():
    card = scorecard(outages=[(0, 1000), (100, 200)])
    assert card.downtime_s == 1000


def test_full_outage_is_zero_uptime():
    card = scorecard(outages=[(0, 28_800)])
    assert card.uptime_ratio == 0.0


def test_empty_run():
    card = build_scorecard([], run_id="night-02", **WINDOW)
    assert card.total_jobs == 0
    assert card.acceptance_rate is None
    assert card.tiers == ()
    assert card.total_settled_usd == 0
    assert card.anomalies == ()
    assert card.uptime_ratio == 1.0
    text = render_scorecard_markdown(card)
    assert "- **Acceptance rate:** n/a" in text
    assert "No jobs were recorded." in text
    assert "No anomalies were recorded." in text
    assert "- **Anomalies:** 0\n" in text


def test_settled_spend_defaults_to_zero():
    card = build_scorecard([{"job_id": "a", "tier": "Graded", "repo": "public", "status": "rejected"}], run_id="r", **WINDOW)
    assert card.tiers == (TierSpend("Graded", 1, 0, Decimal(0)),)


def test_render_markdown():
    text = render_scorecard_markdown(scorecard())
    assert text == (
        "## Overnight Graded pipeline scorecard: `night-01`\n"
        "\n"
        "- **Accepted:** 3 of 5 jobs (3 accepted, 1 rejected, 1 failed)\n"
        "- **Acceptance rate:** 60.00%\n"
        "- **Accepted by repo:** public repo 2, private repo 1\n"
        "- **Settled spend:** 3.55 USD\n"
        "- **Uptime:** 97.92% (downtime 600.00 s of 28800.00 s)\n"
        "- **Anomalies:** 3 (1 critical, 1 warning, 1 info)\n"
        "\n"
        "### Settled spend by tier\n"
        "\n"
        "| Tier | Jobs | Accepted | Settled (USD) |\n"
        "|---|---:|---:|---:|\n"
        "| Graded | 3 | 2 | 1.55 |\n"
        "| Standard | 2 | 1 | 2 |\n"
        "\n"
        "### Anomalies\n"
        "\n"
        "| Severity | Kind | Detail |\n"
        "|---|---|---|\n"
        "| critical | settle_lag | settlement over 30 min |\n"
        "| warning | retry_storm | private repo job retried 4x |\n"
        "| info | slow_queue | - |\n"
        "\n"
        "-- The Ormas team\n"
    )
    assert text.endswith(f"-- {SIGNATURE}\n")


def test_render_is_deterministic_regardless_of_input_order():
    first = render_scorecard_markdown(scorecard())
    second = render_scorecard_markdown(
        scorecard(list(reversed(jobs())), anomalies=list(reversed(anomalies())), outages=[(300, 700), (100, 400)])
    )
    assert first == second


def test_render_escapes_markdown_and_control_characters():
    items = [{"job_id": "x", "tier": "a|b", "repo": "public", "status": "accepted"}]
    found = [{"kind": "odd\x1b[31m", "severity": "info", "detail": "pipe | here"}]
    text = render_scorecard_markdown(build_scorecard(items, run_id="r`1", anomalies=found, **WINDOW))
    assert "`r'1`" in text
    assert "| a\\|b |" in text
    assert "odd?[31m" in text and "\x1b" not in text
    assert "pipe \\| here" in text


@pytest.mark.parametrize(
    "change, error",
    [
        ({"job_id": ""}, ValueError),
        ({"job_id": 7}, ValueError),
        ({"tier": "  "}, ValueError),
        ({"repo": "internal"}, ValueError),
        ({"status": "pending"}, ValueError),
        ({"settled_usd": "-1"}, ValueError),
        ({"settled_usd": "abc"}, ValueError),
        ({"settled_usd": float("nan")}, ValueError),
        ({"settled_usd": "Infinity"}, ValueError),
        ({"settled_usd": True}, TypeError),
        ({"settled_usd": [1]}, TypeError),
    ],
)
def test_invalid_job_fields(change, error):
    job = {"job_id": "a", "tier": "Graded", "repo": "public", "status": "accepted", **change}
    with pytest.raises(error):
        build_scorecard([job], run_id="r", **WINDOW)


@pytest.mark.parametrize("missing", ["job_id", "tier", "repo", "status"])
def test_missing_job_field(missing):
    job = {"job_id": "a", "tier": "Graded", "repo": "public", "status": "accepted"}
    del job[missing]
    with pytest.raises(ValueError, match=missing):
        build_scorecard([job], run_id="r", **WINDOW)


def test_duplicate_job_id_rejected():
    job = {"job_id": "a", "tier": "Graded", "repo": "public", "status": "accepted"}
    with pytest.raises(ValueError, match="duplicate"):
        build_scorecard([job, dict(job)], run_id="r", **WINDOW)


@pytest.mark.parametrize(
    "anomaly, error",
    [
        ({"severity": "info"}, ValueError),
        ({"kind": "", "severity": "info"}, ValueError),
        ({"kind": "k", "severity": "fatal"}, ValueError),
        ({"kind": "k"}, ValueError),
        ({"kind": "k", "severity": "info", "detail": 3}, TypeError),
    ],
)
def test_invalid_anomalies(anomaly, error):
    with pytest.raises(error):
        build_scorecard([], run_id="r", anomalies=[anomaly], **WINDOW)


@pytest.mark.parametrize(
    "outage, error",
    [
        ((5, 1), ValueError),
        ((0, float("inf")), ValueError),
        (("0", 10), TypeError),
        ((True, 10), TypeError),
        ((1, 2, 3), TypeError),
        ("ab", TypeError),
        (5, TypeError),
    ],
)
def test_invalid_outages(outage, error):
    with pytest.raises(error):
        build_scorecard([], run_id="r", outages=[outage], **WINDOW)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"run_id": ""}, ValueError),
        ({"run_id": None}, ValueError),
        ({"window_end_s": 0}, ValueError),
        ({"window_end_s": -5}, ValueError),
        ({"window_start_s": float("nan")}, ValueError),
        ({"window_start_s": "0"}, TypeError),
        ({"outages": None}, TypeError),
        ({"anomalies": {"kind": "k"}}, TypeError),
    ],
)
def test_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        build_scorecard([], **{"run_id": "r", **WINDOW, **kwargs})


@pytest.mark.parametrize("bad", [None, "jobs", {"job_id": "a"}, 42])
def test_jobs_must_be_iterable(bad):
    with pytest.raises(TypeError):
        build_scorecard(bad, run_id="r", **WINDOW)
