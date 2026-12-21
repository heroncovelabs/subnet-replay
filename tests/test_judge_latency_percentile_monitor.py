import math

import pytest

from subnet_replay.judge_latency_percentile_monitor import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    TurnaroundBudget,
    monitor_judge_turnaround,
)


def _sample(queue, turnaround_ms, enqueued_at_ms=1_000.0):
    return {"queue": queue, "enqueued_at_ms": enqueued_at_ms, "graded_at_ms": enqueued_at_ms + turnaround_ms}


def _hundred(queue):
    return [_sample(queue, float(ms)) for ms in range(1, 101)]


def test_nearest_rank_percentiles_per_queue():
    samples = _hundred(PUBLIC_REPO) + [_sample(PRIVATE_REPO, ms) for ms in (40, 10, 30, 20)]
    report = monitor_judge_turnaround(samples)
    assert report.sample_count == 104
    public = report.queue(PUBLIC_REPO)
    assert (public.count, public.p50_ms, public.p90_ms, public.p99_ms) == (100, 50.0, 90.0, 99.0)
    private = report.queue(PRIVATE_REPO)
    assert (private.count, private.p50_ms, private.p90_ms, private.p99_ms) == (4, 20.0, 40.0, 40.0)


def test_queues_always_reported_in_fixed_order_and_empty_queue_has_none():
    report = monitor_judge_turnaround([_sample(PRIVATE_REPO, 5)])
    assert [queue.queue for queue in report.queues] == [PUBLIC_REPO, PRIVATE_REPO]
    public = report.queue(PUBLIC_REPO)
    assert public.count == 0
    assert (public.p50_ms, public.p90_ms, public.p99_ms) == (None, None, None)
    assert public.breaches == ()


def test_empty_input_yields_empty_healthy_report():
    report = monitor_judge_turnaround([])
    assert report.sample_count == 0
    assert report.healthy
    assert all(queue.count == 0 for queue in report.queues)


def test_order_independent_and_accepts_generators():
    samples = _hundred(PUBLIC_REPO) + _hundred(PRIVATE_REPO)
    forward = monitor_judge_turnaround(samples)
    backward = monitor_judge_turnaround(sample for sample in reversed(samples))
    assert forward == backward


def test_turnaround_uses_timestamp_difference_and_ignores_extra_keys():
    sample = {"queue": PUBLIC_REPO, "enqueued_at_ms": 500, "graded_at_ms": 1_250, "note": "x"}
    report = monitor_judge_turnaround([sample])
    assert report.queue(PUBLIC_REPO).p50_ms == 750.0


def test_zero_turnaround_is_allowed():
    report = monitor_judge_turnaround([_sample(PUBLIC_REPO, 0)])
    assert report.queue(PUBLIC_REPO).p99_ms == 0.0


def test_budget_breaches_are_reported_per_queue():
    samples = _hundred(PUBLIC_REPO) + _hundred(PRIVATE_REPO)
    budgets = {
        PUBLIC_REPO: TurnaroundBudget(p50_ms=60, p90_ms=95, p99_ms=100),
        PRIVATE_REPO: TurnaroundBudget(p50_ms=40, p90_ms=95, p99_ms=98),
    }
    report = monitor_judge_turnaround(samples, budgets)
    assert report.queue(PUBLIC_REPO).breaches == ()
    assert report.queue(PRIVATE_REPO).breaches == ("p50", "p99")
    assert not report.healthy


def test_budget_equal_to_observed_is_not_a_breach():
    report = monitor_judge_turnaround(
        _hundred(PUBLIC_REPO), {PUBLIC_REPO: TurnaroundBudget(50, 90, 99)}
    )
    assert report.healthy


def test_budget_for_empty_queue_never_breaches():
    report = monitor_judge_turnaround([], {PRIVATE_REPO: TurnaroundBudget(1, 1, 1)})
    assert report.healthy


def test_render_uses_queue_terminology_and_signature():
    samples = _hundred(PUBLIC_REPO)
    report = monitor_judge_turnaround(samples, {PUBLIC_REPO: TurnaroundBudget(10, 90, 99)})
    assert report.render() == "\n".join(
        [
            "Graded judge turnaround (p50 / p90 / p99, ms)",
            "- public repo: n=100 p50=50 p90=90 p99=99 [BREACH p50]",
            "- private repo: no samples",
            "-- The Ormas team",
        ]
    )


def test_labels():
    report = monitor_judge_turnaround([])
    assert [queue.label for queue in report.queues] == ["public repo", "private repo"]


def test_unknown_queue_lookup_raises_key_error():
    with pytest.raises(KeyError):
        monitor_judge_turnaround([]).queue("internal")


@pytest.mark.parametrize("samples", [None, "abc", b"abc", {"queue": PUBLIC_REPO}])
def test_rejects_non_iterable_samples(samples):
    with pytest.raises(TypeError):
        monitor_judge_turnaround(samples)


def test_rejects_non_mapping_sample():
    with pytest.raises(TypeError, match="sample 0"):
        monitor_judge_turnaround([(PUBLIC_REPO, 1, 2)])


@pytest.mark.parametrize("queue", [None, "", "public repo", "PUBLIC_REPO", 1])
def test_rejects_unknown_queue(queue):
    with pytest.raises(ValueError, match="queue"):
        monitor_judge_turnaround([{"queue": queue, "enqueued_at_ms": 0, "graded_at_ms": 1}])


@pytest.mark.parametrize("missing", ["enqueued_at_ms", "graded_at_ms"])
def test_rejects_missing_timestamp(missing):
    sample = _sample(PUBLIC_REPO, 1)
    del sample[missing]
    with pytest.raises(ValueError, match=missing):
        monitor_judge_turnaround([sample])


@pytest.mark.parametrize("value", [True, "10", None, math.nan, math.inf, -1])
def test_rejects_invalid_timestamp(value):
    sample = {"queue": PRIVATE_REPO, "enqueued_at_ms": value, "graded_at_ms": 10}
    with pytest.raises(ValueError, match="enqueued_at_ms"):
        monitor_judge_turnaround([sample])


def test_rejects_graded_before_enqueued():
    sample = {"queue": PUBLIC_REPO, "enqueued_at_ms": 10, "graded_at_ms": 9}
    with pytest.raises(ValueError, match="must not precede"):
        monitor_judge_turnaround([sample])


def test_error_reports_sample_index():
    samples = [_sample(PUBLIC_REPO, 1), {"queue": "other"}]
    with pytest.raises(ValueError, match="sample 1"):
        monitor_judge_turnaround(samples)


@pytest.mark.parametrize(
    "limits",
    [(0, 1, 2), (-1, 1, 2), (1, math.inf, 2), (math.nan, 1, 2), (True, 1, 2), ("1", 2, 3), (5, 4, 6), (1, 5, 4)],
)
def test_rejects_invalid_budget(limits):
    with pytest.raises(ValueError):
        TurnaroundBudget(*limits)


def test_rejects_malformed_budgets_mapping():
    with pytest.raises(TypeError):
        monitor_judge_turnaround([], [TurnaroundBudget(1, 2, 3)])
    with pytest.raises(TypeError):
        monitor_judge_turnaround([], {PUBLIC_REPO: (1, 2, 3)})
    with pytest.raises(ValueError):
        monitor_judge_turnaround([], {"internal": TurnaroundBudget(1, 2, 3)})
