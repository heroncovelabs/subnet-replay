import math
from types import SimpleNamespace

import pytest

from subnet_replay.multi_worker_throughput_curve import (
    WORKER_COUNTS,
    ThroughputCurve,
    build_throughput_curve,
)

UID = 76


def _run(workers, jobs, seconds=3600, **extra):
    return {"worker_count": workers, "accepted_jobs": jobs, "elapsed_seconds": seconds, **extra}


def _linear_runs():
    return [_run(1, 10), _run(2, 20), _run(3, 30), _run(5, 50)]


def test_worker_counts_are_fixed():
    assert WORKER_COUNTS == (1, 2, 3, 5)


def test_perfect_linear_scaling():
    curve = build_throughput_curve(UID, _linear_runs())
    assert isinstance(curve, ThroughputCurve)
    assert curve.subnet_uid == UID
    assert [p.worker_count for p in curve.points] == [1, 2, 3, 5]
    for point in curve.points:
        assert point.jobs_per_hour == 10.0 * point.worker_count
        assert point.jobs_per_worker_hour == 10.0
        assert point.speedup == float(point.worker_count)
        assert point.efficiency == 1.0
    assert curve.min_efficiency == 1.0
    assert curve.peak_point.worker_count == 5


def test_superlinear_scaling_metrics():
    runs = [_run(1, 12), _run(2, 18, 1800), _run(3, 27, 1800), _run(5, 30, 1200)]
    curve = build_throughput_curve(UID, runs)
    two = curve.point(2)
    assert two.jobs_per_hour == 36.0
    assert two.speedup == 3.0
    assert two.efficiency == 1.5
    three = curve.point(3)
    assert three.jobs_per_hour == 54.0
    assert three.jobs_per_worker_hour == 18.0
    assert math.isclose(three.efficiency, 1.5)
    five = curve.point(5)
    assert five.jobs_per_hour == 90.0
    assert five.speedup == 7.5
    assert five.efficiency == 1.5
    assert curve.min_efficiency == 1.0
    assert curve.peak_point.worker_count == 5


def test_degrading_scaling_and_peak_point():
    runs = [_run(1, 10), _run(2, 16), _run(3, 18), _run(5, 15)]
    curve = build_throughput_curve(UID, runs)
    assert curve.point(2).efficiency == 0.8
    assert curve.point(3).efficiency == pytest.approx(0.6)
    assert curve.point(5).efficiency == 0.3
    assert curve.min_efficiency == 0.3
    assert curve.peak_point.worker_count == 3


def test_peak_point_tie_prefers_fewer_workers():
    runs = [_run(1, 10), _run(2, 20), _run(3, 20), _run(5, 20)]
    assert build_throughput_curve(UID, runs).peak_point.worker_count == 2


def test_runs_with_same_worker_count_are_pooled():
    runs = _linear_runs() + [_run(2, 10, 3600)]
    point = build_throughput_curve(UID, runs).point(2)
    assert point.run_count == 2
    assert point.accepted_jobs == 30
    assert point.elapsed_seconds == 7200.0
    assert point.jobs_per_hour == 15.0
    assert point.efficiency == 0.75


def test_result_is_order_independent():
    runs = _linear_runs() + [_run(3, 7, 900), _run(5, 1, 60)]
    forward = build_throughput_curve(UID, runs)
    backward = build_throughput_curve(UID, list(reversed(runs)))
    assert forward == backward
    assert forward.to_dict() == backward.to_dict()


def test_accepts_objects_generators_and_matching_uid():
    runs = (SimpleNamespace(worker_count=n, accepted_jobs=n * 4, elapsed_seconds=3600.0, subnet_uid=UID)
            for n in WORKER_COUNTS)
    curve = build_throughput_curve(UID, runs)
    assert curve.point(1).jobs_per_hour == 4.0
    assert curve.min_efficiency == 1.0


def test_none_uid_and_extra_keys_are_ignored():
    runs = [_run(n, n, subnet_uid=None, note="public repo replay") for n in WORKER_COUNTS]
    curve = build_throughput_curve(UID, runs)
    assert "note" not in curve.to_dict()["points"][0]


def test_zero_accepted_beyond_baseline_is_allowed():
    runs = [_run(1, 10), _run(2, 0), _run(3, 30), _run(5, 50)]
    point = build_throughput_curve(UID, runs).point(2)
    assert point.jobs_per_hour == 0.0
    assert point.efficiency == 0.0


def test_to_dict_shape():
    data = build_throughput_curve(UID, _linear_runs()).to_dict()
    assert list(data) == ["subnet_uid", "points", "peak_worker_count", "min_efficiency"]
    assert data["subnet_uid"] == UID
    assert data["peak_worker_count"] == 5
    assert data["points"][0] == {
        "worker_count": 1,
        "run_count": 1,
        "accepted_jobs": 10,
        "elapsed_seconds": 3600.0,
        "jobs_per_hour": 10.0,
        "jobs_per_worker_hour": 10.0,
        "speedup": 1.0,
        "efficiency": 1.0,
    }


def test_point_lookup_unknown_worker_count():
    curve = build_throughput_curve(UID, _linear_runs())
    with pytest.raises(KeyError):
        curve.point(4)


@pytest.mark.parametrize("uid", [True, "76", 7.0, None])
def test_rejects_non_int_uid(uid):
    with pytest.raises(TypeError, match="subnet_uid"):
        build_throughput_curve(uid, _linear_runs())


def test_rejects_negative_uid():
    with pytest.raises(ValueError, match="subnet_uid"):
        build_throughput_curve(-1, _linear_runs())


@pytest.mark.parametrize("runs", [None, "runs", b"runs", {"worker_count": 1}, 42])
def test_rejects_non_iterable_runs(runs):
    with pytest.raises(TypeError, match="runs must be"):
        build_throughput_curve(UID, runs)


@pytest.mark.parametrize("run", [None, "run", 3, 1.5])
def test_rejects_scalar_runs(run):
    with pytest.raises(TypeError, match="run 0 must be a mapping or object"):
        build_throughput_curve(UID, [run])


def test_rejects_empty_runs():
    with pytest.raises(ValueError, match="missing runs for worker counts: 1, 2, 3, 5"):
        build_throughput_curve(UID, [])


def test_rejects_missing_worker_count():
    runs = [r for r in _linear_runs() if r["worker_count"] != 3]
    with pytest.raises(ValueError, match="missing runs for worker counts: 3$"):
        build_throughput_curve(UID, runs)


@pytest.mark.parametrize("field", ["worker_count", "accepted_jobs", "elapsed_seconds"])
def test_rejects_missing_fields(field):
    run = _run(1, 10)
    del run[field]
    with pytest.raises(ValueError, match=f"run 0: missing '{field}'"):
        build_throughput_curve(UID, [run])


@pytest.mark.parametrize("workers", [0, 4, 6, -1, True, 2.0, "2"])
def test_rejects_bad_worker_count(workers):
    with pytest.raises(ValueError, match="worker_count"):
        build_throughput_curve(UID, [_run(workers, 1)])


@pytest.mark.parametrize("jobs", [-1, True, 1.5, "3"])
def test_rejects_bad_accepted_jobs(jobs):
    with pytest.raises(ValueError, match="accepted_jobs"):
        build_throughput_curve(UID, [_run(1, jobs)])


@pytest.mark.parametrize("seconds", [0, -5, math.inf, math.nan, True, "60"])
def test_rejects_bad_elapsed_seconds(seconds):
    with pytest.raises(ValueError, match="elapsed_seconds"):
        build_throughput_curve(UID, [_run(1, 1, seconds)])


@pytest.mark.parametrize("uid", [77, True, "76"])
def test_rejects_foreign_or_malformed_run_uid(uid):
    runs = _linear_runs()
    runs[2]["subnet_uid"] = uid
    with pytest.raises(ValueError, match="run 2: subnet_uid"):
        build_throughput_curve(UID, runs)


def test_rejects_zero_baseline():
    runs = [_run(1, 0), _run(2, 20), _run(3, 30), _run(5, 50)]
    with pytest.raises(ValueError, match="baseline"):
        build_throughput_curve(UID, runs)


def test_error_messages_do_not_leak_extra_fields():
    run = _run(4, 1, note="private repo secret")
    with pytest.raises(ValueError) as excinfo:
        build_throughput_curve(UID, [run])
    assert "private repo" not in str(excinfo.value)
