import dataclasses
import random
from types import SimpleNamespace

import pytest

from subnet_replay.write_skew_invariant_checker import (
    WriteSkewReport,
    WriteSkewViolation,
    check_write_skew,
)


def _event(seq, org_id, job_id, op="start"):
    return {"seq": seq, "org_id": org_id, "job_id": job_id, "op": op}


def _skewed_histories():
    # Both workers read one active job for "public-repo-org" (limit 2) and admit.
    return {
        "worker-a": [
            _event(0, "public-repo-org", "j1"),
            _event(2, "public-repo-org", "j2"),
            _event(5, "public-repo-org", "j2", "finish"),
        ],
        "worker-b": [
            _event(3, "public-repo-org", "j3"),
            _event(4, "private-repo-org", "j4"),
        ],
    }


_LIMITS = {"public-repo-org": 2, "private-repo-org": 1}


def test_serial_history_within_limit_is_ok():
    histories = {
        "worker-a": [
            _event(0, "public-repo-org", "j1"),
            _event(1, "public-repo-org", "j2"),
            _event(2, "public-repo-org", "j1", "finish"),
            _event(3, "public-repo-org", "j3"),
        ]
    }
    report = check_write_skew(histories, _LIMITS)
    assert report.ok
    assert report.violations == ()
    assert report.peak_active == (("private-repo-org", 0), ("public-repo-org", 2))


def test_parallel_admissions_are_reported_as_write_skew():
    report = check_write_skew(_skewed_histories(), _LIMITS)
    assert not report.ok
    assert report.violations == (
        WriteSkewViolation(
            kind="write_skew",
            seq=3,
            history_id="worker-b",
            org_id="public-repo-org",
            job_id="j3",
            active_count=3,
            max_concurrent_jobs=2,
            histories=("worker-a", "worker-b"),
        ),
    )
    assert dict(report.peak_active) == {"public-repo-org": 3, "private-repo-org": 1}


def test_single_history_overrun_is_not_write_skew():
    histories = {
        "worker-a": [_event(0, "private-repo-org", "j1"), _event(1, "private-repo-org", "j2")],
        "worker-b": [_event(2, "public-repo-org", "j3")],
    }
    (violation,) = check_write_skew(histories, _LIMITS).violations
    assert violation.kind == "overrun"
    assert violation.histories == ("worker-a",)
    assert (violation.active_count, violation.max_concurrent_jobs) == (2, 1)


def test_every_start_above_limit_is_reported_in_seq_order():
    histories = {
        "w2": [_event(1, "private-repo-org", "b"), _event(3, "private-repo-org", "d")],
        "w1": [_event(0, "private-repo-org", "a"), _event(2, "private-repo-org", "c")],
    }
    report = check_write_skew(histories, _LIMITS)
    assert [(v.seq, v.active_count) for v in report.violations] == [(1, 2), (2, 3), (3, 4)]
    assert all(v.kind == "write_skew" for v in report.violations)


def test_finishing_frees_capacity_for_other_histories():
    histories = {
        "w1": [_event(0, "private-repo-org", "a"), _event(1, "private-repo-org", "a", "finish")],
        "w2": [_event(2, "private-repo-org", "b")],
    }
    assert check_write_skew(histories, _LIMITS).ok


def test_job_id_may_restart_after_finish():
    histories = {
        "w1": [
            _event(0, "private-repo-org", "a"),
            _event(1, "private-repo-org", "a", "finish"),
            _event(2, "private-repo-org", "a"),
        ]
    }
    assert check_write_skew(histories, _LIMITS).ok


def test_zero_limit_rejects_any_start():
    (violation,) = check_write_skew(
        {"w1": [_event(0, "graded-org", "a")]}, {"graded-org": 0}
    ).violations
    assert violation.kind == "overrun"
    assert violation.active_count == 1


def test_orgs_are_counted_independently():
    histories = {
        "w1": [_event(0, "public-repo-org", "a"), _event(1, "private-repo-org", "a")],
        "w2": [_event(2, "public-repo-org", "b")],
    }
    assert check_write_skew(histories, _LIMITS).ok


def test_empty_inputs_yield_empty_report():
    report = check_write_skew({}, {})
    assert report.ok
    assert report.peak_active == ()
    assert check_write_skew({"w1": []}, {"graded-org": 3}).peak_active == (("graded-org", 0),)


def test_report_is_independent_of_history_and_limit_order():
    expected = check_write_skew(_skewed_histories(), _LIMITS)
    rng = random.Random(1729)
    for _ in range(20):
        items = list(_skewed_histories().items())
        rng.shuffle(items)
        limit_items = list(_LIMITS.items())
        rng.shuffle(limit_items)
        assert check_write_skew(dict(items), dict(limit_items)) == expected


def test_accepts_object_events_and_generators():
    histories = {
        "w1": (SimpleNamespace(**e) for e in _skewed_histories()["worker-a"]),
        "w2": iter(_skewed_histories()["worker-b"]),
    }
    report = check_write_skew(histories, _LIMITS)
    assert report.violations[0].histories == ("w1", "w2")


def test_to_dict_has_fixed_shape():
    payload = check_write_skew(_skewed_histories(), _LIMITS).to_dict()
    assert list(payload) == ["ok", "violations", "peak_active"]
    assert payload["ok"] is False
    assert payload["peak_active"] == {"private-repo-org": 1, "public-repo-org": 3}
    assert payload["violations"] == [
        {
            "kind": "write_skew",
            "seq": 3,
            "history_id": "worker-b",
            "org_id": "public-repo-org",
            "job_id": "j3",
            "active_count": 3,
            "max_concurrent_jobs": 2,
            "histories": ["worker-a", "worker-b"],
        }
    ]


def test_results_are_frozen():
    report = check_write_skew(_skewed_histories(), _LIMITS)
    assert isinstance(report, WriteSkewReport)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.violations[0].seq = 9


@pytest.mark.parametrize("histories", [None, [], "w1", 3])
def test_non_mapping_histories_raise_type_error(histories):
    with pytest.raises(TypeError, match="histories must be a mapping"):
        check_write_skew(histories, _LIMITS)


@pytest.mark.parametrize("limits", [None, [], "graded-org"])
def test_non_mapping_limits_raise_type_error(limits):
    with pytest.raises(TypeError, match="limits must be a mapping"):
        check_write_skew({}, limits)


@pytest.mark.parametrize("history", [None, "abc", b"abc", {"seq": 0}, 5])
def test_non_iterable_history_raises_type_error(history):
    with pytest.raises(TypeError, match="must be an iterable of events"):
        check_write_skew({"w1": history}, _LIMITS)


@pytest.mark.parametrize("event", [None, "start", 7, 1.5])
def test_scalar_event_raises_type_error(event):
    with pytest.raises(TypeError, match="must be a mapping or object"):
        check_write_skew({"w1": [event]}, _LIMITS)


@pytest.mark.parametrize("history_id", ["", 1, None])
def test_bad_history_id_raises(history_id):
    with pytest.raises(ValueError, match="history id"):
        check_write_skew({history_id: []}, _LIMITS)


@pytest.mark.parametrize(
    "limits",
    [{"": 1}, {3: 1}, {"graded-org": -1}, {"graded-org": True}, {"graded-org": 1.0}, {"graded-org": None}],
)
def test_bad_limits_raise_value_error(limits):
    with pytest.raises(ValueError):
        check_write_skew({}, limits)


@pytest.mark.parametrize(
    "event, message",
    [
        ({"org_id": "private-repo-org", "job_id": "a", "op": "start"}, "missing required field 'seq'"),
        (_event(-1, "private-repo-org", "a"), "seq must be a non-negative int"),
        (_event(True, "private-repo-org", "a"), "seq must be a non-negative int"),
        (_event(1.0, "private-repo-org", "a"), "seq must be a non-negative int"),
        (_event(0, "", "a"), "org_id must be a non-empty str"),
        (_event(0, 5, "a"), "org_id must be a non-empty str"),
        (_event(0, "unknown-org", "a"), "no max_concurrent_jobs limit"),
        (_event(0, "private-repo-org", ""), "job_id must be a non-empty str"),
        (_event(0, "private-repo-org", None), "job_id must be a non-empty str"),
        (_event(0, "private-repo-org", "a", "pause"), "op must be one of"),
        (SimpleNamespace(seq=0, org_id="private-repo-org", job_id="a"), "missing required field 'op'"),
    ],
)
def test_malformed_event_raises_value_error(event, message):
    with pytest.raises(ValueError, match=message):
        check_write_skew({"w1": [event]}, _LIMITS)


def test_non_increasing_seq_within_history_raises():
    histories = {"w1": [_event(2, "public-repo-org", "a"), _event(1, "public-repo-org", "b")]}
    with pytest.raises(ValueError, match="seq must increase"):
        check_write_skew(histories, _LIMITS)


def test_duplicate_seq_across_histories_raises():
    histories = {
        "w1": [_event(0, "public-repo-org", "a")],
        "w2": [_event(0, "public-repo-org", "b")],
    }
    with pytest.raises(ValueError, match="duplicate seq 0"):
        check_write_skew(histories, _LIMITS)


def test_starting_an_active_job_raises():
    histories = {
        "w1": [_event(0, "public-repo-org", "a")],
        "w2": [_event(1, "public-repo-org", "a")],
    }
    with pytest.raises(ValueError, match="start of already active job 'a'"):
        check_write_skew(histories, _LIMITS)


def test_finishing_an_inactive_job_raises():
    histories = {"w1": [_event(0, "public-repo-org", "a", "finish")]}
    with pytest.raises(ValueError, match="finish of inactive job 'a'"):
        check_write_skew(histories, _LIMITS)
