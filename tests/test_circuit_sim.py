import pytest

from subnet_replay.circuit_sim import simulate_circuit_breaker


def ok(ts):
    return {"ts_ms": ts, "ok": True}


def fail(ts):
    return {"ts_ms": ts, "ok": False}


def test_empty_trace():
    res = simulate_circuit_breaker([])
    assert res == {
        "trip_count": 0,
        "open_duration_ms": 0.0,
        "executed_calls": 0,
        "prevented_calls": 0,
        "prevented_failure_calls": 0,
        "final_state": "closed",
    }


def test_all_success_never_trips():
    res = simulate_circuit_breaker([ok(i * 10) for i in range(20)])
    assert res["trip_count"] == 0
    assert res["executed_calls"] == 20
    assert res["prevented_calls"] == 0


def test_trips_after_threshold_and_prevents_calls():
    recs = [fail(0), fail(10), fail(20), fail(30), fail(40)]
    res = simulate_circuit_breaker(recs, failure_threshold=3, recovery_window_ms=1000)
    assert res["trip_count"] == 1
    assert res["executed_calls"] == 3
    assert res["prevented_calls"] == 2
    assert res["prevented_failure_calls"] == 2
    assert res["final_state"] == "open"
    # open from t=20 until end of trace at t=40
    assert res["open_duration_ms"] == 20.0


def test_success_resets_consecutive_failures():
    recs = [fail(0), fail(1), ok(2), fail(3), fail(4), ok(5)]
    res = simulate_circuit_breaker(recs, failure_threshold=3)
    assert res["trip_count"] == 0
    assert res["final_state"] == "closed"


def test_recovery_probe_success_closes_breaker():
    recs = [fail(0), fail(1), fail(2), fail(100), ok(3000), ok(3100)]
    res = simulate_circuit_breaker(recs, failure_threshold=3, recovery_window_ms=1000)
    assert res["trip_count"] == 1
    assert res["prevented_calls"] == 1
    assert res["prevented_failure_calls"] == 1
    assert res["executed_calls"] == 5
    assert res["final_state"] == "closed"
    # open from t=2 until window expiry at t=1002
    assert res["open_duration_ms"] == 1000.0


def test_failed_probe_reopens_and_counts_new_trip():
    recs = [fail(0), fail(1), fail(2), fail(1500), fail(1600), fail(1700)]
    res = simulate_circuit_breaker(recs, failure_threshold=3, recovery_window_ms=1000)
    assert res["trip_count"] == 2
    # probe at 1500 fails -> reopen; 1600 and 1700 are prevented (failures)
    assert res["prevented_calls"] == 2
    assert res["prevented_failure_calls"] == 2
    assert res["final_state"] == "open"


def test_threshold_one_trips_immediately():
    res = simulate_circuit_breaker([fail(0), ok(1)], failure_threshold=1, recovery_window_ms=10)
    assert res["trip_count"] == 1
    assert res["prevented_calls"] == 1
    assert res["prevented_failure_calls"] == 0


def test_status_code_fallback_for_failure():
    recs = [{"ts_ms": i, "status_code": 503} for i in range(3)]
    res = simulate_circuit_breaker(recs, failure_threshold=3)
    assert res["trip_count"] == 1
    recs = [{"ts_ms": i, "status_code": 404} for i in range(5)]
    assert simulate_circuit_breaker(recs, failure_threshold=3)["trip_count"] == 0


def test_unordered_input_is_replayed_chronologically():
    recs = [fail(20), fail(0), fail(10)]
    res = simulate_circuit_breaker(recs, failure_threshold=3)
    assert res["trip_count"] == 1
    assert res == simulate_circuit_breaker(sorted(recs, key=lambda r: r["ts_ms"]), failure_threshold=3)


def test_deterministic_repeat():
    recs = [fail(i * 7) if i % 3 else ok(i * 7) for i in range(50)]
    assert simulate_circuit_breaker(recs) == simulate_circuit_breaker(list(recs))


def test_invalid_arguments():
    with pytest.raises(ValueError):
        simulate_circuit_breaker([], failure_threshold=0)
    with pytest.raises(ValueError):
        simulate_circuit_breaker([], recovery_window_ms=-1)
    with pytest.raises(ValueError):
        simulate_circuit_breaker([{"ok": True}])
    with pytest.raises(ValueError):
        simulate_circuit_breaker([{"ts_ms": "x", "ok": True}])
