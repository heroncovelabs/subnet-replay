import copy
import math
import types

import pytest

from subnet_replay import TraceRecord
from subnet_replay.anomaly import detect_latency_anomalies


def rec(method, latency_ms):
    return {"method": method, "latency_ms": latency_ms}


def recs(method, latencies):
    return [rec(method, lat) for lat in latencies]


def z_of(latency, median, mad):
    return 0.6745 * (latency - median) / mad


def fallback_z(latency, mean, stdev):
    return (latency - mean) / stdev


class NeverIterated:
    """Mapping record whose access would fail if the implementation consumed it."""

    def __init__(self):
        self.touched = 0

    def _touch(self, name):
        self.touched += 1
        raise AssertionError(f"record accessed via {name} before parameter validation")

    def __getitem__(self, key):
        self._touch("__getitem__")

    def get(self, key, default=None):
        self._touch("get")

    def keys(self):
        self._touch("keys")

    def __iter__(self):
        self._touch("__iter__")

    def __len__(self):
        self._touch("__len__")

    def __contains__(self, key):
        self._touch("__contains__")


class CountingIterable:
    def __init__(self, items):
        self._items = list(items)
        self.consumed = 0

    def __iter__(self):
        for item in self._items:
            self.consumed += 1
            yield item


class ObjRecord:
    def __init__(self, operation, latency_ms):
        self.operation = operation
        self.latency_ms = latency_ms


# --- happy path with hand-computed values ----------------------------------

def test_happy_path_reports_stats_and_anomalies():
    # sorted 98,99,100,101,102,105,400 -> median 101, MAD 2, mean 143.571..., pstdev 104.708
    out = detect_latency_anomalies(
        recs("quote", [100, 102, 98, 101, 99, 105, 400]), min_samples=7
    )
    assert set(out) == {"methods", "anomalies", "anomaly_count", "ok"}
    assert set(out["methods"]) == {"quote"}
    stats = out["methods"]["quote"]
    assert set(stats) == {"count", "median", "mad", "mean", "stdev", "anomaly_count"}
    assert stats["count"] == 7
    assert stats["median"] == pytest.approx(101.0)
    assert stats["mad"] == pytest.approx(2.0)
    assert stats["mean"] == pytest.approx(1005 / 7)
    assert stats["stdev"] == pytest.approx(104.70756166288925, rel=1e-9)
    assert stats["anomaly_count"] == 1
    for key in ("median", "mad", "mean", "stdev"):
        assert type(stats[key]) is float

    assert out["anomaly_count"] == 1
    (anom,) = out["anomalies"]
    assert set(anom) == {"method", "index", "latency_ms", "z_score"}
    assert anom["method"] == "quote"
    assert anom["index"] == 6
    assert type(anom["index"]) is int
    assert anom["latency_ms"] == pytest.approx(400.0)
    assert type(anom["latency_ms"]) is float
    assert anom["z_score"] == pytest.approx(0.6745 * 299 / 2.0)
    assert type(anom["z_score"]) is float
    assert out["ok"] is False


def test_ok_true_when_stats_reported_without_anomalies():
    out = detect_latency_anomalies(recs("quote", [5, 10, 15, 500]))
    assert out["methods"]["quote"]["count"] == 4
    assert out["methods"]["quote"]["anomaly_count"] == 0
    assert out["anomalies"] == []
    assert out["ok"] is True


# --- even median / MAD -----------------------------------------------------

def test_even_count_median_and_mad():
    out = detect_latency_anomalies(recs("commit", [1, 2, 3, 4]), min_samples=4)
    stats = out["methods"]["commit"]
    assert stats["count"] == 4
    assert stats["median"] == pytest.approx(2.5)
    assert stats["mad"] == pytest.approx(1.0)  # deviations 1.5, 0.5, 0.5, 1.5
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["stdev"] == pytest.approx(math.sqrt(1.25), rel=1e-9)
    assert out["anomalies"] == []


def test_even_count_unsorted_input_uses_sorted_median():
    # sorted 0,1,2,3 -> median 1.5, MAD 1.0; z(0) = z(3) = 0.6745 * 1.5 = 1.01175 > 1.0
    out = detect_latency_anomalies(recs("m", [3, 0, 2, 1]), min_samples=4, z_threshold=1.0)
    assert out["methods"]["m"]["median"] == pytest.approx(1.5)
    assert out["methods"]["m"]["mad"] == pytest.approx(1.0)
    assert [(a["index"], a["z_score"]) for a in out["anomalies"]] == [
        (0, pytest.approx(z_of(3, 1.5, 1.0))),
        (1, pytest.approx(z_of(0, 1.5, 1.0))),
    ]


# --- zero MAD: fallback and degenerate ------------------------------------

def test_zero_mad_uses_population_stdev_fallback():
    out = detect_latency_anomalies(recs("m", [10, 10, 10, 10, 16]), min_samples=5, z_threshold=1.0)
    stats = out["methods"]["m"]
    assert stats["median"] == pytest.approx(10.0)
    assert stats["mad"] == pytest.approx(0.0)
    assert stats["mean"] == pytest.approx(11.2)
    assert stats["stdev"] == pytest.approx(2.4)
    assert stats["anomaly_count"] == 1
    (anom,) = out["anomalies"]
    assert anom["index"] == 4
    assert anom["latency_ms"] == pytest.approx(16.0)
    assert anom["z_score"] == pytest.approx(4.8 / 2.4)


def test_fallback_threshold_boundary():
    # 10.0 sits 0.5 stdev below the mean, 16.0 sits 2.0 stdev above it
    data = recs("m", [10, 10, 10, 10, 16])
    assert detect_latency_anomalies(data, min_samples=5, z_threshold=0.6)["anomaly_count"] == 1
    assert detect_latency_anomalies(data, min_samples=5, z_threshold=2.5)["anomaly_count"] == 0


def test_all_identical_has_no_anomalies():
    out = detect_latency_anomalies(recs("m", [7, 7, 7, 7, 7, 7]), z_threshold=0.5)
    stats = out["methods"]["m"]
    assert stats["median"] == pytest.approx(7.0)
    assert stats["mad"] == pytest.approx(0.0)
    assert stats["stdev"] == pytest.approx(0.0)
    assert stats["anomaly_count"] == 0
    assert out["anomalies"] == []
    assert out["anomaly_count"] == 0
    assert out["ok"] is True


# --- outliers --------------------------------------------------------------

def test_high_outlier_detected():
    # median 12, MAD 2 -> z(100) = 0.6745 * 88 / 2 = 29.678, next largest |z| is 1.012
    out = detect_latency_anomalies(recs("m", [10, 10, 10, 11, 12, 12, 13, 14, 15, 100]), min_samples=10)
    assert out["methods"]["m"]["median"] == pytest.approx(12.0)
    assert out["methods"]["m"]["mad"] == pytest.approx(2.0)
    (anom,) = out["anomalies"]
    assert anom["index"] == 9
    assert anom["latency_ms"] == pytest.approx(100.0)
    assert anom["z_score"] == pytest.approx(0.6745 * 88 / 2)
    assert anom["z_score"] > 3.0


def test_low_outlier_detected_with_negative_z():
    # median 11.5, MAD 1.5 -> z(1) = 0.6745 * -10.5 / 1.5 = -4.7215
    out = detect_latency_anomalies(recs("m", [10, 10, 10, 11, 12, 12, 13, 14, 15, 1]), min_samples=10)
    assert out["methods"]["m"]["median"] == pytest.approx(11.5)
    assert out["methods"]["m"]["mad"] == pytest.approx(1.5)
    (anom,) = out["anomalies"]
    assert anom["index"] == 9
    assert anom["latency_ms"] == pytest.approx(1.0)
    assert anom["z_score"] == pytest.approx(z_of(1, 11.5, 1.5))
    assert anom["z_score"] < -3.0


# --- thresholds ------------------------------------------------------------

def test_custom_threshold_exact_boundary_is_strict():
    # sorted 0,0,225,450 -> median 112.5, MAD 112.5, z(450) = 0.6745 * 337.5 / 112.5 = 2.0235
    base = recs("m", [0, 0, 225, 450])
    at_boundary = detect_latency_anomalies(base, min_samples=4, z_threshold=z_of(450, 112.5, 112.5))
    assert at_boundary["methods"]["m"]["anomaly_count"] == 0
    assert at_boundary["anomalies"] == []
    just_below = detect_latency_anomalies(
        base, min_samples=4, z_threshold=z_of(450, 112.5, 112.5) * (1 - 1e-9)
    )
    assert [a["index"] for a in just_below["anomalies"]] == [3]
    assert just_below["anomalies"][0]["z_score"] == pytest.approx(z_of(450, 112.5, 112.5))


def test_custom_threshold_between_magnitudes_flags_only_the_outlier():
    # 0,0,372,750 -> median 186, MAD 186: z(750) = 2.0453, the rest sit at |z| = 0.6745
    base = recs("m", [0, 0, 372, 750])
    assert z_of(750, 186, 186) > 2 * z_of(372, 186, 186) > 0
    out = detect_latency_anomalies(base, min_samples=4, z_threshold=1.0)
    assert [a["index"] for a in out["anomalies"]] == [3]


def test_high_threshold_suppresses_moderate_outlier():
    data = recs("m", [10, 10, 10, 11, 12, 12, 13, 14, 15, 100])
    assert detect_latency_anomalies(data, min_samples=10)["anomaly_count"] == 1
    assert detect_latency_anomalies(data, min_samples=10, z_threshold=100.0)["anomaly_count"] == 0


# --- min_samples -----------------------------------------------------------

def test_custom_min_samples_controls_scoring():
    data = recs("m", [5, 6, 7, 8, 100])
    assert detect_latency_anomalies(data, min_samples=6)["methods"]["m"]["anomaly_count"] == 0
    scored = detect_latency_anomalies(data, min_samples=5)
    assert scored["methods"]["m"]["anomaly_count"] == 1
    assert scored["anomalies"][0]["index"] == 4


def test_insufficient_samples_group_still_reports_stats():
    out = detect_latency_anomalies(recs("m", [1, 2, 3]), min_samples=4)
    stats = out["methods"]["m"]
    assert stats["count"] == 3
    assert stats["median"] == pytest.approx(2.0)
    assert stats["mad"] == pytest.approx(1.0)
    assert stats["mean"] == pytest.approx(2.0)
    assert stats["stdev"] == pytest.approx(math.sqrt(2 / 3))
    assert stats["anomaly_count"] == 0
    assert out == {"methods": {"m": stats}, "anomalies": [], "anomaly_count": 0, "ok": True}


# --- ordering --------------------------------------------------------------

def test_methods_sorted_including_insufficient_groups():
    data = recs("zeta", [1, 2, 3]) + recs("alpha", [10, 11, 12, 13, 50]) + recs("Mid", [1, 2, 3, 4, 5])
    out = detect_latency_anomalies(data)
    assert list(out["methods"]) == ["Mid", "alpha", "zeta"]
    assert out["methods"]["zeta"]["count"] == 3
    assert out["methods"]["zeta"]["anomaly_count"] == 0
    assert out["methods"]["alpha"]["anomaly_count"] == 1


def test_ranking_descending_abs_z():
    data = recs("b", [0] * 4 + [500]) + recs("a", [0] * 4 + [1000]) + recs("c", [0] * 4 + [250])
    out = detect_latency_anomalies(data, min_samples=5, z_threshold=1.0)
    anomalies = out["anomalies"]
    ordered = sorted(anomalies, key=lambda a: (-abs(a["z_score"]), a["method"], a["index"]))
    assert anomalies == ordered
    # indices are original positions in the concatenated input
    assert [(a["method"], a["index"]) for a in anomalies] == [("a", 9), ("b", 4), ("c", 14)]
    assert out["anomaly_count"] == 3
    magnitudes = [abs(a["z_score"]) for a in anomalies]
    assert magnitudes == sorted(magnitudes, reverse=True)
    for anom in anomalies:
        assert anom["latency_ms"] == pytest.approx({"a": 1000.0, "b": 500.0, "c": 250.0}[anom["method"]])


def test_negative_and_positive_outliers_ranked_by_magnitude():
    # fallback: mean 10.75, pstdev 2.384848 -> z(17) = 2.6207, z(9) = -0.73378
    data = recs("m", [10, 10, 10, 10, 10, 9, 10, 17])
    out = detect_latency_anomalies(data, min_samples=8, z_threshold=0.5)
    observed = [(a["index"], a["z_score"]) for a in out["anomalies"]]
    assert [index for index, _ in observed] == [7, 5]
    assert [z for _, z in observed] == pytest.approx(
        [fallback_z(17, 10.75, 2.384848), fallback_z(9, 10.75, 2.384848)], rel=1e-6
    )
    assert observed[0][1] > 0 > observed[1][1]


def test_negative_outlier_detected_with_negative_z():
    # median 10, MAD 0 -> fallback with mean 9.75, pstdev 0.661438: z(8) = -2.6458
    out = detect_latency_anomalies(recs("m", [10] * 7 + [8]), min_samples=8, z_threshold=2.0)
    (anom,) = out["anomalies"]
    assert anom["index"] == 7
    assert anom["latency_ms"] == pytest.approx(8.0)
    assert anom["z_score"] == pytest.approx(fallback_z(8, 9.75, math.sqrt(0.4375)), rel=1e-9)
    assert anom["z_score"] < -2.0


def test_low_outlier_ranks_below_larger_positive_outlier():
    # median 10, MAD 0 -> fallback with mean 9.75, pstdev 4.023369: z(1) = -2.1748, z(17) = 1.8020
    data = recs("m", [10, 10, 10, 1, 10, 10, 10, 17])
    out = detect_latency_anomalies(data, min_samples=8, z_threshold=1.0)
    observed = [(a["index"], a["z_score"]) for a in out["anomalies"]]
    assert [index for index, _ in observed] == [3, 7]
    assert observed[0][1] < 0 < observed[1][1]
    assert abs(observed[0][1]) > abs(observed[1][1])


def test_tie_breaks_by_method_then_index():
    # same shape in two methods -> identical |z|; "a" sorts before "b"
    data = recs("a", [0, 0, 0, 0, 100]) + recs("b", [0, 0, 0, 0, 100])
    out = detect_latency_anomalies(data, min_samples=5, z_threshold=1.0)
    assert [(a["method"], a["index"]) for a in out["anomalies"]] == [("a", 4), ("b", 9)]
    assert out["anomalies"][0]["z_score"] == pytest.approx(out["anomalies"][1]["z_score"])
    # median and MAD are zero -> mean 20, pstdev 40 -> (100 - 20) / 40 = 2.0
    assert out["anomalies"][0]["z_score"] == pytest.approx(2.0)


def test_tie_breaks_by_original_index_within_method():
    # median 0, MAD 0 -> fallback (mean 50, pstdev 100): z(0) = -0.5, z(100) = 0.5,
    # z(300) = 2.5. The six zero-latency records tie at |z| = 0.5 and keep input order.
    out = detect_latency_anomalies(recs("m", [0] * 6 + [100, 300]), min_samples=8, z_threshold=0.25)
    ranked = out["anomalies"]
    assert ranked == sorted(ranked, key=lambda a: (-abs(a["z_score"]), a["method"], a["index"]))
    assert [(a["index"], a["z_score"]) for a in ranked] == [
        (7, pytest.approx(2.5)),
        (0, pytest.approx(-0.5)),
        (1, pytest.approx(-0.5)),
        (2, pytest.approx(-0.5)),
        (3, pytest.approx(-0.5)),
        (4, pytest.approx(-0.5)),
        (5, pytest.approx(-0.5)),
        (6, pytest.approx(0.5)),
    ]


def test_negative_ties_keep_smaller_index_but_not_before_larger_magnitudes():
    # z ties are broken by index independently of sign; -0.6745 (index 0) precedes
    # +0.6745 (index 1), while the larger 2.0235 magnitude leads over both
    out = detect_latency_anomalies(recs("m", [0, 0, 225, 450]), min_samples=4, z_threshold=0.5)
    assert [(a["index"], a["z_score"]) for a in out["anomalies"]] == [
        (3, pytest.approx(z_of(450, 112.5, 112.5))),
        (0, pytest.approx(z_of(0, 112.5, 112.5))),
        (1, pytest.approx(z_of(0, 112.5, 112.5))),
        (2, pytest.approx(z_of(225, 112.5, 112.5))),
    ]


# --- empty / generator / objects ------------------------------------------

def test_empty_input():
    expected = {"methods": {}, "anomalies": [], "anomaly_count": 0, "ok": True}
    assert detect_latency_anomalies([]) == expected
    assert detect_latency_anomalies(iter(())) == expected


def test_accepts_generator_of_mappings():
    # median and MAD are zero -> fallback with mean 12.5, pstdev 33.071891, so z(100) = 2.6457
    out = detect_latency_anomalies((r for r in recs("m", [0] * 7 + [100])), z_threshold=2.5)
    assert out["methods"]["m"]["count"] == 8
    assert out["anomaly_count"] == 1
    assert out["anomalies"][0]["index"] == 7
    assert out["anomalies"][0]["z_score"] == pytest.approx(fallback_z(100, 12.5, 33.071891), rel=1e-6)


def test_accepts_generator_without_random_access():
    stream = CountingIterable(recs("m", [0] * 7 + [100]))
    detect_latency_anomalies(stream)
    assert stream.consumed == 8


def test_mapping_method_takes_precedence_over_operation():
    record = {"method": "alpha", "operation": "beta", "latency_ms": 5.0}
    out = detect_latency_anomalies([record], min_samples=1)
    assert out == {
        "methods": {
            "alpha": {
                "count": 1,
                "median": 5.0,
                "mad": 0.0,
                "mean": 5.0,
                "stdev": 0.0,
                "anomaly_count": 0,
            }
        },
        "anomalies": [],
        "anomaly_count": 0,
        "ok": True,
    }


def test_object_method_takes_precedence_over_operation():
    record = types.SimpleNamespace(method="alpha", operation="beta", latency_ms=5.0)
    out = detect_latency_anomalies([record], min_samples=1)
    assert out == {
        "methods": {
            "alpha": {
                "count": 1,
                "median": 5.0,
                "mad": 0.0,
                "mean": 5.0,
                "stdev": 0.0,
                "anomaly_count": 0,
            }
        },
        "anomalies": [],
        "anomaly_count": 0,
        "ok": True,
    }


def test_object_records_use_operation_alias():
    records = [ObjRecord("quote", lat) for lat in [0] * 7 + [100]]
    out = detect_latency_anomalies(records, z_threshold=2.5)
    assert list(out["methods"]) == ["quote"]
    assert out["methods"]["quote"]["count"] == 8
    assert out["anomaly_count"] == 1
    (anom,) = out["anomalies"]
    assert anom["method"] == "quote"
    assert anom["index"] == 7
    assert anom["latency_ms"] == pytest.approx(100.0)


def test_trace_record_uses_operation():
    records = [TraceRecord(7, "stake", "k", 200, float(lat), 0.0) for lat in [0] * 7 + [100]]
    out = detect_latency_anomalies(records, z_threshold=2.5)
    assert list(out["methods"]) == ["stake"]
    assert out["methods"]["stake"]["count"] == 8
    assert out["anomaly_count"] == 1
    (anom,) = out["anomalies"]
    assert anom["method"] == "stake"
    assert anom["index"] == 7
    assert anom["latency_ms"] == pytest.approx(100.0)


# --- purity / determinism --------------------------------------------------

def test_does_not_mutate_inputs():
    data = recs("m", [10, 11, 12, 13, 14, 90])
    snapshot = copy.deepcopy(data)
    detect_latency_anomalies(data)
    assert data == snapshot


def test_repeatable_and_returns_fresh_results():
    data = recs("m", [10, 11, 12, 13, 14, 90])
    first = detect_latency_anomalies(data)
    second = detect_latency_anomalies(data)
    assert first == second
    first["anomalies"].append("mutated")
    first["methods"]["m"]["count"] = -1
    assert detect_latency_anomalies(data) == second


def test_input_order_shift_moves_index_only():
    forward = recs("m", [10, 11, 12, 13, 14, 90])
    backward = list(reversed(forward))
    a = detect_latency_anomalies(forward)
    b = detect_latency_anomalies(backward)
    assert a["methods"] == b["methods"]
    assert a["anomalies"][0]["index"] == 5  # 90 keeps its original position
    assert b["anomalies"][0]["index"] == 0  # 90 now sits first
    assert a["anomalies"][0]["z_score"] == pytest.approx(b["anomalies"][0]["z_score"])


# --- parameter validation --------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_threshold": True},
        {"z_threshold": False},
        {"z_threshold": "3.0"},
        {"z_threshold": None},
        {"z_threshold": [3.0]},
        {"z_threshold": 3 + 0j},
        {"z_threshold": object()},
        {"z_threshold": 0.0},
        {"z_threshold": -0.0},
        {"z_threshold": -1.0},
        {"z_threshold": -3},
        {"z_threshold": float("nan")},
        {"z_threshold": float("inf")},
        {"z_threshold": float("-inf")},
        {"min_samples": True},
        {"min_samples": False},
        {"min_samples": 0},
        {"min_samples": -1},
        {"min_samples": 1.0},
        {"min_samples": 5.0},
        {"min_samples": "5"},
        {"min_samples": None},
        {"min_samples": [5]},
        {"min_samples": (5,)},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        detect_latency_anomalies(recs("m", [1, 2, 3, 4, 5]), **kwargs)


@pytest.mark.parametrize("z_threshold", [1, 2, 0.5, 3.0, 1e-9, 1e9])
def test_valid_z_thresholds_accepted(z_threshold):
    out = detect_latency_anomalies(recs("m", [1, 2, 3, 4, 5]), z_threshold=z_threshold)
    assert out["methods"]["m"]["count"] == 5


def test_min_samples_one_is_valid():
    out = detect_latency_anomalies(recs("m", [42]), min_samples=1)
    assert out["methods"]["m"]["count"] == 1
    assert out["methods"]["m"]["stdev"] == pytest.approx(0.0)
    assert out["ok"] is True


def test_parameters_validated_before_record_consumption():
    record = NeverIterated()
    with pytest.raises(ValueError):
        detect_latency_anomalies([record], z_threshold=0)
    assert record.touched == 0
    stream = CountingIterable(recs("m", [1.0] * 5))
    with pytest.raises(ValueError):
        detect_latency_anomalies(stream, min_samples=0)
    assert stream.consumed == 0


# --- record and container validation --------------------------------------

@pytest.mark.parametrize("bad", [None, "abc", b"abc", ("m", 1.0), 42])
def test_rejects_non_sequence_containers(bad):
    with pytest.raises(TypeError):
        detect_latency_anomalies(bad)


@pytest.mark.parametrize("bad", [{"method": "m", "latency_ms": 1.0}, {"method": "m"}, {}])
def test_rejects_bare_mapping_container(bad):
    with pytest.raises(TypeError):
        detect_latency_anomalies(bad)


@pytest.mark.parametrize("record", [None, 42, "m", b"m", ["m", 1.0], ("m", 1.0), {1, 2}])
def test_rejects_unsupported_record_types(record):
    with pytest.raises(TypeError) as excinfo:
        detect_latency_anomalies([rec("m", 1.0), record])
    assert "1" in str(excinfo.value)


@pytest.mark.parametrize("missing", ["method", "latency_ms"])
def test_mapping_missing_field_is_value_error(missing):
    record = {"method": "m", "latency_ms": 1.0}
    del record[missing]
    with pytest.raises(ValueError) as excinfo:
        detect_latency_anomalies([rec("m", 1.0), record])
    assert "1" in str(excinfo.value)


def test_mapping_missing_field_reports_first_bad_index():
    with pytest.raises(ValueError) as excinfo:
        detect_latency_anomalies([rec("m", 1.0), rec("m", 2.0), {"latency_ms": 3.0}])
    assert "2" in str(excinfo.value)


@pytest.mark.parametrize("missing", ["operation", "latency_ms"])
def test_object_missing_field_is_type_error(missing):
    broken = ObjRecord("m", 1.0)
    delattr(broken, missing)
    with pytest.raises(TypeError) as excinfo:
        detect_latency_anomalies([ObjRecord("m", 1.0), broken])
    assert "1" in str(excinfo.value)


@pytest.mark.parametrize("bad", ["", "   ", "\t", "\n  ", None, 5, b"m"])
def test_invalid_method_is_value_error(bad):
    with pytest.raises(ValueError) as excinfo:
        detect_latency_anomalies([rec("m", 1.0), rec(bad, 1.0)])
    assert "1" in str(excinfo.value)


def test_object_invalid_method_is_value_error():
    with pytest.raises(ValueError) as excinfo:
        detect_latency_anomalies([ObjRecord("m", 1.0), ObjRecord("  ", 1.0)])
    assert "1" in str(excinfo.value)


@pytest.mark.parametrize("bad", ["10", b"10", None, [10], {"v": 10}, True, False])
def test_wrong_latency_type_is_type_error(bad):
    with pytest.raises(TypeError) as excinfo:
        detect_latency_anomalies([rec("m", 1.0), rec("m", bad)])
    assert "1" in str(excinfo.value)


@pytest.mark.parametrize("bad", [-1.0, -1, -1e-9, float("nan"), float("inf"), float("-inf"), 10**400])
def test_invalid_latency_value_is_value_error(bad):
    with pytest.raises(ValueError) as excinfo:
        detect_latency_anomalies([rec("m", 1.0), rec("m", bad)])
    assert "1" in str(excinfo.value)


@pytest.mark.parametrize("value", [0, 0.0, 7, 7.5])
def test_valid_numeric_latencies_accepted(value):
    out = detect_latency_anomalies(recs("m", [value] * 5))
    assert out["methods"]["m"]["count"] == 5
    assert out["methods"]["m"]["median"] == pytest.approx(float(value))
    assert out["ok"] is True


def test_method_whitespace_padding_is_preserved():
    out = detect_latency_anomalies(recs(" quote", [1, 2, 3, 4, 5]))
    assert list(out["methods"]) == [" quote"]
