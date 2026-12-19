import decimal
import math
import random
from dataclasses import FrozenInstanceError, dataclass
from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.wave_throughput_estimator import (
    SECONDS_PER_HOUR,
    WaveThroughputEstimate,
    WaveThroughputRow,
    WaveWindow,
    estimate_wave_throughput,
    format_wave_window,
    render_wave_throughput,
)

HOUR = 3600


def settled(wave_id="w1", enqueued_at=0, settled_at=HOUR, accepted_count=10):
    return WaveWindow(wave_id, enqueued_at, settled_at, accepted_count)


def window_dict(wave_id="w1", enqueued_at=0, settled_at=HOUR, accepted_count=10):
    return {
        "wave_id": wave_id,
        "enqueued_at": enqueued_at,
        "settled_at": settled_at,
        "accepted_count": accepted_count,
    }


@dataclass
class WaveRecord:
    wave_id: str
    enqueued_at: object
    settled_at: object
    accepted_count: object


# -- constants & exports ----------------------------------------------------


def test_seconds_per_hour_constant():
    assert SECONDS_PER_HOUR == 3600


def test_public_exports_are_importable():
    for name in (
        "WaveWindow",
        "WaveThroughputEstimate",
        "estimate_wave_throughput",
        "render_wave_throughput",
        "format_wave_window",
    ):
        module = __import__("subnet_replay.wave_throughput_estimator", fromlist=[name])
        assert hasattr(module, name)


# -- WaveWindow construction -------------------------------------------------


def test_wave_window_holds_exact_fields():
    wave = WaveWindow("w1", 10, 70, 4)
    assert (wave.wave_id, wave.enqueued_at, wave.settled_at, wave.accepted_count) == ("w1", 10, 70, 4)
    assert wave == WaveWindow("w1", 10, 70, 4)
    assert not wave.open
    assert wave.duration_seconds == 60.0
    assert isinstance(wave.enqueued_at, int) and isinstance(wave.settled_at, int)


def test_wave_window_is_frozen_and_hashable():
    wave = WaveWindow("w1", 0, 1, 0)
    with pytest.raises(FrozenInstanceError):
        wave.wave_id = "w2"
    with pytest.raises(FrozenInstanceError):
        wave.accepted_count = 5
    assert len({wave, WaveWindow("w1", 0, 1, 0)}) == 1
    assert wave != WaveWindow("w1", 0, 1, 1)


def test_open_wave_window_has_no_duration():
    wave = WaveWindow("w1", 10, None, 3)
    assert wave.open is True
    assert wave.settled_at is None
    assert wave.duration_seconds == 0.0


def test_zero_length_wave_is_settled_but_instantaneous():
    wave = WaveWindow("w1", 5, 5, 2)
    assert wave.open is False
    assert wave.duration_seconds == 0.0


def test_wave_window_normalises_floats_and_boundaries():
    wave = WaveWindow("w1", 0.0, 0.5, 0)
    assert wave.enqueued_at == 0.0 and wave.settled_at == 0.5
    assert isinstance(wave.enqueued_at, float)
    assert WaveWindow("w1", 0, 0, 0).duration_seconds == 0.0


def test_wave_window_converts_datetimes_as_utc():
    start = datetime(2024, 1, 1, 0, 0, 0)
    end = datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone.utc)
    wave = WaveWindow("w1", start, end, 1)
    assert wave.enqueued_at == datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()
    assert wave.settled_at == end.timestamp()
    assert wave.duration_seconds == 3600.0


def test_wave_window_aware_offset_equals_utc():
    utc = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)
    other = utc.astimezone(timezone(timedelta(hours=2)))
    assert WaveWindow("w1", utc, utc + timedelta(seconds=60), 1) == WaveWindow(
        "w1", other, other + timedelta(seconds=60), 1
    )


@pytest.mark.parametrize("wave_id", ["", "   ", "\t\n"])
def test_wave_window_rejects_blank_wave_ids(wave_id):
    with pytest.raises(ValueError):
        WaveWindow(wave_id, 0, 1, 1)


@pytest.mark.parametrize("wave_id", [None, 1, b"w1"])
def test_wave_window_rejects_non_string_wave_ids(wave_id):
    with pytest.raises(ValueError):
        WaveWindow(wave_id, 0, 1, 1)


@pytest.mark.parametrize("value", [True, False])
def test_wave_window_rejects_bool_timestamps(value):
    with pytest.raises(TypeError):
        WaveWindow("w1", value, 1, 0)
    with pytest.raises(TypeError):
        WaveWindow("w1", 0, value, 0)


@pytest.mark.parametrize("value", ["0", None, []])
def test_wave_window_rejects_non_numeric_enqueue(value):
    with pytest.raises(TypeError):
        WaveWindow("w1", value, 1, 0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1, -0.5])
def test_wave_window_rejects_non_finite_or_negative_timestamps(value):
    with pytest.raises(ValueError):
        WaveWindow("w1", value, 1, 0)
    with pytest.raises(ValueError):
        WaveWindow("w1", 0, value, 0)


def test_wave_window_rejects_settle_before_enqueue():
    with pytest.raises(ValueError):
        WaveWindow("w1", 10, 9.999, 0)
    with pytest.raises(ValueError):
        WaveWindow("w1", 10, 9, 0)


@pytest.mark.parametrize("value", [-1, -10])
def test_wave_window_rejects_negative_accepted_count(value):
    with pytest.raises(ValueError):
        WaveWindow("w1", 0, 1, value)


@pytest.mark.parametrize("value", [True, False, 1.0, 1.5, "3", None])
def test_wave_window_rejects_non_int_accepted_count(value):
    with pytest.raises(TypeError):
        WaveWindow("w1", 0, 1, value)


# -- estimate: happy paths ---------------------------------------------------


def test_single_settled_wave_rate():
    estimate = estimate_wave_throughput([settled("w1", 0, HOUR, 10)], as_of=None)
    assert estimate.accepted_per_hour == 10.0
    assert estimate.wave_count == 1
    assert estimate.settled_wave_count == 1
    assert estimate.open_wave_count == 0
    assert estimate.included_wave_count == 1
    assert estimate.accepted_total == 10
    assert estimate.counted_accepted == 10
    assert estimate.open_accepted == 0
    assert estimate.window_start == 0.0 and estimate.window_end == float(HOUR)
    assert estimate.window_seconds == float(HOUR)
    assert estimate.window_hours == 1.0
    assert estimate.busy_seconds == float(HOUR)
    assert estimate.idle_seconds == 0.0
    assert estimate.as_of is None
    assert estimate.rows == (
        WaveThroughputRow(
            wave_id="w1",
            enqueued_at=0.0,
            settled_at=float(HOUR),
            accepted_count=10,
            open=False,
            included=True,
            accepted=10,
            occupied_seconds=float(HOUR),
        ),
    )


def test_half_hour_wave_doubles_hourly_rate():
    estimate = estimate_wave_throughput([settled("w1", 0, 1800, 5)], as_of=None)
    assert estimate.window_seconds == 1800.0
    assert estimate.accepted_per_hour == 10.0


def test_sub_hour_window_uses_exact_scaling():
    estimate = estimate_wave_throughput([settled("w1", 100, 100.25, 1)], as_of=None)
    assert estimate.window_seconds == pytest.approx(0.25)
    assert estimate.accepted_per_hour == pytest.approx(14400.0)


def test_disjoint_waves_share_one_window_including_gap():
    waves = [settled("w1", 0, HOUR, 10), settled("w2", 2 * HOUR, 3 * HOUR, 20)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_start == 0.0 and estimate.window_end == float(3 * HOUR)
    assert estimate.window_seconds == float(3 * HOUR)
    assert estimate.busy_seconds == float(2 * HOUR)
    assert estimate.idle_seconds == pytest.approx(float(HOUR))
    assert estimate.counted_accepted == 30
    assert estimate.accepted_per_hour == 10.0
    assert [row.wave_id for row in estimate.rows] == ["w1", "w2"]


def test_adjacent_waves_leave_no_idle_time():
    waves = [settled("w1", 0, HOUR, 10), settled("w2", HOUR, 2 * HOUR, 10)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_seconds == float(2 * HOUR)
    assert estimate.busy_seconds == float(2 * HOUR)
    assert estimate.idle_seconds == 0.0
    assert estimate.accepted_per_hour == 10.0


def test_overlapping_waves_do_not_double_count_window_or_time():
    # w2 starts halfway through w1 and ends halfway after it.
    waves = [settled("w1", 0, HOUR, 10), settled("w2", HOUR // 2, HOUR + HOUR // 2, 20)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_seconds == 5400.0
    assert estimate.busy_seconds == 5400.0
    assert estimate.idle_seconds == 0.0
    assert estimate.counted_accepted == 30
    assert estimate.accepted_per_hour == pytest.approx(20.0)


def test_contained_wave_stays_inside_enclosing_window():
    waves = [settled("outer", 0, 4 * HOUR, 40), settled("inner", HOUR, 2 * HOUR, 10)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_start == 0.0 and estimate.window_end == float(4 * HOUR)
    assert estimate.window_seconds == float(4 * HOUR)
    assert estimate.busy_seconds == float(4 * HOUR)
    assert estimate.idle_seconds == 0.0
    assert estimate.counted_accepted == 50
    assert estimate.accepted_per_hour == 12.5


def test_partial_overlaps_coalesce_busy_union():
    waves = [
        settled("a", 0, 100, 1),
        settled("b", 50, 150, 1),
        settled("c", 200, 300, 1),
        settled("d", 250, 400, 1),
    ]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_seconds == 400.0
    assert estimate.busy_seconds == 350.0
    assert estimate.idle_seconds == pytest.approx(50.0)
    assert estimate.accepted_per_hour == pytest.approx(4 * 3600 / 400)


def test_same_instant_overlap_counts():
    waves = [settled("w1", 0, HOUR, 1), settled("w2", 0, HOUR, 1)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_seconds == float(HOUR)
    assert estimate.busy_seconds == float(HOUR)
    assert estimate.accepted_per_hour == 2.0


def test_zero_accepted_settled_wave_yields_zero_rate_with_window():
    estimate = estimate_wave_throughput([settled("w1", 0, HOUR, 0)], as_of=None)
    assert estimate.accepted_per_hour == 0.0
    assert estimate.counted_accepted == 0
    assert estimate.window_seconds == float(HOUR)
    assert estimate.window_start == 0.0
    assert estimate.included_wave_count == 1


def test_empty_input_gives_zero_estimate():
    estimate = estimate_wave_throughput([], as_of=None)
    assert estimate.accepted_per_hour == 0.0
    assert estimate.wave_count == 0
    assert estimate.accepted_total == 0
    assert estimate.counted_accepted == 0
    assert estimate.window_start is None and estimate.window_end is None
    assert estimate.window_seconds == 0.0
    assert estimate.busy_seconds == 0.0
    assert estimate.idle_seconds == 0.0
    assert estimate.rows == ()


def test_zero_length_waves_occupy_nothing():
    estimate = estimate_wave_throughput([settled("w1", 5, 5, 7)], as_of=None)
    assert estimate.accepted_per_hour == 0.0
    assert estimate.counted_accepted == 0
    assert estimate.window_start is None and estimate.window_end is None
    assert estimate.window_seconds == 0.0
    assert estimate.busy_seconds == 0.0
    [row] = estimate.rows
    assert row.included is True and row.accepted == 0 and row.occupied_seconds == 0.0
    assert estimate.accepted_total == 7
    assert estimate.counted_accepted == 0


def test_zero_length_wave_next_to_real_wave_does_not_extend_window():
    waves = [settled("real", 0, HOUR, 10), settled("instant", 5 * HOUR, 5 * HOUR, 99)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_start == 0.0 and estimate.window_end == float(HOUR)
    assert estimate.window_seconds == float(HOUR)
    assert estimate.counted_accepted == 10
    assert estimate.accepted_per_hour == 10.0


def test_mixed_inputs_mappings_and_objects():
    waves = [
        window_dict("w1", 0, HOUR, 10),
        WaveWindow("w2", HOUR, 2 * HOUR, 20),
        WaveRecord("w3", 2 * HOUR, 3 * HOUR, 30),
    ]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.accepted_per_hour == 20.0
    assert [row.wave_id for row in estimate.rows] == ["w1", "w2", "w3"]
    assert all(row.included for row in estimate.rows)


def test_mapping_accepts_accepted_alias_and_optional_settled():
    waves = [
        {"wave_id": "a", "enqueued_at": 0, "settled_at": HOUR, "accepted": 4},
    ]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.counted_accepted == 4
    assert estimate.accepted_per_hour == 4.0


def test_mapping_timestamps_may_be_datetimes():
    start = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    waves = [{"wave_id": "a", "enqueued_at": start, "settled_at": start + timedelta(hours=2), "accepted_count": 6}]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.accepted_per_hour == 3.0
    assert estimate.window_start == start.timestamp()


def test_zero_epoch_is_accepted():
    estimate = estimate_wave_throughput([settled("w1", 0, 60, 1)], as_of=None)
    assert estimate.window_seconds == 60.0
    assert estimate.accepted_per_hour == 60.0
    with pytest.raises(ValueError):
        estimate_wave_throughput([settled("w1", -1, 60, 1)], as_of=None)


# -- estimate: ordering & determinism ---------------------------------------


def test_rows_are_sorted_by_enqueue_then_wave_id():
    waves = [
        settled("z", 10, 20, 1),
        settled("a", 10, 20, 1),
        settled("m", 0, 20, 1),
    ]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert [row.wave_id for row in estimate.rows] == ["m", "a", "z"]


def test_input_order_does_not_change_estimate_or_rendering():
    waves = [
        settled("w1", 0, HOUR, 10),
        settled("w2", HOUR // 2, HOUR + HOUR // 2, 20),
        settled("w3", 2 * HOUR, 3 * HOUR, 5),
        WaveWindow("w4", 3 * HOUR, None, 7),
    ]
    baseline = estimate_wave_throughput(waves, as_of=4 * HOUR)
    shuffled = list(waves)
    random.Random(1234).shuffle(shuffled)
    other = estimate_wave_throughput(shuffled, as_of=4 * HOUR)
    assert other == baseline
    assert render_wave_throughput(other) == render_wave_throughput(baseline)


def test_duplicate_wave_ids_are_rejected():
    waves = [settled("w1", 0, HOUR, 1), settled("w1", 2 * HOUR, 3 * HOUR, 1)]
    with pytest.raises(ValueError):
        estimate_wave_throughput(waves, as_of=None)


def test_generator_input_is_consumed_lazily_into_result():
    estimate = estimate_wave_throughput((settled(f"w{i}", i * HOUR, (i + 1) * HOUR, 1) for i in range(3)), as_of=None)
    assert estimate.wave_count == 3
    assert estimate.accepted_per_hour == 1.0
    assert estimate.window_seconds == float(3 * HOUR)


def test_input_mutation_after_construction_has_no_effect():
    waves = [settled("w1", 0, HOUR, 1), settled("w2", 2 * HOUR, 3 * HOUR, 2)]
    before = estimate_wave_throughput(waves, as_of=None)
    waves.reverse()
    assert estimate_wave_throughput(waves, as_of=None) == before


# -- estimate: open waves ----------------------------------------------------


def test_open_wave_is_ignored_when_as_of_is_none():
    waves = [settled("closed", 0, HOUR, 10), WaveWindow("open", HOUR, None, 50)]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.open_wave_count == 1
    assert estimate.settled_wave_count == 1
    assert estimate.included_wave_count == 1
    assert estimate.accepted_total == 60
    assert estimate.counted_accepted == 10
    assert estimate.open_accepted == 50
    assert estimate.accepted_per_hour == 10.0
    open_row = estimate.rows[1]
    assert open_row.open is True and open_row.included is False
    assert open_row.accepted == 0 and open_row.accepted_count == 50
    assert open_row.occupied_seconds == 0.0
    assert estimate.window_end == float(HOUR)


def test_open_wave_is_clipped_to_as_of():
    waves = [WaveWindow("open", 0, None, 10)]
    estimate = estimate_wave_throughput(waves, as_of=1800)
    assert estimate.as_of == 1800.0
    assert estimate.counted_accepted == 10
    assert estimate.open_accepted == 10
    assert estimate.window_start == 0.0 and estimate.window_end == 1800.0
    assert estimate.window_seconds == float(1800)
    assert estimate.busy_seconds == float(1800)
    assert estimate.accepted_per_hour == 20.0
    assert estimate.rows[0].included is True
    assert estimate.rows[0].occupied_seconds == float(1800)


def test_as_of_after_open_wave_enqueue_but_before_now_keeps_other_windows():
    waves = [settled("w1", 0, HOUR, 10), WaveWindow("w2", HOUR, None, 10)]
    estimate = estimate_wave_throughput(waves, as_of=2 * HOUR)
    assert estimate.window_end == float(2 * HOUR)
    assert estimate.window_seconds == float(2 * HOUR)
    assert estimate.accepted_per_hour == 10.0
    assert estimate.counted_accepted == 20


def test_open_wave_enqueued_after_as_of_is_rejected():
    waves = [settled("w1", 0, HOUR, 10), WaveWindow("late", 3 * HOUR, None, 10)]
    with pytest.raises(ValueError):
        estimate_wave_throughput(waves, as_of=2 * HOUR)
    # A wave that settled in the future is still a historical fact; it is measured.
    estimate = estimate_wave_throughput([settled("w1", 0, HOUR, 10), settled("future", 3 * HOUR, 4 * HOUR, 10)], as_of=2 * HOUR)
    assert estimate.window_end == float(4 * HOUR)
    assert estimate.accepted_per_hour == 5.0


def test_open_wave_enqueued_before_as_of_but_after_settled_waves_extends_window():
    waves = [settled("w1", 0, HOUR, 10), WaveWindow("w2", 2 * HOUR, None, 5)]
    estimate = estimate_wave_throughput(waves, as_of=3 * HOUR)
    assert estimate.window_start == 0.0 and estimate.window_end == float(3 * HOUR)
    assert estimate.busy_seconds == float(2 * HOUR)
    assert estimate.idle_seconds == float(HOUR)
    assert estimate.counted_accepted == 15
    assert estimate.accepted_per_hour == 5.0


def test_open_wave_only_and_as_of_equals_enqueue():
    estimate = estimate_wave_throughput([WaveWindow("w", 100, None, 4)], as_of=100)
    assert estimate.window_seconds == 0.0
    assert estimate.window_start is None and estimate.window_end is None
    assert estimate.accepted_per_hour == 0.0
    assert estimate.counted_accepted == 0
    assert estimate.rows[0].included is True
    assert estimate.rows[0].occupied_seconds == 0.0
    assert estimate.rows[0].accepted == 0


def test_open_wave_only_without_as_of_is_zero():
    estimate = estimate_wave_throughput([WaveWindow("w", 0, None, 4)], as_of=None)
    assert estimate.accepted_per_hour == 0.0
    assert estimate.counted_accepted == 0
    assert estimate.window_seconds == 0.0


def test_as_of_before_open_wave_enqueue_is_rejected_but_settled_waves_are_kept():
    assert estimate_wave_throughput([settled("w1", 10, 20, 1)], as_of=5).accepted_per_hour == 360.0
    with pytest.raises(ValueError):
        estimate_wave_throughput([WaveWindow("w1", 10, None, 1)], as_of=5)


def test_as_of_validation():
    with pytest.raises(TypeError):
        estimate_wave_throughput([], as_of=True)
    with pytest.raises(TypeError):
        estimate_wave_throughput([], as_of="2024-01-01")
    with pytest.raises(ValueError):
        estimate_wave_throughput([], as_of=math.inf)
    with pytest.raises(ValueError):
        estimate_wave_throughput([], as_of=-1)
    assert estimate_wave_throughput([], as_of=datetime(2024, 1, 1)).as_of == datetime(
        2024, 1, 1, tzinfo=timezone.utc
    ).timestamp()


def test_as_of_accepts_datetime():
    base = datetime(1970, 1, 1, tzinfo=timezone.utc)
    estimate = estimate_wave_throughput([WaveWindow("w", 0, None, 1)], as_of=base + timedelta(hours=1))
    assert estimate.accepted_per_hour == 1.0
    assert estimate.window_seconds == float(HOUR)


# -- estimate: validation ----------------------------------------------------


def test_windows_must_be_an_iterable_not_str_bytes_or_mapping():
    for bad in ("abc", b"abc", window_dict(), {"w1": 1}):
        with pytest.raises(TypeError):
            estimate_wave_throughput(bad, as_of=None)
    with pytest.raises(TypeError):
        estimate_wave_throughput(None, as_of=None)


@pytest.mark.parametrize("bad", [None, 3, 3.5, object()])
def test_non_mapping_non_window_items_are_rejected(bad):
    with pytest.raises(ValueError):
        estimate_wave_throughput([bad], as_of=None)


@pytest.mark.parametrize("missing", ["wave_id", "enqueued_at", "accepted_count"])
def test_mapping_missing_required_field_is_rejected(missing):
    item = window_dict()
    del item[missing]
    with pytest.raises(ValueError):
        estimate_wave_throughput([item], as_of=None)


def test_mapping_may_omit_settled_at_meaning_open():
    item = {"wave_id": "w", "enqueued_at": 0, "accepted_count": 3}
    estimate = estimate_wave_throughput([item], as_of=60)
    assert estimate.open_wave_count == 1
    assert estimate.accepted_per_hour == 180.0


def test_mapping_with_both_count_keys_prefers_accepted_count():
    item = {"wave_id": "w", "enqueued_at": 0, "settled_at": HOUR, "accepted_count": 5, "accepted": 99}
    estimate = estimate_wave_throughput([item], as_of=None)
    assert estimate.counted_accepted == 5


def test_mapping_with_none_accepted_count_is_rejected_even_with_alias():
    item = {"wave_id": "w", "enqueued_at": 0, "settled_at": HOUR, "accepted_count": None, "accepted": 5}
    with pytest.raises(ValueError):
        estimate_wave_throughput([item], as_of=None)


@pytest.mark.parametrize(
    "item",
    [
        {"wave_id": "", "enqueued_at": 0, "settled_at": 1, "accepted_count": 1},
        {"wave_id": "w", "enqueued_at": -1, "settled_at": 1, "accepted_count": 1},
        {"wave_id": "w", "enqueued_at": 5, "settled_at": 1, "accepted_count": 1},
        {"wave_id": "w", "enqueued_at": 0, "settled_at": 1, "accepted_count": -1},
        {"wave_id": "w", "enqueued_at": 0, "settled_at": 1, "accepted_count": -3},
    ],
)
def test_mapping_invalid_values_are_rejected(item):
    with pytest.raises(ValueError):
        estimate_wave_throughput([item], as_of=None)


@pytest.mark.parametrize(
    "item",
    [
        {"wave_id": "w", "enqueued_at": True, "settled_at": 1, "accepted_count": 1},
        {"wave_id": "w", "enqueued_at": 0, "settled_at": "1", "accepted_count": 1},
        {"wave_id": "w", "enqueued_at": 0, "settled_at": None, "accepted_count": 1.5},
        {"wave_id": "w", "enqueued_at": 0, "settled_at": 1, "accepted_count": True},
    ],
)
def test_mapping_wrong_types_are_rejected(item):
    with pytest.raises(TypeError):
        estimate_wave_throughput([item], as_of=None)


def test_mapping_timestamps_must_be_numbers_or_datetimes():
    item = {"wave_id": "w", "enqueued_at": "0", "settled_at": "3600", "accepted_count": 5}
    with pytest.raises(TypeError):
        estimate_wave_throughput([item], as_of=None)


def test_window_object_attributes_are_read_and_validated():
    record = WaveRecord("w", 0, HOUR, 2)
    assert estimate_wave_throughput([record], as_of=None).counted_accepted == 2
    bad = WaveRecord("w", 0, HOUR, 2.5)
    with pytest.raises(TypeError):
        estimate_wave_throughput([bad], as_of=None)


def test_error_in_later_window_reports_both_errors():
    waves = [settled("w1", 0, HOUR, 1), {"wave_id": "w2", "enqueued_at": -5, "settled_at": 1, "accepted_count": 1}]
    with pytest.raises(ValueError):
        estimate_wave_throughput(waves, as_of=None)


# -- arithmetic & stability --------------------------------------------------


def test_exact_fraction_boundary_rates():
    # 7 accepted over 3.5 seconds -> 7 * 3600 / 3.5 = 7200 exactly.
    estimate = estimate_wave_throughput([settled("w", 0, 3.5, 7)], as_of=None)
    assert estimate.accepted_per_hour == 7200.0


def test_window_arithmetic_does_not_depend_on_global_decimal_context():
    waves = [settled("w", 0.1, 0.1 + 0.2, 3)]
    default = estimate_wave_throughput(waves, as_of=None)
    context = decimal.getcontext()
    try:
        decimal.getcontext().prec = 3
        tight = estimate_wave_throughput(waves, as_of=None)
    finally:
        decimal.setcontext(context)
    assert tight == default
    assert tight.window_seconds == 0.2
    assert tight.accepted_per_hour == 3 / (0.2 / 3600)
    assert tight.accepted_per_hour != 3 / (((0.1 + 0.2) - 0.1) / 3600)


def test_fractional_boundary_elapsed_time_is_stable():
    # (0.1 + 0.3) - 0.1 is 0.30000000000000004 in binary floating point.
    start = 0.1
    stop = 0.1 + 0.3
    estimate = estimate_wave_throughput([settled("w", start, stop, 9)], as_of=None)
    assert estimate.window_seconds == 0.3
    assert estimate.accepted_per_hour == 9 / (0.3 / 3600)


def test_very_large_timestamps_are_handled_exactly():
    base = 10**12
    estimate = estimate_wave_throughput([settled("w", base, base + HOUR, 1)], as_of=None)
    assert estimate.window_seconds == float(HOUR)
    assert estimate.accepted_per_hour == 1.0


def test_non_integer_float_timestamps():
    estimate = estimate_wave_throughput([settled("w", 1000.5, 1000.5 + HOUR, 3)], as_of=None)
    assert estimate.window_seconds == float(HOUR)
    assert estimate.accepted_per_hour == 3.0


def test_estimate_is_frozen():
    estimate = estimate_wave_throughput([settled()], as_of=None)
    with pytest.raises(FrozenInstanceError):
        estimate.accepted_per_hour = 1.0


def test_many_overlapping_waves_stay_within_window_bounds():
    waves = [
        settled(f"w{i}", i * 600, i * 600 + 1800, i + 1) for i in range(10)
    ]
    estimate = estimate_wave_throughput(waves, as_of=None)
    assert estimate.window_start == 0.0
    assert estimate.window_end == float(9 * 600 + 1800)
    assert estimate.busy_seconds == estimate.window_seconds  # all contiguous
    assert 0.0 <= estimate.idle_seconds
    assert estimate.accepted_per_hour == pytest.approx(sum(range(1, 11)) * 3600 / estimate.window_seconds)


def test_same_inputs_produce_equal_results_with_mixed_shapes():
    a = estimate_wave_throughput([window_dict("w", 0, HOUR, 2)], as_of=2 * HOUR)
    b = estimate_wave_throughput([settled("w", 0, HOUR, 2)], as_of=2 * HOUR)
    assert a == b


# -- plain-text rendering ----------------------------------------------------


def test_render_contains_header_and_totals():
    waves = [
        settled("w1", 0, HOUR, 10),
        settled("w2", HOUR // 2, HOUR + HOUR // 2, 20),
    ]
    text = render_wave_throughput(estimate_wave_throughput(waves, as_of=None))
    assert text.endswith("\n")
    lines = text.splitlines()
    assert "Enqueued (UTC)" in lines[0]
    assert "Settled (UTC)" in lines[0]
    assert "Wave" in lines[0]
    assert "Accepted" in lines[0]
    assert "Throughput: 20.00 accepted/hour" in lines
    assert any(line.startswith("w1") for line in lines)
    assert any(line.startswith("w2") for line in lines)
    assert any(line.startswith("Waves: 2 (2 settled, 0 open)") for line in lines)
    assert "Accepted: 30 of 30" in lines
    assert any(line.startswith("Window: 5400.000s") for line in lines)
    assert "1970-01-01T00:00:00Z" in text and "1970-01-01T01:30:00Z" in text


def test_render_marks_open_waves_and_as_of():
    waves = [settled("closed", 0, HOUR, 1), WaveWindow("still-open", HOUR, None, 2)]
    ignored = render_wave_throughput(estimate_wave_throughput(waves, as_of=None))
    assert "Open waves: ignored (as_of is None)" in ignored
    assert "Waves: 2 (1 settled, 1 open)" in ignored
    assert "Accepted: 1 of 3" in ignored
    clipped = render_wave_throughput(estimate_wave_throughput(waves, as_of=2 * HOUR))
    assert "Open waves: clipped to as_of 1970-01-01T02:00:00Z" in clipped
    assert "Accepted: 3 of 3" in clipped


def test_render_empty_estimate():
    text = render_wave_throughput(estimate_wave_throughput([], as_of=None))
    assert text == (
        "Wave throughput: no waves\n"
        "\n"
        "Waves: 0 (0 settled, 0 open)\n"
        "Accepted: 0 of 0\n"
        "Window: none\n"
        "Throughput: 0.00 accepted/hour\n"
    )


def test_render_only_open_wave_no_as_of():
    text = render_wave_throughput(estimate_wave_throughput([WaveWindow("w", 0, None, 5)], as_of=None))
    assert "Settled (UTC)" in text.splitlines()[0]
    assert "open" in text
    assert "Window: none" in text
    assert "Throughput: 0.00 accepted/hour" in text


def test_render_is_ascii_for_safe_ids():
    text = render_wave_throughput(estimate_wave_throughput([settled("wave-1", 0, HOUR, 1)], as_of=HOUR))
    assert text.isascii()


def test_render_escapes_non_printable_chars_in_wave_ids():
    evil = "w\x1b[31m\x00\x07"
    text = render_wave_throughput(estimate_wave_throughput([settled(evil, 0, HOUR, 1)], as_of=None))
    assert "\x1b" not in text and "\x00" not in text and "\x07" not in text
    assert "w?[31m??" in text


def test_render_output_is_byte_identical_for_equal_estimates():
    waves = [settled("b", HOUR, 2 * HOUR, 2), settled("a", 0, HOUR, 1)]
    one = render_wave_throughput(estimate_wave_throughput(waves, as_of=None))
    two = render_wave_throughput(estimate_wave_throughput(list(reversed(waves)), as_of=None))
    assert one == two


def test_str_matches_render():
    estimate = estimate_wave_throughput([settled()], as_of=None)
    assert str(estimate) == render_wave_throughput(estimate)


def test_render_rejects_wrong_type():
    with pytest.raises(TypeError):
        render_wave_throughput("not an estimate")
    with pytest.raises(TypeError):
        render_wave_throughput(None)


def test_render_datetime_columns_in_utc_without_offset():
    base = datetime(2025, 3, 4, 5, 6, 7, tzinfo=timezone.utc)
    waves = [WaveWindow("w", base, base + timedelta(hours=1), 4)]
    text = render_wave_throughput(estimate_wave_throughput(waves, as_of=None))
    assert "2025-03-04T05:06:07Z" in text
    assert "2025-03-04T06:06:07Z" in text
    assert "+00:00" not in text


# -- format_wave_window ------------------------------------------------------


def test_format_wave_window_settled():
    line = format_wave_window(WaveWindow("w1", 0, HOUR, 10))
    assert line == "wave w1: enqueued 1970-01-01T00:00:00Z, settled 1970-01-01T01:00:00Z, accepted 10"
    assert "\n" not in line


def test_format_wave_window_open():
    line = format_wave_window(WaveWindow("w1", 0, None, 3))
    assert line == "wave w1: enqueued 1970-01-01T00:00:00Z, settled open, accepted 3"


def test_format_wave_window_accepts_mapping_and_object():
    assert format_wave_window(window_dict("w1", 0, HOUR, 10)) == format_wave_window(WaveWindow("w1", 0, HOUR, 10))
    assert format_wave_window(WaveRecord("w1", 0, HOUR, 10)) == format_wave_window(WaveWindow("w1", 0, HOUR, 10))


def test_format_wave_window_escapes_control_chars():
    line = format_wave_window(WaveWindow("a\x1bb", 0, 1, 0))
    assert line.startswith("wave a?b:")


def test_format_wave_window_rejects_invalid():
    with pytest.raises(ValueError):
        format_wave_window(window_dict("w1", 5, 1, 1))


def test_format_wave_window_truncates_subsecond_for_display_only():
    line = format_wave_window(WaveWindow("w1", 0.999999, 1.5, 1))
    assert "enqueued 1970-01-01T00:00:00Z" in line
    assert "settled 1970-01-01T00:00:01Z" in line


# -- invariants over generated inputs ----------------------------------------


def test_property_busy_never_exceeds_window_and_idle_is_non_negative():
    rng = random.Random(20240601)
    for _ in range(200):
        waves = []
        for i in range(rng.randint(1, 8)):
            start = rng.uniform(0, 50_000)
            duration = rng.choice([0.0, rng.uniform(0.001, 20_000)])
            waves.append(settled(f"w{i}", start, start + duration, rng.randint(0, 100)))
        estimate = estimate_wave_throughput(waves, as_of=None)
        assert 0.0 <= estimate.busy_seconds <= estimate.window_seconds
        assert estimate.idle_seconds >= 0.0
        assert estimate.counted_accepted == sum(row.accepted for row in estimate.rows)
        if estimate.window_seconds > 0:
            assert estimate.accepted_per_hour == estimate.counted_accepted / (estimate.window_seconds / HOUR)
        else:
            assert estimate.accepted_per_hour == 0.0


def test_property_adding_a_contained_wave_keeps_window_and_adds_outcomes():
    rng = random.Random(99)
    for _ in range(100):
        start = rng.randint(0, 10_000)
        end = start + rng.randint(1, 10_000)
        outer = settled("outer", start, end, rng.randint(0, 10))
        inner_start = rng.uniform(start, end)
        inner = settled("inner", inner_start, end, rng.randint(0, 10))
        base = estimate_wave_throughput([outer], as_of=None)
        extended = estimate_wave_throughput([outer, inner], as_of=None)
        assert extended.window_seconds == base.window_seconds
        assert extended.window_start == base.window_start == float(start)
        assert extended.window_end == base.window_end == float(end)
        assert extended.counted_accepted == base.counted_accepted + inner.accepted_count
        assert extended.busy_seconds == base.busy_seconds


def test_property_shuffling_never_changes_estimate():
    rng = random.Random(4242)
    waves = [
        settled("a", 0, 100, 1),
        settled("b", 50, 400, 2),
        settled("c", 400, 500, 3),
        WaveWindow("d", 800, None, 4),
    ]
    expected = estimate_wave_throughput(waves, as_of=1000)
    for _ in range(50):
        shuffled = list(waves)
        rng.shuffle(shuffled)
        assert estimate_wave_throughput(shuffled, as_of=1000) == expected
