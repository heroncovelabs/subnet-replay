"""Unit tests for the ``no_delivery`` cause classifier and its hourly alerts.

All timestamps are whole UTC hours since the Unix epoch, so the tests never
depend on the wall clock.
"""
import json
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from subnet_replay.no_delivery_cause_classifier import (
    ALERT_MIN_RATE,
    CAUSE_GROUPS,
    DEFAULT_MIN_RATE,
    DEFAULT_RATE_CHANGE_THRESHOLD,
    DECREASE,
    EVENT_KINDS,
    INCREASE,
    KNOWN_CAUSE_GROUPS,
    LEASE_EXPIRATION,
    QUEUE_TIMEOUT,
    REASON_KEYWORDS,
    SETUP_FAILURE,
    UNKNOWN,
    UNKNOWN_EVENT_KINDS,
    CauseAlert,
    CauseGroupCount,
    NoDeliverySummary,
    cause_alerts,
    classify_cause,
    classify_no_delivery,
    hourly_failure_rates,
)

HOUR = 3600
BASE = 3600 * 400  # An arbitrary whole hour, far from epoch boundaries.
BASE_HOUR = BASE // HOUR


def ev(hour, kind, **extra):
    """A failure event at window hour ``hour`` of the given kind."""
    return {"timestamp": BASE + hour * HOUR, "event": kind, **extra}


def setup_events(hour, count, kind="setup_failure"):
    return [ev(hour, kind) for _ in range(count)]


def alerts_of(events, **options):
    return cause_alerts(events, options or None)


# ---------------------------------------------------------------------------
# Cause-group constants
# ---------------------------------------------------------------------------


def test_cause_groups_are_ordered_and_known_groups_are_explicit():
    assert CAUSE_GROUPS == ("setup_failure", "queue_timeout", "lease_expiration", "unknown")
    assert KNOWN_CAUSE_GROUPS == (SETUP_FAILURE, QUEUE_TIMEOUT, LEASE_EXPIRATION)
    assert UNKNOWN not in KNOWN_CAUSE_GROUPS


def test_event_kinds_name_only_known_cause_groups():
    assert set(EVENT_KINDS) & set(UNKNOWN_EVENT_KINDS) == set()
    assert set(EVENT_KINDS.values()) == set(KNOWN_CAUSE_GROUPS)
    for kind, group in EVENT_KINDS.items():
        assert kind and kind == kind.lower()
        assert group in KNOWN_CAUSE_GROUPS


def test_group_names_are_event_kinds_for_their_own_group():
    for group in KNOWN_CAUSE_GROUPS:
        assert EVENT_KINDS[group] == group


def test_unknown_event_kinds_all_name_the_unknown_group():
    assert UNKNOWN_EVENT_KINDS
    assert set(UNKNOWN_EVENT_KINDS.values()) == {UNKNOWN}
    assert UNKNOWN in UNKNOWN_EVENT_KINDS


def test_every_known_group_has_reason_keywords_and_unknown_has_none():
    for group in KNOWN_CAUSE_GROUPS:
        assert REASON_KEYWORDS[group], group
    assert UNKNOWN not in REASON_KEYWORDS


# ---------------------------------------------------------------------------
# classify_cause: explicit event kinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "expected"), sorted(EVENT_KINDS.items()))
def test_every_documented_event_kind_is_classified(kind, expected):
    assert classify_cause(ev(0, kind)) == expected


@pytest.mark.parametrize(("kind", "expected"), sorted(UNKNOWN_EVENT_KINDS.items()))
def test_every_documented_unknown_kind_is_classified(kind, expected):
    assert classify_cause(ev(0, kind)) == expected


def test_every_documented_event_kind_is_checked_by_name():
    cases = {
        "setup_failure": SETUP_FAILURE,
        "setup_failed": SETUP_FAILURE,
        "setup_error": SETUP_FAILURE,
        "setup_timeout": SETUP_FAILURE,
        "environment_setup_failure": SETUP_FAILURE,
        "queue_timeout": QUEUE_TIMEOUT,
        "queue_timed_out": QUEUE_TIMEOUT,
        "queue_expired": QUEUE_TIMEOUT,
        "enqueue_timeout": QUEUE_TIMEOUT,
        "wait_timeout": QUEUE_TIMEOUT,
        "lease_expiration": LEASE_EXPIRATION,
        "lease_expired": LEASE_EXPIRATION,
        "lease_timeout": LEASE_EXPIRATION,
        "lease_lapsed": LEASE_EXPIRATION,
    }
    for kind, expected in cases.items():
        assert EVENT_KINDS[kind] == expected, kind
        assert classify_cause(ev(0, kind)) == expected


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("setup_failure", SETUP_FAILURE),
        ("queue_timeout", QUEUE_TIMEOUT),
        ("lease_expiration", LEASE_EXPIRATION),
        ("unknown", UNKNOWN),
    ],
)
def test_event_kinds_ignore_case_and_separators(kind, expected):
    variant = f"  {kind.upper().replace('_', '-')}  "
    assert classify_cause(ev(0, variant)) == expected


def test_lease_timeout_is_a_lease_expiration_never_a_queue_timeout():
    assert classify_cause(ev(0, "lease_timeout")) == LEASE_EXPIRATION
    assert classify_cause(ev(0, "lease_timeout")) != QUEUE_TIMEOUT


def test_unrecognised_event_kind_without_a_reason_is_unknown():
    assert classify_cause({"timestamp": 0, "event": "no_delivery"}) == UNKNOWN
    assert classify_cause({"timestamp": 0, "event": "something else"}) == UNKNOWN
    assert classify_cause(ev(0, "unknown", reason="   ")) == UNKNOWN
    assert classify_cause(ev(0, "unknown", reason="the run ended without a verdict")) == UNKNOWN


def test_extra_keys_are_ignored():
    event = ev(0, "queue_timeout", job_id="job-1", attempt=3, note="kept out of results")
    assert classify_cause(event) == QUEUE_TIMEOUT
    summary = classify_no_delivery([event])
    assert summary.total == 1
    assert summary.to_dict()["groups"][1] == {
        "cause_group": QUEUE_TIMEOUT,
        "count": 1,
        "share": 1.0,
    }


# ---------------------------------------------------------------------------
# classify_cause: cause field, reason fallback and precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cause", "expected"),
    [
        ("setup_failure", SETUP_FAILURE),
        ("  Queue-Timeout ", QUEUE_TIMEOUT),
        ("lease expiration", LEASE_EXPIRATION),
        ("unknown", UNKNOWN),
    ],
)
def test_explicit_cause_wins_over_an_unrecognised_event_kind(cause, expected):
    assert classify_cause(ev(0, "no_delivery", cause=cause)) == expected
    assert classify_cause(ev(0, "unknown", cause=cause)) == expected


def test_explicit_cause_matching_the_event_kind_is_accepted():
    assert classify_cause(ev(0, "lease_timeout", cause="lease_expiration")) == LEASE_EXPIRATION
    assert classify_cause(ev(0, "unknown", cause="unknown")) == UNKNOWN


def test_explicit_cause_contradicting_a_specific_event_kind_raises():
    with pytest.raises(ValueError, match="contradicts"):
        classify_cause(ev(0, "lease_expired", cause="queue_timeout"))
    with pytest.raises(ValueError, match="contradicts"):
        classify_cause(ev(0, "setup_failure", cause="queue_timeout"))


@pytest.mark.parametrize("cause", ["setup_error", "setup_failed", "Setup-Timeout"])
def test_cause_field_only_accepts_group_names(cause):
    # ``setup_error`` is an event kind for setup_failure, not a cause group
    # name; the ``cause`` field names one of CAUSE_GROUPS and nothing else.
    assert EVENT_KINDS[cause.lower().replace("-", "_")] == SETUP_FAILURE
    with pytest.raises(ValueError, match="unknown cause"):
        classify_cause(ev(0, "unknown", cause=cause))


@pytest.mark.parametrize("kind", ["unknown", "no_delivery", "other", "an unlisted kind"])
def test_explicit_unknown_cause_is_allowed_when_the_event_kind_names_no_group(kind):
    assert classify_cause(ev(0, kind, cause="unknown")) == UNKNOWN
    assert classify_cause(ev(0, kind, cause="unknown", reason="lease expired")) == UNKNOWN


def test_explicit_unknown_cause_contradicting_event_kind_raises():
    with pytest.raises(ValueError, match="contradicts"):
        classify_cause(ev(0, "setup_failure", cause="unknown"))


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("setup failed before the replay began", SETUP_FAILURE),
        ("ModuleNotFoundError: No module named 'replay_helpers'", SETUP_FAILURE),
        ("command not found while bootstrapping", SETUP_FAILURE),
        ("queue timeout after waiting for a lease", QUEUE_TIMEOUT),
        ("work waited too long in the queue", QUEUE_TIMEOUT),
        ("the lease expired before delivery", LEASE_EXPIRATION),
        ("The Lease Lapsed during the run", LEASE_EXPIRATION),
    ],
)
def test_reason_keywords_identify_a_group(reason, expected):
    assert classify_cause(ev(0, "no_delivery", reason=reason)) == expected


@pytest.mark.parametrize("kind", ["unknown", "no_delivery", "other", "an unlisted kind"])
def test_unrecognised_event_kinds_fall_back_to_the_reason(kind):
    assert classify_cause(ev(0, kind, reason="queue timed out")) == QUEUE_TIMEOUT


def test_reason_is_not_consulted_when_the_event_kind_names_a_group():
    event = ev(0, "setup_failure", reason="the lease expired")
    assert classify_cause(event) == SETUP_FAILURE
    assert classify_cause(ev(0, "lease_expired", reason="queue timeout")) == LEASE_EXPIRATION


def test_reason_matching_several_groups_uses_priority_order():
    reason = "the lease expired after a queue timeout that followed a setup failed error"
    assert classify_cause(ev(0, "no_delivery", reason=reason)) == SETUP_FAILURE
    reason = "the lease expired after a queue timeout"
    assert classify_cause(ev(0, "no_delivery", reason=reason)) == QUEUE_TIMEOUT


def test_blank_or_missing_reason_has_no_signal():
    assert classify_cause({"timestamp": 0, "event": "unknown", "reason": None}) == UNKNOWN
    assert classify_cause({"timestamp": 0, "event": "unknown", "reason": ""}) == UNKNOWN
    assert classify_cause({"timestamp": 0, "event": "unknown"}) == UNKNOWN


def test_accepts_objects_and_any_iterable():
    event = SimpleNamespace(timestamp=BASE, event="queue_timeout", reason=None)
    assert classify_cause(event) == QUEUE_TIMEOUT
    events = (SimpleNamespace(timestamp=BASE, event="setup_failure") for _ in range(3))
    summary = classify_no_delivery(events)
    assert summary.total == 3
    assert summary.count(SETUP_FAILURE) == 3


# ---------------------------------------------------------------------------
# classify_cause / classify_no_delivery: invalid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event", [None, 3, 1.5, True, "queue_timeout", b"x"])
def test_non_mapping_events_raise_type_error(event):
    with pytest.raises(TypeError):
        classify_cause(event)
    with pytest.raises(TypeError):
        classify_no_delivery([event])


@pytest.mark.parametrize("bad", ["not-events", b"not-events", {"timestamp": 0}, 42])
def test_non_iterable_event_collections_raise_type_error(bad):
    with pytest.raises(TypeError):
        classify_no_delivery(bad)


def test_generator_input_is_consumed_once():
    events = (ev(0, "queue_timeout") for _ in range(4))
    summary = classify_no_delivery(events)
    assert summary.total == 4
    assert list(events) == []


@pytest.mark.parametrize("bad_kind", ["", "   ", None])
def test_blank_or_missing_event_kind_raises_value_error(bad_kind):
    with pytest.raises(ValueError, match="'event' must be a non-empty string"):
        classify_cause({"timestamp": BASE, "event": bad_kind})


@pytest.mark.parametrize("bad_kind", [7, 1.5, False, ["setup_failure"], {"kind": "x"}])
def test_non_string_event_kind_raises_type_error(bad_kind):
    with pytest.raises(TypeError, match="'event' must be a string"):
        classify_cause({"timestamp": BASE, "event": bad_kind})


@pytest.mark.parametrize("bad_cause", ["setup", "nope", "queue timed out", 1, False, ["x"]])
def test_malformed_cause_raises(bad_cause):
    event = ev(0, "unknown", cause=bad_cause)
    expected = ValueError if isinstance(bad_cause, str) else TypeError
    with pytest.raises(expected, match="cause"):
        classify_cause(event)


@pytest.mark.parametrize("blank_cause", ["", "   ", None])
def test_blank_or_missing_cause_is_ignored(blank_cause):
    assert classify_cause(ev(0, "queue_timeout", cause=blank_cause)) == QUEUE_TIMEOUT
    assert classify_cause(ev(0, "no_delivery", cause=blank_cause)) == UNKNOWN


@pytest.mark.parametrize("bad_reason", [5, ["queue timeout"], {"text": "queue timeout"}])
def test_non_string_reason_raises_type_error(bad_reason):
    with pytest.raises(TypeError, match="reason"):
        classify_cause(ev(0, "unknown", reason=bad_reason))


@pytest.mark.parametrize(
    "missing",
    [{}, {"event": "queue_timeout"}, {"timestamp": None, "event": "queue_timeout"}],
)
def test_missing_timestamp_raises_value_error(missing):
    with pytest.raises(ValueError, match="timestamp"):
        classify_cause(missing)


def test_missing_event_raises_value_error():
    with pytest.raises(ValueError, match="event"):
        classify_cause({"timestamp": BASE})


@pytest.mark.parametrize(
    "bad_timestamp",
    [-1, -0.001, float("nan"), float("inf"), float("-inf"), True, False, "3600", None, [0]],
)
def test_malformed_timestamp_raises_value_error(bad_timestamp):
    with pytest.raises(ValueError, match="timestamp"):
        classify_cause({"timestamp": bad_timestamp, "event": "queue_timeout"})


@pytest.mark.parametrize("good_timestamp", [0, 0.0, BASE, BASE + 0.5])
def test_numeric_timestamps_at_or_after_the_epoch_are_accepted(good_timestamp):
    assert classify_cause({"timestamp": good_timestamp, "event": "queue_timeout"}) == QUEUE_TIMEOUT


def test_epoch_boundary_timestamp_is_hour_zero():
    assert hourly_failure_rates([{"timestamp": 0, "event": "setup_failure"}]) == {
        0: {SETUP_FAILURE: 1.0, QUEUE_TIMEOUT: 0.0, LEASE_EXPIRATION: 0.0, UNKNOWN: 0.0}
    }
    assert hourly_failure_rates([{"timestamp": HOUR - 0.001, "event": "setup_failure"}]) == {
        0: {SETUP_FAILURE: 1.0, QUEUE_TIMEOUT: 0.0, LEASE_EXPIRATION: 0.0, UNKNOWN: 0.0}
    }
    assert list(hourly_failure_rates([{"timestamp": HOUR, "event": "setup_failure"}])) == [1]


def test_datetime_before_epoch_raises_value_error():
    with pytest.raises(ValueError, match="timestamp"):
        classify_cause({"timestamp": datetime(1969, 12, 31, 23), "event": "queue_timeout"})


def test_error_message_names_the_event_index():
    events = [ev(0, "setup_failure"), {"timestamp": BASE, "event": "queue_timeout", "cause": 3}]
    with pytest.raises(TypeError, match="event 1"):
        classify_no_delivery(events)


# ---------------------------------------------------------------------------
# classify_no_delivery
# ---------------------------------------------------------------------------


def test_empty_input_yields_zero_filled_summary():
    summary = classify_no_delivery([])
    assert summary == NoDeliverySummary(
        total=0,
        hours=0,
        groups=(
            CauseGroupCount(SETUP_FAILURE, 0, 0.0),
            CauseGroupCount(QUEUE_TIMEOUT, 0, 0.0),
            CauseGroupCount(LEASE_EXPIRATION, 0, 0.0),
            CauseGroupCount(UNKNOWN, 0, 0.0),
        ),
    )
    assert [item.cause_group for item in summary.groups] == list(CAUSE_GROUPS)
    assert summary.count(SETUP_FAILURE) == 0
    assert summary.to_dict() == {
        "total": 0,
        "hours": 0,
        "groups": [
            {"cause_group": group, "count": 0, "share": 0.0} for group in CAUSE_GROUPS
        ],
    }


def test_summary_counts_every_group_and_shares_sum_to_one():
    events = (
        setup_events(0, 3)
        + [ev(0, "queue_timeout"), ev(5, "queue_timeout")]
        + [ev(5, "lease_expired")]
        + [ev(9, "unknown"), ev(9, "no_delivery")]
    )
    summary = classify_no_delivery(events)
    assert summary.total == 8
    assert summary.hours == 10  # window hours 0..9 inclusive
    assert [(item.cause_group, item.count) for item in summary.groups] == [
        (SETUP_FAILURE, 3),
        (QUEUE_TIMEOUT, 2),
        (LEASE_EXPIRATION, 1),
        (UNKNOWN, 2),
    ]
    assert summary.count(QUEUE_TIMEOUT) == 2
    assert summary.count(UNKNOWN) == 2
    assert math.isclose(sum(item.share for item in summary.groups), 1.0)
    assert math.isclose(summary.groups[0].share, 3 / 8)


def test_unrecognised_failures_stay_in_the_total():
    summary = classify_no_delivery([ev(0, "unknown"), ev(1, "no_delivery")])
    assert summary.total == 2
    assert summary.count(UNKNOWN) == 2


def test_summary_hours_span_the_first_and_last_failure():
    single = classify_no_delivery([ev(7, "queue_timeout")])
    assert single.hours == 1
    spaced = classify_no_delivery([ev(2, "queue_timeout"), ev(6, "lease_expired")])
    assert spaced.hours == 5


def test_summary_count_rejects_unknown_group():
    summary = classify_no_delivery([])
    with pytest.raises(ValueError, match="unknown cause group"):
        summary.count("not_a_group")


def test_summary_to_dict_is_plain_and_json_friendly():
    summary = classify_no_delivery([ev(0, "queue_timeout")])
    data = summary.to_dict()
    assert data == {
        "total": 1,
        "hours": 1,
        "groups": [
            {"cause_group": "setup_failure", "count": 0, "share": 0.0},
            {"cause_group": "queue_timeout", "count": 1, "share": 1.0},
            {"cause_group": "lease_expiration", "count": 0, "share": 0.0},
            {"cause_group": "unknown", "count": 0, "share": 0.0},
        ],
    }
    assert json.loads(json.dumps(data)) == data


def test_summary_accepts_an_options_mapping_and_rejects_unknown_keys():
    events = [ev(0, "queue_timeout")]
    assert classify_no_delivery(events, None) == classify_no_delivery(events, {})
    assert classify_no_delivery(events, {"quiet": True}).total == 1
    with pytest.raises(ValueError, match="unknown options"):
        classify_no_delivery(events, {"window": 24})
    with pytest.raises(TypeError, match="options"):
        classify_no_delivery(events, ["quiet"])


def test_summary_is_independent_of_input_order():
    events = [ev(0, "setup_failure"), ev(0, "queue_timeout"), ev(3, "lease_expired")]
    forward = classify_no_delivery(events)
    backward = classify_no_delivery(list(reversed(events)))
    assert forward == backward


def test_timestamps_inside_one_hour_share_a_bucket():
    summary = classify_no_delivery(
        [
            {"timestamp": 0, "event": "queue_timeout"},
            {"timestamp": HOUR - 1, "event": "queue_timeout"},
            {"timestamp": HOUR, "event": "queue_timeout"},
        ]
    )
    assert summary.hours == 2
    assert hourly_failure_rates([{"timestamp": HOUR - 1, "event": "queue_timeout"}]) == {
        0: {SETUP_FAILURE: 0.0, QUEUE_TIMEOUT: 1.0, LEASE_EXPIRATION: 0.0, UNKNOWN: 0.0}
    }


def test_datetime_timestamps_are_taken_as_utc():
    naive = datetime(2024, 1, 1, 0, 30, 0)
    aware = datetime(2024, 1, 1, 1, 30, 0, tzinfo=timezone.utc)
    shifted = datetime(2024, 1, 1, 2, 30, 0, tzinfo=timezone(timedelta(hours=1)))
    events = [
        {"timestamp": naive, "event": "queue_timeout"},
        {"timestamp": aware, "event": "queue_timeout"},
        {"timestamp": shifted, "event": "queue_timeout"},
    ]
    rates = hourly_failure_rates(events)
    # 2024-01-01 UTC: 00:00 is hour 473352, 01:00 is hour 473353.
    assert list(rates) == [473352, 473353]
    assert rates[473352][QUEUE_TIMEOUT] == 1.0
    assert rates[473353][QUEUE_TIMEOUT] == 2.0


# ---------------------------------------------------------------------------
# hourly_failure_rates
# ---------------------------------------------------------------------------


def test_hourly_rates_of_empty_input_is_empty():
    assert hourly_failure_rates([]) == {}


def test_hourly_rates_fill_every_window_hour_and_group():
    events = [
        ev(0, "setup_failure"),
        ev(0, "setup_failure"),
        ev(2, "queue_timeout"),
        ev(4, "lease_expired"),
    ]
    rates = hourly_failure_rates(events)
    hours = [BASE_HOUR + offset for offset in range(5)]
    assert list(rates) == hours
    for hour in hours:
        assert list(rates[hour]) == list(CAUSE_GROUPS)
    assert rates[hours[0]] == {
        SETUP_FAILURE: 2.0,
        QUEUE_TIMEOUT: 0.0,
        LEASE_EXPIRATION: 0.0,
        UNKNOWN: 0.0,
    }
    assert rates[hours[1]][SETUP_FAILURE] == 0.0  # the empty hour is kept as zero
    assert rates[hours[2]][QUEUE_TIMEOUT] == 1.0
    assert rates[hours[3]] == dict.fromkeys(CAUSE_GROUPS, 0.0)
    assert rates[hours[4]][LEASE_EXPIRATION] == 1.0


def test_hourly_rates_are_a_single_hour_window_for_one_event():
    rates = hourly_failure_rates([ev(3, "unknown")])
    assert rates == {
        BASE_HOUR + 3: {
            SETUP_FAILURE: 0.0,
            QUEUE_TIMEOUT: 0.0,
            LEASE_EXPIRATION: 0.0,
            UNKNOWN: 1.0,
        }
    }


# ---------------------------------------------------------------------------
# cause_alerts: rate-of-change rules
# ---------------------------------------------------------------------------


def test_alerts_need_at_least_two_window_hours():
    assert alerts_of([]) == ()
    assert alerts_of(setup_events(0, 2)) == ()
    assert alerts_of(setup_events(0, 50) + setup_events(0, 50)) == ()
    # A flat group rate never alerts.
    assert alerts_of(setup_events(0, 3) + setup_events(1, 3)) == ()


def test_increase_alert_carries_the_rate_math():
    events = setup_events(0, 2) + setup_events(1, 4)
    alerts = alerts_of(events)
    assert alerts == (
        CauseAlert(
            hour=BASE_HOUR + 1,
            previous_hour=BASE_HOUR,
            cause_group=SETUP_FAILURE,
            previous_count=2,
            count=4,
            previous_rate=2.0,
            rate=4.0,
            rate_of_change=1.0,
            threshold=DEFAULT_RATE_CHANGE_THRESHOLD,
            min_rate=DEFAULT_MIN_RATE,
            direction=INCREASE,
        ),
    )
    alert = alerts[0]
    assert alert.hour_of_day == (BASE_HOUR + 1) % 24
    assert alert.direction == INCREASE
    assert alert.rate_of_change == pytest.approx(
        (alert.rate - alert.previous_rate) / alert.previous_rate
    )


def test_decrease_alert_carries_the_rate_math():
    events = setup_events(0, 4) + setup_events(1, 2)
    (alert,) = alerts_of(events)
    assert alert.cause_group == SETUP_FAILURE
    assert (alert.previous_count, alert.count) == (4, 2)
    assert (alert.previous_rate, alert.rate) == (4.0, 2.0)
    assert alert.rate_of_change == pytest.approx(-0.5)
    assert alert.direction == DECREASE


def test_ratio_exactly_at_the_threshold_boundary_alerts():
    events = setup_events(0, 4) + setup_events(1, 6)  # +50% exactly
    (alert,) = alerts_of(events, rate_change_threshold=0.5)
    assert alert.rate_of_change == pytest.approx(0.5)
    assert alert.direction == INCREASE


def test_ratio_just_below_the_threshold_does_not_alert():
    events = setup_events(0, 4) + setup_events(1, 6)  # +0.5
    assert alerts_of(events, rate_change_threshold=0.5000001) == ()


def test_default_threshold_ignores_small_moves():
    events = setup_events(0, 4) + setup_events(1, 5)  # +25%
    assert DEFAULT_RATE_CHANGE_THRESHOLD == 0.5
    assert alerts_of(events) == ()
    (alert,) = alerts_of(events, rate_change_threshold=0.25)
    assert alert.rate_of_change == pytest.approx(0.25)


def test_threshold_applies_to_falling_rates_too():
    events = setup_events(0, 4) + setup_events(1, 2)  # -50% exactly
    (alert,) = alerts_of(events, rate_change_threshold=0.5)
    assert alert.direction == DECREASE
    assert alerts_of(events, rate_change_threshold=0.5000001) == ()
    assert alerts_of(setup_events(0, 4) + setup_events(1, 3)) == ()  # -25%


def test_zero_threshold_alerts_on_any_positive_ratio():
    events = setup_events(0, 3) + setup_events(1, 4)  # +33%
    (alert,) = alerts_of(events, rate_change_threshold=0)
    assert alert.direction == INCREASE
    assert alert.threshold == 0.0


def test_jump_from_zero_alerts_without_a_ratio():
    events = [ev(0, "queue_timeout"), ev(1, "lease_expired"), ev(1, "lease_expired")]
    alerts = alerts_of(events)
    by_group = {alert.cause_group: alert for alert in alerts}
    jump = by_group[LEASE_EXPIRATION]
    assert jump.previous_count == 0
    assert jump.count == 2
    assert (jump.previous_rate, jump.rate) == (0.0, 2.0)
    assert jump.rate_of_change is None
    assert jump.direction == INCREASE
    assert jump.hour == BASE_HOUR + 1
    # The group that went quiet drops by the full ratio.
    drop = by_group[QUEUE_TIMEOUT]
    assert drop.rate_of_change == -1.0
    assert drop.direction == DECREASE


def test_jump_from_zero_ignores_a_high_threshold_and_min_rate():
    events = [
        ev(0, "setup_failure"),
        ev(0, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "queue_timeout"),
    ]
    assert ALERT_MIN_RATE == 1.0
    alerts = alerts_of(events, rate_change_threshold=100.0, min_rate=5.0)
    (jump,) = alerts
    assert jump.cause_group == QUEUE_TIMEOUT
    assert jump.rate_of_change is None
    assert jump.direction == INCREASE
    assert jump.rate == 1.0
    # The same window without the queue failure raises nothing at all.
    assert alerts_of(events[:-1], rate_change_threshold=100.0, min_rate=5.0) == ()


def test_zero_to_positive_is_a_jump_from_zero_even_when_the_window_starts_elsewhere():
    events = [ev(0, "setup_failure"), ev(1, "queue_timeout")]
    alerts = alerts_of(events)
    assert len(alerts) == 2
    by_group = {alert.cause_group: alert for alert in alerts}
    assert by_group[QUEUE_TIMEOUT].rate_of_change is None
    assert by_group[QUEUE_TIMEOUT].direction == INCREASE
    assert by_group[SETUP_FAILURE].rate_of_change == -1.0
    assert by_group[SETUP_FAILURE].direction == DECREASE


def test_empty_window_hours_between_failures_are_part_of_the_series():
    events = setup_events(0, 1) + setup_events(3, 3)
    alerts = alerts_of(events)
    # Hours 1: 1 -> 0, hour 2: 0 -> 0 (no alert), hour 3: 0 -> 3 (jump from zero).
    assert [
        (alert.hour - BASE_HOUR, alert.direction, alert.rate_of_change) for alert in alerts
    ] == [(1, DECREASE, -1.0), (3, INCREASE, None)]


def test_alerts_are_ordered_by_hour_then_group_priority():
    events = [
        ev(0, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "unknown"),
        ev(2, "lease_expired"),
        ev(2, "queue_timeout"),
        ev(2, "setup_failure"),
        ev(2, "setup_failure"),
    ]
    alerts = alerts_of(events)
    assert [(alert.hour - BASE_HOUR, alert.cause_group, alert.direction) for alert in alerts] == [
        (1, UNKNOWN, INCREASE),  # 0 -> 1, a jump from zero
        (2, SETUP_FAILURE, INCREASE),  # 1 -> 2, +1.0
        (2, QUEUE_TIMEOUT, INCREASE),  # 0 -> 1, a jump from zero
        (2, LEASE_EXPIRATION, INCREASE),  # 0 -> 1, a jump from zero
        (2, UNKNOWN, DECREASE),  # 1 -> 0
    ]


def test_group_priority_breaks_same_hour_ties():
    events = [
        ev(0, "setup_failure"),
        ev(0, "setup_failure"),
        ev(0, "queue_timeout"),
        ev(0, "queue_timeout"),
        ev(0, "lease_expired"),
        ev(0, "lease_expired"),
        ev(1, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "setup_failure"),
        ev(1, "queue_timeout"),
        ev(1, "queue_timeout"),
        ev(1, "queue_timeout"),
        ev(1, "queue_timeout"),
        ev(1, "lease_expired"),
        ev(1, "lease_expired"),
        ev(1, "lease_expired"),
        ev(1, "lease_expired"),
    ]
    alerts = alerts_of(events)
    assert [(alert.hour - BASE_HOUR, alert.cause_group) for alert in alerts] == [
        (1, SETUP_FAILURE),
        (1, QUEUE_TIMEOUT),
        (1, LEASE_EXPIRATION),
    ]
    assert all(alert.direction == INCREASE for alert in alerts)


def test_alerts_are_deterministic_and_order_independent():
    events = (
        setup_events(0, 3)
        + setup_events(1, 1)
        + setup_events(2, 4)
        + [ev(1, "queue_timeout"), ev(2, "queue_timeout"), ev(2, "queue_timeout")]
    )
    first = cause_alerts(events)
    second = cause_alerts(list(reversed(events)))
    assert first == second
    assert cause_alerts(events) == first


def test_quiet_reports_only_increases():
    events = setup_events(0, 4) + setup_events(1, 1) + setup_events(2, 3)
    loud = alerts_of(events)
    quiet = alerts_of(events, quiet=True)
    assert [alert.direction for alert in loud] == [DECREASE, INCREASE]
    assert [alert.direction for alert in quiet] == [INCREASE]
    assert quiet[0].hour == BASE_HOUR + 2


def test_min_rate_mutes_small_groups_on_ratio_alerts():
    events = setup_events(0, 1) + setup_events(1, 3)  # 1 -> 3 per hour
    (alert,) = alerts_of(events)
    assert alert.rate_of_change == 2.0
    assert alerts_of(events, min_rate=1.5) == ()
    # Exactly at the floor (previous rate 1.0) the alert is kept.
    (floored,) = alerts_of(events, min_rate=1.0)
    assert floored.min_rate == 1.0
    assert alerts_of(setup_events(0, 2) + setup_events(1, 3), min_rate=1.0) != ()
    assert alerts_of(setup_events(0, 2) + setup_events(1, 4), min_rate=2.0) != ()
    assert alerts_of(setup_events(0, 2) + setup_events(1, 3), min_rate=2.0) != ()
    assert alerts_of(setup_events(0, 2) + setup_events(1, 4), min_rate=2.5) == ()


def test_alert_threshold_and_min_rate_are_recorded():
    (alert,) = alerts_of(
        setup_events(0, 2) + setup_events(1, 4), rate_change_threshold=0.25, min_rate=1
    )
    assert alert.threshold == 0.25
    assert alert.min_rate == 1.0
    assert isinstance(alert.threshold, float)
    assert isinstance(alert.min_rate, float)


def test_alert_to_dict_is_plain_and_json_friendly():
    (alert,) = alerts_of(setup_events(0, 2) + setup_events(1, 4))
    data = alert.to_dict()
    assert set(data) == {
        "hour",
        "hour_of_day",
        "previous_hour",
        "cause_group",
        "previous_count",
        "count",
        "previous_rate",
        "rate",
        "rate_of_change",
        "threshold",
        "min_rate",
        "direction",
    }
    assert data["hour"] == alert.hour
    assert data["hour_of_day"] == alert.hour % 24
    assert data["cause_group"] == SETUP_FAILURE
    assert data["direction"] == INCREASE
    assert json.loads(json.dumps(data)) == data


def test_alert_hour_of_day_wraps_midnight():
    start = 24 * 41 + 22  # 22:00 on an arbitrary day
    events = [
        {"timestamp": start * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 1) * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 1) * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 2) * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 2) * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 2) * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 2) * HOUR, "event": "setup_failure"},
        {"timestamp": (start + 2) * HOUR, "event": "setup_failure"},
    ]
    alerts = alerts_of(events)
    assert [(alert.hour, alert.hour_of_day, alert.direction) for alert in alerts] == [
        (start + 1, 23, INCREASE),
        (start + 2, 0, INCREASE),
    ]


# ---------------------------------------------------------------------------
# cause_alerts / hourly_failure_rates: options and invalid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"window": 24},
        {"threshold": 0.5},
        {"min_rate": 1.0, "bogus": True},
    ],
)
def test_unknown_options_raise_value_error(options):
    with pytest.raises(ValueError, match="unknown options"):
        cause_alerts([], options)
    with pytest.raises(ValueError, match="unknown options"):
        hourly_failure_rates([], options)


@pytest.mark.parametrize("options", [["quiet"], "quiet", 1, object()])
def test_non_mapping_options_raise_type_error(options):
    with pytest.raises(TypeError, match="options"):
        cause_alerts([], options)
    with pytest.raises(TypeError, match="options"):
        hourly_failure_rates([], options)


@pytest.mark.parametrize(
    ("name", "bad", "expected"),
    [
        ("rate_change_threshold", -0.1, ValueError),
        ("rate_change_threshold", float("nan"), ValueError),
        ("rate_change_threshold", float("inf"), ValueError),
        ("rate_change_threshold", True, TypeError),
        ("rate_change_threshold", "0.5", TypeError),
        ("rate_change_threshold", None, TypeError),
        ("min_rate", -1, ValueError),
        ("min_rate", float("inf"), ValueError),
        ("min_rate", False, TypeError),
        ("min_rate", "2", TypeError),
        ("quiet", 1, TypeError),
        ("quiet", "yes", TypeError),
        ("quiet", None, TypeError),
    ],
)
def test_malformed_options_raise(name, bad, expected):
    with pytest.raises(expected, match=name):
        cause_alerts([], {name: bad})
    with pytest.raises(expected, match=name):
        classify_no_delivery([], {name: bad})
    with pytest.raises(expected, match=name):
        hourly_failure_rates([], {name: bad})


def test_valid_option_types_are_accepted():
    events = setup_events(0, 2) + setup_events(1, 3)
    assert cause_alerts(events, {"rate_change_threshold": 0, "min_rate": 0, "quiet": False})
    assert cause_alerts(events, None) == cause_alerts(events, {})


def test_alerts_validate_events_like_the_summary():
    with pytest.raises(ValueError, match="timestamp"):
        cause_alerts([{"event": "queue_timeout"}])
    with pytest.raises(TypeError, match="events"):
        cause_alerts("not-events")
    with pytest.raises(ValueError, match="timestamp"):
        hourly_failure_rates([{"event": "queue_timeout"}])


def test_a_mapping_is_not_an_event_collection():
    with pytest.raises(TypeError):
        classify_no_delivery({"timestamp": BASE, "event": "queue_timeout"})


# ---------------------------------------------------------------------------
# Combined workflow
# ---------------------------------------------------------------------------


def test_replay_report_fixture_groups_causes_and_raises_alerts():
    """A small replay of lost deliveries in the public repo through Graded."""
    start = 24 * 100  # 00:00 on an arbitrary day
    hour0, hour1, hour2 = start * HOUR, (start + 1) * HOUR, (start + 2) * HOUR
    events = [
        # Hour 0: two setup failures in the private repo and a queue timeout.
        {"timestamp": hour0, "event": "setup_failed", "reason": "ModuleNotFoundError"},
        {"timestamp": hour0 + 1800, "event": "no_delivery", "cause": "setup_failure"},
        {"timestamp": hour0 + 2400, "event": "unknown", "reason": "queue timeout"},
        # Hour 1: an unattributed loss.
        {"timestamp": hour1, "event": "other"},
        # Hour 2: lease expirations start arriving.
        {"timestamp": hour2, "event": "lease_timeout"},
        {"timestamp": hour2 + 60, "event": "lease_expired"},
        {"timestamp": hour2 + 120, "event": "no_delivery", "reason": "the lease lapsed"},
    ]

    summary = classify_no_delivery(events)
    assert summary.total == 7
    assert summary.hours == 3
    assert {item.cause_group: item.count for item in summary.groups} == {
        SETUP_FAILURE: 2,
        QUEUE_TIMEOUT: 1,
        LEASE_EXPIRATION: 3,
        UNKNOWN: 1,
    }

    rates = hourly_failure_rates(events)
    assert rates[start] == {
        SETUP_FAILURE: 2.0,
        QUEUE_TIMEOUT: 1.0,
        LEASE_EXPIRATION: 0.0,
        UNKNOWN: 0.0,
    }
    assert rates[start + 1] == {
        SETUP_FAILURE: 0.0,
        QUEUE_TIMEOUT: 0.0,
        LEASE_EXPIRATION: 0.0,
        UNKNOWN: 1.0,
    }
    assert rates[start + 2] == {
        SETUP_FAILURE: 0.0,
        QUEUE_TIMEOUT: 0.0,
        LEASE_EXPIRATION: 3.0,
        UNKNOWN: 0.0,
    }

    alerts = cause_alerts(events)
    assert [(alert.hour - start, alert.cause_group, alert.direction) for alert in alerts] == [
        (1, SETUP_FAILURE, DECREASE),  # 2 -> 0
        (1, QUEUE_TIMEOUT, DECREASE),  # 1 -> 0
        (1, UNKNOWN, INCREASE),  # 0 -> 1, a jump from zero
        (2, LEASE_EXPIRATION, INCREASE),  # 0 -> 3, a jump from zero
        (2, UNKNOWN, DECREASE),  # 1 -> 0
    ]
    by_key = {(alert.hour - start, alert.cause_group): alert for alert in alerts}
    assert by_key[(1, SETUP_FAILURE)].rate_of_change == -1.0
    assert by_key[(1, QUEUE_TIMEOUT)].rate_of_change == -1.0
    assert by_key[(1, UNKNOWN)].rate_of_change is None
    assert by_key[(2, LEASE_EXPIRATION)].rate_of_change is None
    assert by_key[(2, LEASE_EXPIRATION)].rate == 3.0
    assert by_key[(2, UNKNOWN)].rate_of_change == -1.0
    # setup_failure and queue_timeout stay at zero in hour 2: no alert.
    assert (2, SETUP_FAILURE) not in by_key
    assert (2, QUEUE_TIMEOUT) not in by_key

    quiet = cause_alerts(events, {"quiet": True})
    assert [(alert.hour - start, alert.cause_group) for alert in quiet] == [
        (1, UNKNOWN),
        (2, LEASE_EXPIRATION),
    ]
    assert cause_alerts(list(reversed(events))) == alerts

    report = {
        "summary": summary.to_dict(),
        # JSON object keys are strings, so hour keys are written as text.
        "rate_table": {str(hour): dict(rates[hour]) for hour in sorted(rates)},
        "alerts": [alert.to_dict() for alert in alerts],
    }
    assert json.loads(json.dumps(report)) == report
    assert report["summary"]["groups"][3] == {
        "cause_group": UNKNOWN,
        "count": 1,
        "share": 1 / 7,
    }
    assert report["alerts"][0] == {
        "hour": start + 1,
        "hour_of_day": (start + 1) % 24,
        "previous_hour": start,
        "cause_group": SETUP_FAILURE,
        "previous_count": 2,
        "count": 0,
        "previous_rate": 2.0,
        "rate": 0.0,
        "rate_of_change": -1.0,
        "threshold": DEFAULT_RATE_CHANGE_THRESHOLD,
        "min_rate": DEFAULT_MIN_RATE,
        "direction": DECREASE,
    }
