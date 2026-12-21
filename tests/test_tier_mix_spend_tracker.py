import decimal
from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay.tier_mix_spend_tracker import (
    SIGNATURE,
    TIER_PRIVATE_REPO,
    TIER_PUBLIC_REPO,
    TierMixReport,
    format_tier_mix_report,
    track_tier_mix,
)

CAPS = {TIER_PUBLIC_REPO: 100, TIER_PRIVATE_REPO: 50}


def rec(day, tier, spend, deliveries):
    return {"day": day, "tier": tier, "spend": spend, "deliveries": deliveries}


def pub(day, spend, deliveries=0):
    return rec(day, TIER_PUBLIC_REPO, spend, deliveries)


def priv(day, spend, deliveries=0):
    return rec(day, TIER_PRIVATE_REPO, spend, deliveries)


def test_empty_records_give_empty_report():
    report = track_tier_mix([], CAPS, window_days=3)
    assert report == TierMixReport(window_days=3, days=())


def test_single_day_shares_and_cap_utilization():
    report = track_tier_mix([pub(0, 60, 3), priv(0, 40, 1)], CAPS)
    (day,) = report.days
    assert day.day == 0 and day.window_days == 1
    assert day.public_repo.spend_share_pct == Decimal("60.00")
    assert day.private_repo.spend_share_pct == Decimal("40.00")
    assert day.public_repo.delivery_share_pct == Decimal("75.00")
    assert day.private_repo.delivery_share_pct == Decimal("25.00")
    assert day.public_repo.cap_utilization_pct == Decimal("60.00")
    assert day.private_repo.cap_utilization_pct == Decimal("80.00")
    assert day.public_repo.rolling_cap_utilization_pct == Decimal("60.00")
    assert not day.private_repo.cap_exceeded


def test_records_on_same_day_are_summed_in_any_order():
    records = [priv(1, 10, 1), pub(0, 5, 1), pub(1, 0.1, 1), pub(1, 0.2, 2)]
    report = track_tier_mix(records, CAPS)
    assert [d.day for d in report.days] == [0, 1]
    day1 = report.days[1]
    assert day1.public_repo.spend == Decimal("0.3")
    assert day1.public_repo.deliveries == 3
    assert day1.private_repo.deliveries == 1


def test_rolling_window_drops_old_days_and_fills_gaps():
    records = [pub(0, 30, 3), priv(0, 10, 1), priv(3, 20, 2)]
    report = track_tier_mix(records, CAPS, window_days=2)
    assert [d.day for d in report.days] == [0, 1, 2, 3]
    assert [d.window_days for d in report.days] == [1, 2, 2, 2]

    day1 = report.days[1]
    assert day1.public_repo.spend == 0 and day1.public_repo.deliveries == 0
    assert day1.public_repo.rolling_spend == Decimal(30)
    assert day1.public_repo.spend_share_pct == Decimal("75.00")
    assert day1.public_repo.rolling_cap_utilization_pct == Decimal("15.00")
    assert day1.private_repo.rolling_cap_utilization_pct == Decimal("10.00")

    day2 = report.days[2]
    assert day2.public_repo.spend_share_pct is None
    assert day2.public_repo.delivery_share_pct is None
    assert day2.public_repo.rolling_cap_utilization_pct == Decimal("0.00")

    day3 = report.days[3]
    assert day3.private_repo.spend_share_pct == Decimal("100.00")
    assert day3.public_repo.spend_share_pct == Decimal("0.00")
    assert day3.private_repo.delivery_share_pct == Decimal("100.00")
    assert day3.private_repo.rolling_cap_utilization_pct == Decimal("20.00")


def test_report_starts_at_first_recorded_day():
    report = track_tier_mix([pub(5, 1), pub(7, 1)], CAPS)
    assert [d.day for d in report.days] == [5, 6, 7]


def test_spend_without_deliveries_has_no_delivery_share():
    (day,) = track_tier_mix([pub(0, 10), priv(0, 10)], CAPS).days
    assert day.public_repo.spend_share_pct == Decimal("50.00")
    assert day.public_repo.delivery_share_pct is None


def test_percentages_round_half_up():
    (day,) = track_tier_mix([pub(0, 1, 1), priv(0, 2, 2)], CAPS).days
    assert day.public_repo.spend_share_pct == Decimal("33.33")
    assert day.private_repo.spend_share_pct == Decimal("66.67")
    (day,) = track_tier_mix([pub(0, Decimal("0.00125"))], {**CAPS, TIER_PUBLIC_REPO: 1}).days
    assert day.public_repo.cap_utilization_pct == Decimal("0.13")


def test_cap_exceeded_and_utilization_above_hundred():
    (day,) = track_tier_mix([priv(0, 75), pub(0, 100)], CAPS).days
    assert day.private_repo.cap_exceeded
    assert day.private_repo.cap_utilization_pct == Decimal("150.00")
    assert not day.public_repo.cap_exceeded
    assert day.public_repo.cap_utilization_pct == Decimal("100.00")


def test_object_records_and_decimal_inputs_are_accepted():
    records = [
        SimpleNamespace(day=0, tier=TIER_PUBLIC_REPO, spend=Decimal("2.5"), deliveries=1),
        SimpleNamespace(day=0, tier=TIER_PRIVATE_REPO, spend=Decimal("7.5"), deliveries=3),
    ]
    caps = {TIER_PUBLIC_REPO: Decimal("10"), TIER_PRIVATE_REPO: 2.5}
    (day,) = track_tier_mix(iter(records), caps).days
    assert day.public_repo.spend_share_pct == Decimal("25.00")
    assert day.private_repo.cap_utilization_pct == Decimal("300.00")
    assert day.private_repo.daily_cap == Decimal("2.5")


def test_result_is_deterministic_and_independent_of_global_context():
    records = [pub(d, d + 0.1, d) for d in range(10)] + [priv(d, 1 / 3, 1) for d in range(10)]
    baseline = track_tier_mix(records, CAPS, window_days=4)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        assert track_tier_mix(list(reversed(records)), CAPS, window_days=4) == baseline


def test_format_report_renders_table_and_signature():
    report = track_tier_mix([pub(0, 60, 3), priv(0, 40, 1), pub(2, 10)], CAPS, window_days=1)
    text = format_tier_mix_report(report)
    assert text.startswith("# Public repo vs private repo mix (1-day rolling)")
    assert "| 0 | 60.00 | 40.00 | 75.00 | 25.00 | 60.00 | 80.00 |" in text
    assert "| 1 | n/a | n/a | n/a | n/a | 0.00 | 0.00 |" in text
    assert "| 2 | 100.00 | 0.00 | n/a | n/a | 10.00 | 0.00 |" in text
    assert text.rstrip().endswith(SIGNATURE)
    assert SIGNATURE == "The Ormas team"


def test_format_empty_report():
    text = format_tier_mix_report(track_tier_mix([], CAPS))
    assert "No public repo or private repo activity recorded." in text
    assert text.rstrip().endswith("The Ormas team")


@pytest.mark.parametrize("window", [0, -1])
def test_non_positive_window_rejected(window):
    with pytest.raises(ValueError, match="window_days"):
        track_tier_mix([], CAPS, window_days=window)


@pytest.mark.parametrize("window", [True, 1.0, "7", None])
def test_non_int_window_rejected(window):
    with pytest.raises(TypeError, match="window_days"):
        track_tier_mix([], CAPS, window_days=window)


@pytest.mark.parametrize(
    "caps, error",
    [
        ({TIER_PUBLIC_REPO: 1}, ValueError),
        ({TIER_PUBLIC_REPO: 1, TIER_PRIVATE_REPO: 0}, ValueError),
        ({TIER_PUBLIC_REPO: -5, TIER_PRIVATE_REPO: 1}, ValueError),
        ({TIER_PUBLIC_REPO: float("inf"), TIER_PRIVATE_REPO: 1}, ValueError),
        ({TIER_PUBLIC_REPO: Decimal("NaN"), TIER_PRIVATE_REPO: 1}, ValueError),
        ({**CAPS, "graded": 1}, ValueError),
        ({TIER_PUBLIC_REPO: "1", TIER_PRIVATE_REPO: 1}, TypeError),
        ({TIER_PUBLIC_REPO: True, TIER_PRIVATE_REPO: 1}, TypeError),
        ([(TIER_PUBLIC_REPO, 1)], TypeError),
        (None, TypeError),
    ],
)
def test_invalid_caps_rejected(caps, error):
    with pytest.raises(error):
        track_tier_mix([], caps)


@pytest.mark.parametrize("records", [None, "public repo", {"day": 0}, 5])
def test_non_iterable_records_rejected(records):
    with pytest.raises(TypeError, match="records"):
        track_tier_mix(records, CAPS)


@pytest.mark.parametrize("item", [None, "x", 3, 1.5, Decimal(1), b"x"])
def test_non_record_items_rejected(item):
    with pytest.raises(TypeError, match="record 0"):
        track_tier_mix([item], CAPS)


@pytest.mark.parametrize("field", ["day", "tier", "spend", "deliveries"])
def test_missing_field_rejected(field):
    record = pub(0, 1, 1)
    del record[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        track_tier_mix([record], CAPS)


@pytest.mark.parametrize(
    "record, error, message",
    [
        (rec(0, "graded", 1, 1), ValueError, "tier"),
        (rec(0, "public repo", 1, 1), ValueError, "tier"),
        (rec(0, None, 1, 1), ValueError, "tier"),
        (pub(-1, 1, 1), ValueError, "day"),
        (pub(1.0, 1, 1), TypeError, "day"),
        (pub(True, 1, 1), TypeError, "day"),
        (pub(0, -0.01, 1), ValueError, "spend"),
        (pub(0, float("nan"), 1), ValueError, "spend"),
        (pub(0, Decimal("Infinity"), 1), ValueError, "spend"),
        (pub(0, "1", 1), TypeError, "spend"),
        (pub(0, False, 1), TypeError, "spend"),
        (pub(0, 1, -1), ValueError, "deliveries"),
        (pub(0, 1, 2.0), TypeError, "deliveries"),
        (pub(0, 1, True), TypeError, "deliveries"),
    ],
)
def test_invalid_record_values_rejected(record, error, message):
    with pytest.raises(error, match=message):
        track_tier_mix([pub(0, 1, 1), record], CAPS)


def test_negative_zero_spend_is_normalized():
    (day,) = track_tier_mix([pub(0, -0.0, 1)], CAPS).days
    assert day.public_repo.spend == 0
    assert not day.public_repo.spend.is_signed()
