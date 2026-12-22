from datetime import date, datetime, timedelta, timezone

import pytest

from subnet_replay.miner_churn_newcomer_ramp_tracker import (
    MAX_WEEK_SPAN,
    MinerChurnReport,
    trackMinerChurnAndRamp,
)


def snap(miner, week, units=0, **extra):
    return {"miner": miner, "week": f"2026-W{week:02d}", "accepted_units": units, **extra}


SNAPSHOTS = [
    snap("a", 1, 5),
    snap("b", 1),
    snap("a", 2, 7),
    snap("c", 2),
    snap("d", 2, 1),
    snap("b", 3, 2),
    snap("c", 3, 4),
]


def test_weekly_churn_counts_and_rates():
    report = trackMinerChurnAndRamp(SNAPSHOTS)
    assert isinstance(report, MinerChurnReport)
    assert report.miner_count == 4
    w1, w2, w3 = report.weeks
    assert (w1.week, w1.active_count, w1.new_count) == ("2026-W01", 2, 2)
    assert w1.retention_rate is None and w1.churn_rate is None
    assert (w2.new_count, w2.retained_count, w2.churned_count, w2.returning_count) == (2, 1, 1, 0)
    assert (w2.retention_rate, w2.churn_rate) == (0.5, 0.5)
    assert (w2.accepted_units, w2.newcomer_accepted_units) == (8, 1)
    assert (w3.new_count, w3.retained_count, w3.churned_count, w3.returning_count) == (0, 1, 2, 1)
    assert w3.retention_rate == pytest.approx(1 / 3)
    assert w3.churn_rate == pytest.approx(2 / 3)


def test_cohort_retention_and_ramp():
    first, second = trackMinerChurnAndRamp(SNAPSHOTS).cohorts
    assert (first.week, first.baseline, first.miners, first.size) == ("2026-W01", True, ("a", "b"), 2)
    assert [age.retention_rate for age in first.ages] == [1.0, 0.5, 0.5]
    assert [age.mean_accepted_units for age in first.ages] == [2.5, 3.5, 1.0]
    assert [age.ramped_count for age in first.ages] == [1, 1, 2]
    assert first.median_weeks_to_first_accepted == 0
    assert (second.week, second.baseline, second.miners) == ("2026-W02", False, ("c", "d"))
    assert [age.week for age in second.ages] == ["2026-W02", "2026-W03"]
    assert [age.active_count for age in second.ages] == [2, 1]
    assert [age.ramp_rate for age in second.ages] == [0.5, 1.0]


def test_result_is_independent_of_input_order():
    expected = trackMinerChurnAndRamp(SNAPSHOTS)
    assert trackMinerChurnAndRamp(reversed(SNAPSHOTS)) == expected
    assert hash(trackMinerChurnAndRamp(iter(SNAPSHOTS))) == hash(expected)


def test_empty_input():
    assert trackMinerChurnAndRamp([]) == MinerChurnReport(weeks=(), cohorts=(), miner_count=0)


def test_gap_week_counts_as_inactive():
    report = trackMinerChurnAndRamp([snap("a", 1), snap("a", 3)])
    assert [w.active_count for w in report.weeks] == [1, 0, 1]
    assert report.weeks[1].churn_rate == 1.0
    assert report.weeks[2].returning_count == 1
    assert report.weeks[2].retention_rate is None


def test_inactive_snapshots_do_not_join_a_cohort_but_extend_the_timeline():
    report = trackMinerChurnAndRamp(
        [snap("a", 1, active=False), snap("a", 2), snap("z", 3, active=False)]
    )
    assert report.miner_count == 1
    (cohort,) = report.cohorts
    assert (cohort.week, cohort.baseline) == ("2026-W02", False)
    assert [age.active_count for age in cohort.ages] == [1, 0]
    assert cohort.median_weeks_to_first_accepted is None


def test_week_forms_and_objects_across_year_boundary():
    class Snapshot:
        def __init__(self, miner, week):
            self.miner = miner
            self.week = week

    plus_two = timezone(timedelta(hours=2))
    report = trackMinerChurnAndRamp(
        [
            Snapshot("a", "2026-W53"),
            # Monday 01:00 at UTC+2 is still Sunday of week 53 in UTC.
            Snapshot("b", datetime(2027, 1, 4, 1, tzinfo=plus_two)),
            Snapshot("a", date(2027, 1, 4)),
            Snapshot("b", datetime(2027, 1, 10, 23)),
        ]
    )
    assert [w.week for w in report.weeks] == ["2026-W53", "2027-W01"]
    assert [w.retained_count for w in report.weeks] == [0, 2]


def test_duplicate_snapshot_in_one_week_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        trackMinerChurnAndRamp([snap("a", 2), {"miner": "a", "week": date(2026, 1, 8)}])


@pytest.mark.parametrize(
    "bad",
    [
        {"week": "2026-W01"},
        {"miner": " ", "week": "2026-W01"},
        {"miner": "a"},
        {"miner": "a", "week": "2026-01-05"},
        {"miner": "a", "week": "2027-W53"},
        {"miner": "a", "week": 202601},
        snap("a", 1, -1),
        snap("a", 1, True),
        snap("a", 1, 1.5),
        snap("a", 1, active="yes"),
        snap("a", 1, 3, active=False),
    ],
)
def test_malformed_snapshot_is_rejected(bad):
    with pytest.raises(ValueError, match="snapshot 0"):
        trackMinerChurnAndRamp([bad])


@pytest.mark.parametrize("bad", [None, 5, "abc", {"miner": "a"}, [None], [["a", 1]]])
def test_wrong_container_or_item_type_is_rejected(bad):
    with pytest.raises(TypeError):
        trackMinerChurnAndRamp(bad)


def test_week_span_limit():
    start = date(2026, 1, 5)

    def pair(weeks):
        return [
            {"miner": "a", "week": start},
            {"miner": "a", "week": start + timedelta(weeks=weeks - 1)},
        ]

    assert len(trackMinerChurnAndRamp(pair(MAX_WEEK_SPAN)).weeks) == MAX_WEEK_SPAN
    with pytest.raises(ValueError, match="span"):
        trackMinerChurnAndRamp(pair(MAX_WEEK_SPAN + 1))
