import dataclasses
import itertools

import pytest

from subnet_replay.offer_window_competition_stats import (
    JobCompetition,
    OfferWindowCompetitionStats,
    analyze_offer_window_competition,
)


def offer(job_id, bidder_id):
    return {"job_id": job_id, "bidder_id": bidder_id}


class Offer:
    def __init__(self, job_id, bidder_id, **extra):
        self.job_id = job_id
        self.bidder_id = bidder_id
        self.__dict__.update(extra)


EVENTS = [
    offer("job-b", "bidder-1"),
    offer("job-a", "bidder-1"),
    offer("job-a", "bidder-2"),
    offer("job-a", "bidder-1"),
    offer("job-a", "bidder-3"),
    offer("job-b", "bidder-1"),
    offer("job-c", "bidder-2"),
]


def test_happy_path_reports_depth_replacements_and_single_bidder_rate():
    stats = analyze_offer_window_competition(EVENTS)
    assert stats == OfferWindowCompetitionStats(
        job_count=3,
        offer_count=7,
        average_distinct_bidders=5 / 3,
        replacement_count=2,
        replacement_frequency=2 / 7,
        single_bidder_job_count=2,
        single_bidder_rate=2 / 3,
        jobs=(
            JobCompetition("job-a", 4, 3, 1),
            JobCompetition("job-b", 2, 1, 1),
            JobCompetition("job-c", 1, 1, 0),
        ),
    )


def test_result_is_independent_of_event_order():
    expected = analyze_offer_window_competition(EVENTS)
    for permutation in itertools.islice(itertools.permutations(EVENTS), 200):
        assert analyze_offer_window_competition(permutation) == expected


def test_repeated_calls_are_deterministic():
    assert analyze_offer_window_competition(EVENTS) == analyze_offer_window_competition(EVENTS)


def test_empty_input_yields_zero_rates():
    assert analyze_offer_window_competition([]) == OfferWindowCompetitionStats(0, 0, 0.0, 0, 0.0, 0, 0.0, ())


def test_all_distinct_bidders_have_no_replacements_or_single_bidder_jobs():
    stats = analyze_offer_window_competition(
        [offer("job", "bidder-1"), offer("job", "bidder-2"), offer("job", "bidder-3")]
    )
    assert stats.average_distinct_bidders == 3.0
    assert stats.replacement_count == 0
    assert stats.replacement_frequency == 0.0
    assert stats.single_bidder_rate == 0.0


def test_single_bidder_replacing_repeatedly():
    stats = analyze_offer_window_competition([offer("job", "bidder-1")] * 4)
    assert stats.jobs == (JobCompetition("job", 4, 1, 3),)
    assert stats.replacement_frequency == 0.75
    assert stats.single_bidder_rate == 1.0


def test_same_bidder_on_different_jobs_is_not_a_replacement():
    stats = analyze_offer_window_competition([offer("job-a", "bidder-1"), offer("job-b", "bidder-1")])
    assert stats.replacement_count == 0
    assert stats.single_bidder_job_count == 2


def test_accepts_objects_generators_and_ignores_extra_fields():
    events = (Offer(e["job_id"], e["bidder_id"], price=1) for e in EVENTS)
    mixed = [dict(e, note="public repo replay") for e in EVENTS]
    expected = analyze_offer_window_competition(EVENTS)
    assert analyze_offer_window_competition(events) == expected
    assert analyze_offer_window_competition(mixed) == expected


def test_results_are_frozen():
    stats = analyze_offer_window_competition(EVENTS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        stats.job_count = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        stats.jobs[0].offer_count = 0


@pytest.mark.parametrize("events", [None, "job-a", b"job-a", {"job_id": "job-a"}, 42])
def test_rejects_non_iterable_events(events):
    with pytest.raises(TypeError, match="events must be an iterable"):
        analyze_offer_window_competition(events)


@pytest.mark.parametrize("event", [None, "job-a", 3, 1.5, True])
def test_rejects_non_record_events(event):
    with pytest.raises(TypeError, match="event 1 must be a mapping or object"):
        analyze_offer_window_competition([offer("job-a", "bidder-1"), event])


@pytest.mark.parametrize("field", ["job_id", "bidder_id"])
def test_rejects_missing_fields(field):
    event = offer("job-a", "bidder-1")
    del event[field]
    with pytest.raises(ValueError, match=f"event 0: missing required field '{field}'"):
        analyze_offer_window_competition([event])


@pytest.mark.parametrize("field", ["job_id", "bidder_id"])
@pytest.mark.parametrize("value", [None, 7, b"job"])
def test_rejects_non_string_identifiers(field, value):
    event = dict(offer("job-a", "bidder-1"), **{field: value})
    with pytest.raises(TypeError, match=f"event 0: {field} must be a string"):
        analyze_offer_window_competition([event])


@pytest.mark.parametrize("field", ["job_id", "bidder_id"])
@pytest.mark.parametrize("value", ["", "   "])
def test_rejects_blank_identifiers(field, value):
    event = Offer("job-a", "bidder-1")
    setattr(event, field, value)
    with pytest.raises(ValueError, match=f"event 0: {field} must be a non-empty string"):
        analyze_offer_window_competition([event])
