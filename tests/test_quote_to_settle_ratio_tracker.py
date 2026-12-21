from __future__ import annotations

import decimal
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay.quote_to_settle_ratio_tracker import (
    SIGNATURE,
    STAGES,
    FunnelStage,
    QuoteToSettleFunnel,
    render_funnel_markdown,
    track_quote_to_settle,
)


def _events(job_id: str, furthest: str) -> list[dict[str, str]]:
    return [{"job_id": job_id, "stage": stage} for stage in STAGES[: STAGES.index(furthest) + 1]]


def _cohort() -> list[dict[str, str]]:
    events: list[dict[str, str]] = []
    events += _events("job-1", "accepted")
    events += _events("job-2", "accepted")
    events += _events("job-3", "graded")
    events += _events("job-4", "leased")
    events += _events("job-5", "enqueued")
    events += _events("job-6", "enqueued")
    events += _events("job-7", "quoted")
    events += _events("job-8", "quoted")
    return events


def test_counts_and_conversion_rates():
    funnel = track_quote_to_settle(_cohort())
    assert funnel.job_count == 8
    assert [entry.count for entry in funnel.stages] == [8, 6, 4, 3, 2]
    assert [entry.dropped for entry in funnel.stages] == [0, 2, 2, 1, 1]
    assert funnel.stage("quoted").conversion_rate is None
    assert funnel.stage("enqueued").conversion_rate == Decimal("0.750000")
    assert funnel.stage("leased").conversion_rate == Decimal("0.666667")
    assert funnel.stage("graded").conversion_rate == Decimal("0.750000")
    assert funnel.stage("accepted").conversion_rate == Decimal("0.666667")
    assert funnel.stage("quoted").cumulative_rate == Decimal("1.000000")
    assert funnel.stage("graded").cumulative_rate == Decimal("0.375000")
    assert funnel.settle_ratio == Decimal("0.250000")


def test_stage_order_matches_funnel():
    funnel = track_quote_to_settle(_cohort())
    assert tuple(entry.stage for entry in funnel.stages) == STAGES
    assert STAGES == ("quoted", "enqueued", "leased", "graded", "accepted")


def test_furthest_stage_implies_predecessors():
    funnel = track_quote_to_settle([{"job_id": "job-1", "stage": "accepted"}])
    assert [entry.count for entry in funnel.stages] == [1, 1, 1, 1, 1]
    assert funnel.settle_ratio == Decimal("1.000000")
    assert funnel.bottleneck is None


def test_result_is_independent_of_event_order_and_duplicates():
    events = _cohort()
    shuffled = list(reversed(events)) + events[:5]
    assert track_quote_to_settle(shuffled) == track_quote_to_settle(events)


def test_bottleneck_is_largest_drop_with_earliest_tie():
    funnel = track_quote_to_settle(_cohort())
    assert funnel.bottleneck == "enqueued"
    events = _events("a", "accepted") + _events("b", "leased") + _events("c", "leased")
    events += _events("d", "leased")
    assert track_quote_to_settle(events).bottleneck == "graded"


def test_empty_stream_yields_zero_counts_and_no_ratios():
    funnel = track_quote_to_settle([])
    assert funnel.job_count == 0
    assert all(entry.count == 0 and entry.dropped == 0 for entry in funnel.stages)
    assert all(entry.conversion_rate is None for entry in funnel.stages)
    assert all(entry.cumulative_rate is None for entry in funnel.stages)
    assert funnel.settle_ratio is None
    assert funnel.bottleneck is None


def test_empty_previous_stage_gives_none_conversion():
    funnel = track_quote_to_settle(_events("job-1", "enqueued"))
    assert funnel.stage("leased").count == 0
    assert funnel.stage("leased").conversion_rate == Decimal("0.000000")
    assert funnel.stage("graded").conversion_rate is None
    assert funnel.stage("accepted").conversion_rate is None
    assert funnel.settle_ratio == Decimal("0.000000")


def test_accepts_objects_generators_and_ignores_extra_fields():
    events = (
        SimpleNamespace(job_id=f"job-{n}", stage=stage, requester="private repo")
        for n, stage in enumerate(["accepted", "graded", "quoted"])
    )
    funnel = track_quote_to_settle(events)
    assert [entry.count for entry in funnel.stages] == [3, 2, 2, 2, 1]
    assert "requester" not in json.dumps(funnel.to_dict())


def test_inputs_are_not_mutated():
    events = _cohort()
    snapshot = [dict(event) for event in events]
    track_quote_to_settle(events)
    assert events == snapshot


def test_results_are_frozen_dataclasses():
    funnel = track_quote_to_settle(_cohort())
    assert isinstance(funnel, QuoteToSettleFunnel)
    assert isinstance(funnel.stages[0], FunnelStage)
    with pytest.raises(AttributeError):
        funnel.job_count = 1  # type: ignore[misc]


def test_independent_of_global_decimal_context():
    expected = track_quote_to_settle(_cohort())
    with decimal.localcontext() as context:
        context.prec = 2
        context.rounding = decimal.ROUND_DOWN
        assert track_quote_to_settle(_cohort()) == expected
        assert render_funnel_markdown(expected) == render_funnel_markdown(
            track_quote_to_settle(_cohort())
        )


def test_to_dict_is_json_serialisable():
    payload = track_quote_to_settle(_cohort()).to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["job_count"] == 8
    assert payload["settle_ratio"] == "0.250000"
    assert payload["bottleneck"] == "enqueued"
    assert payload["stages"][0] == {
        "stage": "quoted",
        "count": 8,
        "conversion_rate": None,
        "cumulative_rate": "1.000000",
        "dropped": 0,
    }


def test_render_markdown_uses_graded_terminology_and_signature():
    text = render_funnel_markdown(track_quote_to_settle(_cohort()))
    assert "| Graded | 3 | 75.00% | 37.50% | 1 |" in text
    assert "| Quoted | 8 | n/a | 100.00% | 0 |" in text
    assert "Settle ratio: 25.00%" in text
    assert "Bottleneck: Enqueued" in text
    assert text.rstrip().endswith(f"-- {SIGNATURE}")
    assert SIGNATURE == "The Ormas team"


def test_render_markdown_for_empty_funnel():
    text = render_funnel_markdown(track_quote_to_settle([]))
    assert "Settle ratio: n/a" in text
    assert "Bottleneck: none" in text


def test_render_markdown_rejects_wrong_type():
    with pytest.raises(TypeError):
        render_funnel_markdown({"job_count": 0})  # type: ignore[arg-type]


def test_stage_lookup_rejects_unknown_name():
    with pytest.raises(KeyError):
        track_quote_to_settle([]).stage("settled")


@pytest.mark.parametrize("events", [None, "quoted", b"quoted", {"job_id": "a"}, 42])
def test_rejects_non_iterable_streams(events):
    with pytest.raises(TypeError):
        track_quote_to_settle(events)


@pytest.mark.parametrize("event", [None, "job-1", 7, 1.5, True, Decimal("1")])
def test_rejects_non_record_events(event):
    with pytest.raises(TypeError):
        track_quote_to_settle([event])


@pytest.mark.parametrize(
    "event",
    [{"stage": "quoted"}, {"job_id": "job-1"}, SimpleNamespace(job_id="job-1")],
)
def test_rejects_missing_fields(event):
    with pytest.raises(ValueError, match="missing required field"):
        track_quote_to_settle([event])


@pytest.mark.parametrize(
    "event",
    [{"job_id": 1, "stage": "quoted"}, {"job_id": "job-1", "stage": None}],
)
def test_rejects_non_string_fields(event):
    with pytest.raises(TypeError):
        track_quote_to_settle([event])


@pytest.mark.parametrize("job_id", ["", "   "])
def test_rejects_blank_job_id(job_id):
    with pytest.raises(ValueError, match="non-empty"):
        track_quote_to_settle([{"job_id": job_id, "stage": "quoted"}])


@pytest.mark.parametrize("stage", ["settled", "Graded", "", "accepted "])
def test_rejects_unknown_stage(stage):
    with pytest.raises(ValueError, match="unknown stage"):
        track_quote_to_settle([{"job_id": "job-1", "stage": stage}])


def test_error_labels_point_at_offending_event():
    events = _events("job-1", "graded") + [{"job_id": "job-2", "stage": "bogus"}]
    with pytest.raises(ValueError, match="event 4"):
        track_quote_to_settle(events)
