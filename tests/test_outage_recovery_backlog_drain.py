import math
from dataclasses import FrozenInstanceError, dataclass

import pytest

from subnet_replay.outage_recovery_backlog_drain import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    REPO_KINDS,
    BacklogDrainEstimate,
    RepoBacklog,
    RepoDrainEstimate,
    estimate_backlog_drain,
    render_backlog_drain,
)


def backlog_dict(repo=PUBLIC_REPO, queued=60, recovered=40, miners=5, per_miner=10, arrival=None):
    item = {
        "repo": repo,
        "queued_tasks": queued,
        "recovered_tasks": recovered,
        "active_miners": miners,
        "tasks_per_miner_hour": per_miner,
    }
    if arrival is not None:
        item["arrival_tasks_per_hour"] = arrival
    return item


@dataclass
class BacklogRecord:
    repo: object
    queued_tasks: object
    recovered_tasks: object
    active_miners: object
    tasks_per_miner_hour: object


# -- constants ---------------------------------------------------------------


def test_repo_kinds_use_public_and_private_repo_terms():
    assert REPO_KINDS == ("public repo", "private repo")
    assert (PUBLIC_REPO, PRIVATE_REPO) == REPO_KINDS


# -- RepoBacklog -------------------------------------------------------------


def test_repo_backlog_derived_properties():
    backlog = RepoBacklog(PUBLIC_REPO, 60, 40, 5, 10)
    assert backlog.backlog_tasks == 100
    assert backlog.capacity_per_hour == 50.0
    assert backlog.arrival_tasks_per_hour == 0.0
    assert isinstance(backlog.tasks_per_miner_hour, float)


def test_repo_backlog_is_frozen():
    backlog = RepoBacklog(PUBLIC_REPO, 1, 1, 1, 1)
    with pytest.raises(FrozenInstanceError):
        backlog.queued_tasks = 2


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"repo": "shared repo"}, ValueError),
        ({"repo": ""}, ValueError),
        ({"repo": 3}, TypeError),
        ({"queued_tasks": -1}, ValueError),
        ({"queued_tasks": 1.5}, TypeError),
        ({"queued_tasks": True}, TypeError),
        ({"recovered_tasks": -2}, ValueError),
        ({"recovered_tasks": "3"}, TypeError),
        ({"active_miners": -1}, ValueError),
        ({"active_miners": None}, TypeError),
        ({"tasks_per_miner_hour": -0.5}, ValueError),
        ({"tasks_per_miner_hour": math.nan}, ValueError),
        ({"tasks_per_miner_hour": math.inf}, ValueError),
        ({"tasks_per_miner_hour": False}, TypeError),
        ({"tasks_per_miner_hour": "10"}, TypeError),
        ({"arrival_tasks_per_hour": -1}, ValueError),
        ({"arrival_tasks_per_hour": None}, TypeError),
    ],
)
def test_repo_backlog_rejects_invalid_values(kwargs, error):
    values = {
        "repo": PUBLIC_REPO,
        "queued_tasks": 1,
        "recovered_tasks": 1,
        "active_miners": 1,
        "tasks_per_miner_hour": 1.0,
    }
    values.update(kwargs)
    with pytest.raises(error):
        RepoBacklog(**values)


# -- estimate_backlog_drain ----------------------------------------------------


def test_single_repo_drain_times():
    estimate = estimate_backlog_drain([RepoBacklog(PUBLIC_REPO, 60, 40, 5, 10)])
    (row,) = estimate.repos
    assert isinstance(row, RepoDrainEstimate)
    assert row.capacity_per_hour == 50.0
    assert row.headroom_per_hour == 50.0
    assert row.recovered_clear_hours == pytest.approx(0.8)
    assert row.clear_hours == pytest.approx(2.0)
    assert row.drainable
    assert estimate.clear_hours == pytest.approx(2.0)
    assert estimate.bottleneck_repo == PUBLIC_REPO
    assert estimate.backlog_tasks == 100


def test_arrivals_slow_queue_drain_but_not_recovered_tasks():
    estimate = estimate_backlog_drain([backlog_dict(arrival=30)])
    (row,) = estimate.repos
    assert row.headroom_per_hour == 20.0
    assert row.recovered_clear_hours == pytest.approx(0.8)
    assert row.clear_hours == pytest.approx(5.0)


def test_public_and_private_repo_overall_is_slowest_repo():
    estimate = estimate_backlog_drain(
        [
            backlog_dict(PUBLIC_REPO, queued=100, recovered=0, miners=10, per_miner=10),
            backlog_dict(PRIVATE_REPO, queued=30, recovered=30, miners=2, per_miner=10),
        ]
    )
    public, private = estimate.repos
    assert public.clear_hours == pytest.approx(1.0)
    assert private.clear_hours == pytest.approx(3.0)
    assert private.recovered_clear_hours == pytest.approx(1.5)
    assert estimate.clear_hours == pytest.approx(3.0)
    assert estimate.bottleneck_repo == PRIVATE_REPO
    assert estimate.drainable


def test_rows_are_in_canonical_order_regardless_of_input_order():
    public = backlog_dict(PUBLIC_REPO)
    private = backlog_dict(PRIVATE_REPO, miners=3)
    forward = estimate_backlog_drain([public, private])
    backward = estimate_backlog_drain([private, public])
    assert [row.repo for row in forward.repos] == [PUBLIC_REPO, PRIVATE_REPO]
    assert forward == backward
    assert render_backlog_drain(forward) == render_backlog_drain(backward)


def test_tie_keeps_first_repo_in_canonical_order():
    estimate = estimate_backlog_drain([backlog_dict(PRIVATE_REPO), backlog_dict(PUBLIC_REPO)])
    assert estimate.repos[0].clear_hours == estimate.repos[1].clear_hours
    assert estimate.bottleneck_repo == PUBLIC_REPO


def test_empty_backlog_clears_immediately_with_no_bottleneck():
    estimate = estimate_backlog_drain([backlog_dict(queued=0, recovered=0, miners=0)])
    (row,) = estimate.repos
    assert row.clear_hours == 0.0
    assert row.recovered_clear_hours == 0.0
    assert estimate.clear_hours == 0.0
    assert estimate.bottleneck_repo is None


def test_empty_backlog_with_arrivals_above_capacity_still_clears_now():
    estimate = estimate_backlog_drain([backlog_dict(queued=0, recovered=0, arrival=500)])
    (row,) = estimate.repos
    assert row.clear_hours == 0.0
    assert row.headroom_per_hour == -450.0


def test_no_active_miners_never_clears():
    estimate = estimate_backlog_drain(
        [backlog_dict(PUBLIC_REPO), backlog_dict(PRIVATE_REPO, miners=0)]
    )
    private = estimate.repos[1]
    assert private.capacity_per_hour == 0.0
    assert private.recovered_clear_hours is None
    assert private.clear_hours is None
    assert not private.drainable
    assert estimate.clear_hours is None
    assert not estimate.drainable
    assert estimate.bottleneck_repo == PRIVATE_REPO


def test_arrivals_matching_capacity_never_clear_queue():
    estimate = estimate_backlog_drain([backlog_dict(arrival=50)])
    (row,) = estimate.repos
    assert row.headroom_per_hour == 0.0
    assert row.recovered_clear_hours == pytest.approx(0.8)
    assert row.clear_hours is None


def test_first_undrainable_repo_is_bottleneck():
    estimate = estimate_backlog_drain(
        [backlog_dict(PRIVATE_REPO, miners=0), backlog_dict(PUBLIC_REPO, miners=0)]
    )
    assert estimate.clear_hours is None
    assert estimate.bottleneck_repo == PUBLIC_REPO


def test_accepts_objects_with_matching_attributes():
    estimate = estimate_backlog_drain([BacklogRecord(PRIVATE_REPO, 10, 10, 2, 5)])
    assert estimate.repos[0].clear_hours == pytest.approx(2.0)


def test_input_iterable_is_consumed_once():
    estimate = estimate_backlog_drain(item for item in [backlog_dict()])
    assert estimate.clear_hours == pytest.approx(2.0)


def test_to_dict_has_fixed_keys():
    estimate = estimate_backlog_drain([backlog_dict(PUBLIC_REPO), backlog_dict(PRIVATE_REPO, miners=0)])
    data = estimate.to_dict()
    assert list(data) == ["backlog_tasks", "clear_hours", "drainable", "bottleneck_repo", "repos"]
    assert data["clear_hours"] is None
    assert data["repos"][0] == {
        "repo": PUBLIC_REPO,
        "queued_tasks": 60,
        "recovered_tasks": 40,
        "backlog_tasks": 100,
        "capacity_per_hour": 50.0,
        "headroom_per_hour": 50.0,
        "recovered_clear_hours": 0.8,
        "clear_hours": 2.0,
        "drainable": True,
    }


def test_estimate_is_deterministic():
    inputs = [backlog_dict(PUBLIC_REPO, arrival=12.5), backlog_dict(PRIVATE_REPO, miners=7, per_miner=3.3)]
    assert estimate_backlog_drain(inputs) == estimate_backlog_drain(list(inputs))


@pytest.mark.parametrize("backlogs", [None, "public repo", b"x", {"repo": PUBLIC_REPO}, 5])
def test_rejects_non_iterable_input(backlogs):
    with pytest.raises(TypeError):
        estimate_backlog_drain(backlogs)


def test_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        estimate_backlog_drain([])


def test_rejects_duplicate_repo():
    with pytest.raises(ValueError, match="duplicate repo"):
        estimate_backlog_drain([backlog_dict(PUBLIC_REPO), backlog_dict(PUBLIC_REPO)])


def test_rejects_missing_field():
    item = backlog_dict()
    del item["active_miners"]
    with pytest.raises(ValueError, match="active_miners"):
        estimate_backlog_drain([item])


@pytest.mark.parametrize("item", [None, "public repo", 7])
def test_rejects_non_record_items(item):
    with pytest.raises((TypeError, ValueError)):
        estimate_backlog_drain([item])


def test_invalid_field_error_names_item_index():
    with pytest.raises(ValueError, match=r"backlogs\[1\]"):
        estimate_backlog_drain([backlog_dict(PUBLIC_REPO), backlog_dict(PRIVATE_REPO, queued=-1)])
    with pytest.raises(TypeError, match=r"backlogs\[0\]"):
        estimate_backlog_drain([backlog_dict(per_miner="fast")])


# -- render_backlog_drain ------------------------------------------------------


def test_render_output():
    estimate = estimate_backlog_drain(
        [backlog_dict(PUBLIC_REPO), backlog_dict(PRIVATE_REPO, miners=0)]
    )
    assert render_backlog_drain(estimate) == (
        "Post-outage backlog drain estimate\n"
        "public repo: 100 tasks (40 recovered, 60 queued), capacity 50.00/h, headroom 50.00/h, "
        "recovered clear 0.80h, clear 2.00h\n"
        "private repo: 100 tasks (40 recovered, 60 queued), capacity 0.00/h, headroom 0.00/h, "
        "recovered clear never, clear never\n"
        "Overall clear: never\n"
        "Bottleneck: private repo\n"
        "-- The Ormas team\n"
    )
    assert str(estimate) == render_backlog_drain(estimate)
    assert render_backlog_drain(estimate).isascii()


def test_render_empty_backlog_has_no_bottleneck():
    text = render_backlog_drain(estimate_backlog_drain([backlog_dict(queued=0, recovered=0)]))
    assert "Overall clear: 0.00h\n" in text
    assert "Bottleneck: none\n" in text


def test_render_rejects_other_types():
    with pytest.raises(TypeError):
        render_backlog_drain({"clear_hours": 1.0})


def test_estimate_type():
    assert isinstance(estimate_backlog_drain([backlog_dict()]), BacklogDrainEstimate)
