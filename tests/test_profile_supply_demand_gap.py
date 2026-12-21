import dataclasses

import pytest

from subnet_replay.profile_supply_demand_gap import (
    PROFILES,
    ProfileGap,
    build_profile_gap_report,
    render_profile_gap_markdown,
)


def _task(profile):
    return {"profile": profile}


def _worker(worker_id, profiles, active=True):
    return {"worker_id": worker_id, "profiles": profiles, "active": active}


TASKS = [_task("python")] * 6 + [_task("node")] * 3 + [_task("rust")] * 2 + [_task("go")]

WORKERS = [
    _worker("w-1", ["python", "node"]),
    _worker("w-2", ["python"]),
    _worker("w-3", ["go"]),
    _worker("w-4", ["rust"], active=False),
    _worker("w-5", ["node", "go"]),
]


def _by_profile(report):
    return {entry.profile: entry for entry in report}


def test_counts_demand_and_qualified_active_supply():
    report = _by_profile(build_profile_gap_report(TASKS, WORKERS))
    assert report["python"] == ProfileGap("python", 6, 2)
    assert report["node"] == ProfileGap("node", 3, 2)
    assert report["go"] == ProfileGap("go", 1, 2)
    assert report["rust"] == ProfileGap("rust", 2, 0)


def test_ranking_puts_unsupplied_first_then_ratio_descending():
    report = build_profile_gap_report(TASKS, WORKERS)
    assert [entry.profile for entry in report] == ["rust", "python", "node", "go"]


def test_ratio_ties_break_on_queued_then_profile_name():
    tasks = [_task("python")] * 4 + [_task("go")] * 2 + [_task("node")] * 2
    workers = [
        _worker("a", ["python"]),
        _worker("b", ["python"]),
        _worker("c", ["go"]),
        _worker("d", ["node"]),
    ]
    report = build_profile_gap_report(tasks, workers)
    assert [entry.demand_ratio for entry in report[:3]] == [2.0, 2.0, 2.0]
    assert [entry.profile for entry in report] == ["python", "go", "node", "rust"]


def test_multiple_unsupplied_profiles_rank_by_queued():
    tasks = [_task("go")] * 2 + [_task("rust")] * 5
    report = build_profile_gap_report(tasks, [])
    assert [entry.profile for entry in report[:2]] == ["rust", "go"]
    assert all(entry.unsupplied for entry in report[:2])


def test_gap_ratio_and_unsupplied_properties():
    assert ProfileGap("python", 6, 2).gap == 4
    assert ProfileGap("python", 6, 2).demand_ratio == 3.0
    assert ProfileGap("go", 1, 3).gap == -2
    assert ProfileGap("rust", 2, 0).demand_ratio is None
    assert ProfileGap("rust", 2, 0).unsupplied
    assert not ProfileGap("node", 0, 0).unsupplied
    assert ProfileGap("node", 0, 3).demand_ratio == 0.0


def test_empty_inputs_report_every_profile_with_zero_counts():
    report = build_profile_gap_report([], [])
    assert sorted(entry.profile for entry in report) == sorted(PROFILES)
    assert all(entry.queued == 0 and entry.qualified_active == 0 for entry in report)
    assert [entry.profile for entry in report] == sorted(PROFILES)


def test_inactive_workers_do_not_count_as_supply():
    report = _by_profile(build_profile_gap_report([_task("rust")], [_worker("w", ["rust"], active=False)]))
    assert report["rust"].qualified_active == 0
    assert report["rust"].unsupplied


def test_profiles_are_normalized_and_deduplicated_per_worker():
    report = _by_profile(
        build_profile_gap_report([_task(" Python ")], [_worker("w", ["PYTHON", "python", "Go"])])
    )
    assert report["python"] == ProfileGap("python", 1, 1)
    assert report["go"] == ProfileGap("go", 0, 1)


def test_input_order_does_not_change_report():
    forward = build_profile_gap_report(TASKS, WORKERS)
    backward = build_profile_gap_report(list(reversed(TASKS)), list(reversed(WORKERS)))
    assert forward == backward


def test_accepts_generators():
    report = build_profile_gap_report((t for t in TASKS), (w for w in WORKERS))
    assert report == build_profile_gap_report(TASKS, WORKERS)


def test_profile_gap_is_frozen():
    entry = ProfileGap("python", 1, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.queued = 2


@pytest.mark.parametrize("bad", [None, "python", b"python", {"profile": "python"}, 42])
def test_rejects_non_iterable_tasks(bad):
    with pytest.raises(TypeError):
        build_profile_gap_report(bad, [])


@pytest.mark.parametrize("bad", [None, "w", {"worker_id": "w"}, 3.5])
def test_rejects_non_iterable_workers(bad):
    with pytest.raises(TypeError):
        build_profile_gap_report([], bad)


def test_rejects_non_mapping_rows():
    with pytest.raises(TypeError, match="task 0"):
        build_profile_gap_report(["python"], [])
    with pytest.raises(TypeError, match="worker 0"):
        build_profile_gap_report([], [("w", ["python"], True)])


@pytest.mark.parametrize("profile", [None, "", "   ", 7, "java", "public repo"])
def test_rejects_bad_task_profile(profile):
    with pytest.raises(ValueError, match="task 0"):
        build_profile_gap_report([_task(profile)], [])


def test_rejects_missing_task_profile():
    with pytest.raises(ValueError, match="profile"):
        build_profile_gap_report([{}], [])


@pytest.mark.parametrize("worker_id", [None, "", "  ", 5])
def test_rejects_bad_worker_id(worker_id):
    with pytest.raises(ValueError, match="worker_id"):
        build_profile_gap_report([], [_worker(worker_id, ["go"])])


def test_rejects_duplicate_worker_id():
    with pytest.raises(ValueError, match="duplicate"):
        build_profile_gap_report([], [_worker("w", ["go"]), _worker(" w ", ["rust"])])


@pytest.mark.parametrize("active", [None, 1, "yes"])
def test_rejects_non_bool_active(active):
    with pytest.raises(ValueError, match="active"):
        build_profile_gap_report([], [_worker("w", ["go"], active=active)])


@pytest.mark.parametrize("profiles", [None, [], (), "python", {"python"}])
def test_rejects_bad_worker_profiles(profiles):
    with pytest.raises(ValueError, match="profiles"):
        build_profile_gap_report([], [_worker("w", profiles)])


def test_rejects_unknown_worker_profile():
    with pytest.raises(ValueError, match="unknown profile"):
        build_profile_gap_report([], [_worker("w", ["python", "cobol"])])


def test_render_markdown_is_ranked_and_signed():
    text = render_profile_gap_markdown(build_profile_gap_report(TASKS, WORKERS))
    assert text == (
        "# Runtime profile supply vs demand\n"
        "\n"
        "| rank | profile | queued | qualified active | gap | demand per worker |\n"
        "|---|---|---|---|---|---|\n"
        "| 1 | rust | 2 | 0 | 2 | unsupplied |\n"
        "| 2 | python | 6 | 2 | 4 | 3.00 |\n"
        "| 3 | node | 3 | 2 | 1 | 1.50 |\n"
        "| 4 | go | 1 | 2 | -1 | 0.50 |\n"
        "\n"
        "-- The Ormas team\n"
    )


def test_render_marks_idle_profiles_as_not_applicable():
    text = render_profile_gap_markdown(build_profile_gap_report([], []))
    assert "| 1 | go | 0 | 0 | 0 | n/a |" in text


def test_render_rejects_foreign_entries():
    with pytest.raises(TypeError, match="ProfileGap"):
        render_profile_gap_markdown([{"profile": "python"}])
