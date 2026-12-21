import hashlib
import random

import pytest

from subnet_replay.miner_wall_time_percentile_tracker import (
    render_rollup_md,
    track_wall_time_percentiles,
)


def slot(identity):
    return "slot-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]


def rec(miner, wall, accepted=True, size="small", tier="public repo"):
    return {"miner": miner, "size_class": size, "repo_tier": tier, "wall_time_s": wall, "accepted": accepted}


def test_percentiles_and_acceptance_rate():
    rows = track_wall_time_percentiles(rec("m1", s, accepted=s <= 80) for s in range(1, 101))
    total = rows[0]
    assert total.slot == "all"
    assert (total.count, total.accepted_count, total.acceptance_rate) == (100, 80, 0.8)
    assert (total.p50_s, total.p90_s, total.p95_s) == (50.0, 90.0, 95.0)
    assert rows[1].slot == slot("m1")


def test_grouping_by_size_and_tier_sorted():
    rows = track_wall_time_percentiles(
        [
            rec("a", 1, size="small", tier="private repo"),
            rec("a", 2, size="large", tier="public repo"),
            rec("b", 3, size="small", tier="public repo"),
        ]
    )
    keys = [(r.size_class, r.repo_tier, r.slot == "all") for r in rows]
    assert keys == [
        ("large", "public repo", True),
        ("large", "public repo", False),
        ("small", "private repo", True),
        ("small", "private repo", False),
        ("small", "public repo", True),
        ("small", "public repo", False),
    ]


def test_miner_identity_never_reported():
    rows = track_wall_time_percentiles([rec("secret-miner-id", 1.0)])
    text = render_rollup_md(rows)
    assert "secret-miner-id" not in text and slot("secret-miner-id") in text


def test_order_independent():
    data = [rec(f"m{i % 3}", i * 1.5, accepted=i % 2 == 0) for i in range(30)]
    shuffled = data[:]
    random.Random(7).shuffle(shuffled)
    assert track_wall_time_percentiles(data) == track_wall_time_percentiles(shuffled)


def test_empty_input():
    assert track_wall_time_percentiles([]) == []


def test_single_sample_and_zero_acceptance():
    [total, _] = track_wall_time_percentiles([rec("a", 0, accepted=False)])
    assert (total.p50_s, total.p95_s, total.acceptance_rate) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "bad",
    [
        {**rec("a", 1), "miner": ""},
        {**rec("a", 1), "size_class": " "},
        {**rec("a", 1), "repo_tier": "other"},
        rec("a", -1),
        rec("a", float("nan")),
        rec("a", float("inf")),
        rec("a", True),
        rec("a", "3"),
        rec("a", 1, accepted=1),
        {"miner": "a", "size_class": "s", "repo_tier": "public repo", "accepted": True},
    ],
)
def test_invalid_records_raise_value_error(bad):
    with pytest.raises(ValueError):
        track_wall_time_percentiles([bad])


@pytest.mark.parametrize("bad", [None, "text", b"x", {"a": 1}])
def test_invalid_container_raises_type_error(bad):
    with pytest.raises(TypeError):
        track_wall_time_percentiles(bad)


def test_non_mapping_record_raises_type_error():
    with pytest.raises(TypeError):
        track_wall_time_percentiles([5])


def test_render_markdown():
    out = render_rollup_md(track_wall_time_percentiles([rec("a", 2.0), rec("a", 4.0, accepted=False)]))
    lines = out.splitlines()
    assert lines[0].startswith("| size class | repo tier | slot |")
    assert "| small | public repo | all | 2 | 50.00% | 2.000 | 4.000 | 4.000 |" in lines
    assert out.endswith("\n")
