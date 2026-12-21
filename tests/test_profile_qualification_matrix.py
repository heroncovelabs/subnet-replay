import pytest

from subnet_replay.profile_qualification_matrix import (
    PROFILES,
    ProfileSupply,
    build_profile_supply_matrix,
)


def _worker(worker_id="w1", active=True, capacity=4, profiles=("python",)):
    return {"worker_id": worker_id, "active": active, "capacity": capacity, "qualified_profiles": list(profiles)}


FLEET = [
    _worker("public-repo-a", True, 4, ["python", "node", "pnpm"]),
    _worker("private-repo-b", True, 2, ["go", "Cargo"]),
    _worker("graded-c", True, 2, [" python ", "go"]),
    _worker("idle-d", False, 8, list(PROFILES)),
]


def _row(matrix, profile):
    return next(row for row in matrix.rows if row.profile == profile)


def test_profiles_cover_all_runtimes_in_fixed_order():
    assert PROFILES == ("python", "node", "pnpm", "go", "cargo")


def test_matrix_sums_only_active_qualified_capacity():
    matrix = build_profile_supply_matrix(FLEET)
    assert [row.profile for row in matrix.rows] == list(PROFILES)
    assert matrix.active_workers == 3
    assert matrix.inactive_workers == 1
    assert matrix.active_capacity == 8
    assert _row(matrix, "python") == ProfileSupply("python", 2, 6, 8)
    assert _row(matrix, "node") == ProfileSupply("node", 1, 4, 8)
    assert _row(matrix, "pnpm") == ProfileSupply("pnpm", 1, 4, 8)
    assert _row(matrix, "go") == ProfileSupply("go", 2, 4, 8)
    assert _row(matrix, "cargo") == ProfileSupply("cargo", 1, 2, 8)
    assert _row(matrix, "python").capacity_share == pytest.approx(0.75)
    assert matrix.uncovered_profiles == ()


def test_matrix_is_independent_of_worker_order():
    assert build_profile_supply_matrix(FLEET) == build_profile_supply_matrix(list(reversed(FLEET)))


def test_uncovered_profiles_include_zero_capacity_and_inactive_only():
    workers = [
        _worker("a", True, 3, ["python"]),
        _worker("b", True, 0, ["node"]),
        _worker("c", False, 5, ["go"]),
    ]
    matrix = build_profile_supply_matrix(workers)
    assert matrix.uncovered_profiles == ("node", "pnpm", "go", "cargo")
    assert _row(matrix, "node").qualified_workers == 1


def test_empty_fleet_yields_zero_rows_and_na_total():
    matrix = build_profile_supply_matrix([])
    assert matrix.active_workers == 0 and matrix.active_capacity == 0
    assert all(row.capacity_share == 0.0 for row in matrix.rows)
    assert matrix.uncovered_profiles == PROFILES
    assert matrix.to_markdown().splitlines()[-1] == "| **active** | 0 | 0 | n/a |"


def test_worker_without_profiles_counts_toward_active_capacity_only():
    matrix = build_profile_supply_matrix([_worker("a", True, 5, []), _worker("b", True, 5, ["pnpm"])])
    assert matrix.active_capacity == 10
    assert _row(matrix, "pnpm").capacity_share == pytest.approx(0.5)


def test_markdown_table_is_deterministic():
    expected = (
        "| profile | qualified workers | qualified capacity | capacity share |\n"
        "|---|---|---|---|\n"
        "| python | 2 | 6 | 75.00% |\n"
        "| node | 1 | 4 | 50.00% |\n"
        "| pnpm | 1 | 4 | 50.00% |\n"
        "| go | 2 | 4 | 50.00% |\n"
        "| cargo | 1 | 2 | 25.00% |\n"
        "| **active** | 3 | 8 | 100.00% |\n"
    )
    assert build_profile_supply_matrix(FLEET).to_markdown() == expected


def test_accepts_generator_and_tuple_profiles():
    workers = (_worker(f"w{i}", True, 1, ("go",)) for i in range(3))
    assert _row(build_profile_supply_matrix(workers), "go").qualified_capacity == 3


@pytest.mark.parametrize("workers", [None, "python", b"go", {"worker_id": "a"}, 5])
def test_rejects_non_iterable_workers(workers):
    with pytest.raises(TypeError):
        build_profile_supply_matrix(workers)


def test_rejects_non_mapping_worker():
    with pytest.raises(TypeError, match="worker 0"):
        build_profile_supply_matrix([["a", True]])


@pytest.mark.parametrize(
    "override, message",
    [
        ({"worker_id": ""}, "worker_id"),
        ({"worker_id": "  "}, "worker_id"),
        ({"worker_id": 7}, "worker_id"),
        ({"active": 1}, "active"),
        ({"active": None}, "active"),
        ({"capacity": -1}, "capacity"),
        ({"capacity": 2.5}, "capacity"),
        ({"capacity": True}, "capacity"),
        ({"capacity": None}, "capacity"),
        ({"qualified_profiles": ["ruby"]}, "unknown profile"),
        ({"qualified_profiles": [3]}, "unknown profile"),
        ({"qualified_profiles": ["node", "NODE"]}, "duplicate profile"),
    ],
)
def test_rejects_malformed_worker(override, message):
    worker = {**_worker(), **override}
    with pytest.raises(ValueError, match=message):
        build_profile_supply_matrix([worker])


@pytest.mark.parametrize("profiles", [None, "python", {"python": True}, 3])
def test_rejects_non_iterable_profiles(profiles):
    worker = {**_worker(), "qualified_profiles": profiles}
    with pytest.raises(TypeError, match="qualified_profiles"):
        build_profile_supply_matrix([worker])


def test_rejects_duplicate_worker_id_after_stripping():
    with pytest.raises(ValueError, match="duplicate worker_id"):
        build_profile_supply_matrix([_worker("a"), _worker(" a ")])
