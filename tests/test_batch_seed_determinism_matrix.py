import copy

import pytest

from subnet_replay.batch_seed_determinism_matrix import (
    CROSS_ENVIRONMENT,
    INTRA_ENVIRONMENT,
    build_determinism_matrix,
    render_matrix_text,
)


def rec(case, seed, env, digest):
    return {"test_case": case, "seed": seed, "environment": env, "digest": digest}


def test_empty_input():
    m = build_determinism_matrix([])
    assert m.cases == () and m.determinism_pct == 100.0
    assert m.environments == () and m.seeds == ()


def test_all_consistent_across_envs_and_seeds():
    rows = [
        rec("t1", 1, "public repo", "aa"),
        rec("t1", 1, "private repo", "AA "),
        rec("t1", 2, "public repo", "bb"),
        rec("t1", 2, "private repo", "bb"),
    ]
    m = build_determinism_matrix(rows)
    assert m.deterministic_cases == ("t1",)
    assert m.nondeterministic_cases == ()
    assert m.environments == ("private repo", "public repo")
    assert m.seeds == ("1", "2")
    assert all(c.consistent and c.divergence is None for c in m.cells)


def test_cross_environment_divergence():
    m = build_determinism_matrix(
        [rec("t", 7, "a", "x"), rec("t", 7, "b", "y"), rec("ok", 7, "a", "z")]
    )
    assert m.nondeterministic_cases == ("t",)
    assert m.deterministic_cases == ("ok",)
    assert m.cases[1].reasons == (CROSS_ENVIRONMENT,)
    assert m.cases[1].divergent_seeds == ("7",)
    assert m.determinism_pct == 50.0


def test_intra_environment_divergence_from_repeats():
    m = build_determinism_matrix(
        [rec("t", "s", "a", "x"), rec("t", "s", "a", "y"), rec("t", "s", "b", "x")]
    )
    cell = m.cells[0]
    assert cell.divergence == INTRA_ENVIRONMENT
    assert cell.distinct_digests == ("x", "y")
    assert dict(cell.digests_by_environment)["a"] == ("x", "y")


def test_repeats_with_same_digest_are_consistent():
    m = build_determinism_matrix([rec("t", 1, "a", "x")] * 3)
    assert m.cells[0].consistent


def test_different_seeds_may_differ():
    m = build_determinism_matrix([rec("t", 1, "a", "x"), rec("t", 2, "a", "y")])
    assert m.nondeterministic_cases == ()
    assert m.cases[0].seeds_checked == 2


def test_order_independent_and_input_not_mutated():
    rows = [rec("b", 2, "e2", "1"), rec("a", 1, "e1", "2"), rec("a", 1, "e2", "3")]
    snapshot = copy.deepcopy(rows)
    m1 = build_determinism_matrix(rows)
    m2 = build_determinism_matrix(list(reversed(rows)))
    assert rows == snapshot
    assert m1.cases == m2.cases and m1.nondeterministic_cases == ("a",)
    assert [c.test_case for c in m1.cases] == ["a", "b"]


def test_accepts_generator():
    m = build_determinism_matrix(rec("t", 1, "a", "x") for _ in range(2))
    assert m.deterministic_cases == ("t",)


@pytest.mark.parametrize("bad", ["abc", b"x", {"a": 1}, 5, None])
def test_bad_container(bad):
    with pytest.raises(TypeError):
        build_determinism_matrix(bad)


def test_bad_records():
    with pytest.raises(TypeError):
        build_determinism_matrix(["x"])
    with pytest.raises(ValueError):
        build_determinism_matrix([{"test_case": "t", "seed": 1, "environment": "a"}])
    with pytest.raises(ValueError):
        build_determinism_matrix([rec("t", 1, "a", "  ")])
    with pytest.raises(TypeError):
        build_determinism_matrix([rec("t", True, "a", "x")])
    with pytest.raises(TypeError):
        build_determinism_matrix([rec("t", 1.5, "a", "x")])
    with pytest.raises(TypeError):
        build_determinism_matrix([rec(3, 1, "a", "x")])
    with pytest.raises(ValueError):
        build_determinism_matrix([rec("", 1, "a", "x")])


def test_render_text():
    m = build_determinism_matrix(
        [rec("good", 1, "a", "x"), rec("bad", 1, "a", "x"), rec("bad", 1, "b", "y")]
    )
    assert render_matrix_text(m) == (
        "determinism 50.00%\n"
        "bad: NONDETERMINISTIC seeds=1 reasons=cross_environment\n"
        "good: ok (1 seeds)\n"
    )
    with pytest.raises(TypeError):
        render_matrix_text({})
