from types import SimpleNamespace

import pytest

from subnet_replay.verifier_flake_quarantine_report import (
    OUTCOMES,
    REPO_KINDS,
    FlakeQuarantineReport,
    FlakyTest,
    RepoNoise,
    build_flake_quarantine_report,
    render_report_markdown,
)

PUBLIC = "public repo"
PRIVATE = "private repo"


def _run(repo, commit, test, outcome):
    return {"repo": repo, "commit": commit, "test": test, "outcome": outcome}


def _runs():
    return [
        _run(PUBLIC, "c1", "test_a", "pass"),
        _run(PUBLIC, "c1", "test_a", "fail"),
        _run(PUBLIC, "c1", "test_a", "pass"),
        _run(PUBLIC, "c2", "test_a", "pass"),
        _run(PUBLIC, "c2", "test_a", "pass"),
        _run(PUBLIC, "c3", "test_a", "pass"),
        _run(PUBLIC, "c1", "test_b", "fail"),
        _run(PUBLIC, "c1", "test_b", "fail"),
        _run(PUBLIC, "c1", "test_c", "pass"),
        _run(PUBLIC, "c1", "test_c", "fail"),
        _run(PUBLIC, "c2", "test_c", "fail"),
        _run(PUBLIC, "c2", "test_c", "pass"),
        _run(PRIVATE, "c9", "test_a", "pass"),
        _run(PRIVATE, "c9", "test_a", "fail"),
        _run(PRIVATE, "c9", "test_a", "fail"),
        _run(PRIVATE, "c9", "test_a", "pass"),
    ]


def test_constants():
    assert REPO_KINDS == ("public repo", "private repo")
    assert OUTCOMES == ("pass", "fail")


def test_flaky_tests_are_detected_and_ranked():
    report = build_flake_quarantine_report(_runs())
    keys = [(item.repo, item.test) for item in report.flaky_tests]
    assert keys == [(PUBLIC, "test_c"), (PRIVATE, "test_a"), (PUBLIC, "test_a")]
    assert all(item.test != "test_b" for item in report.flaky_tests)


def test_flaky_test_fields():
    report = build_flake_quarantine_report(_runs())
    public_a = report.flaky_tests[2]
    assert public_a == FlakyTest(
        repo=PUBLIC,
        test="test_a",
        runs=6,
        passes=5,
        failures=1,
        repeated_commits=2,
        flaky_commits=("c1",),
        noise_runs=1,
        quarantined=True,
    )
    assert public_a.flake_rate == 0.5
    assert public_a.noise_rate == pytest.approx(1 / 6)
    public_c = report.flaky_tests[0]
    assert public_c.flaky_commits == ("c1", "c2")
    assert public_c.flake_rate == 1.0
    assert public_c.noise_runs == 2


def test_tie_counts_half_the_runs_as_noise():
    report = build_flake_quarantine_report(_runs())
    private_a = report.flaky_tests[1]
    assert (private_a.runs, private_a.noise_runs) == (4, 2)
    assert private_a.noise_rate == 0.5


def test_noise_totals_per_repo_and_overall():
    report = build_flake_quarantine_report(_runs())
    assert report.repos == (
        RepoNoise(PUBLIC, runs=12, repeated_runs=11, noise_runs=3),
        RepoNoise(PRIVATE, runs=4, repeated_runs=4, noise_runs=2),
    )
    assert report.repos[0].noise_estimate == pytest.approx(3 / 11)
    assert report.repos[1].noise_estimate == 0.5
    assert (report.total_runs, report.repeated_runs, report.noise_runs) == (16, 15, 5)
    assert report.noise_estimate == pytest.approx(1 / 3)


def test_default_quarantines_every_flaky_test():
    report = build_flake_quarantine_report(_runs())
    assert report.quarantined == report.flaky_tests
    assert (report.min_flaky_commits, report.min_flake_rate) == (1, 0.0)


def test_min_flaky_commits_threshold():
    report = build_flake_quarantine_report(_runs(), min_flaky_commits=2)
    assert [(item.repo, item.test) for item in report.quarantined] == [(PUBLIC, "test_c")]
    assert len(report.flaky_tests) == 3


def test_min_flake_rate_threshold():
    report = build_flake_quarantine_report(_runs(), min_flake_rate=0.75)
    assert [(item.repo, item.test) for item in report.quarantined] == [(PUBLIC, "test_c"), (PRIVATE, "test_a")]
    report = build_flake_quarantine_report(_runs(), min_flake_rate=1)
    assert report.min_flake_rate == 1.0
    assert len(report.quarantined) == 2


def test_same_test_name_in_each_repo_is_kept_apart():
    runs = [
        _run(PUBLIC, "c1", "test_x", "pass"),
        _run(PRIVATE, "c1", "test_x", "fail"),
    ]
    report = build_flake_quarantine_report(runs)
    assert report.flaky_tests == ()
    assert report.noise_estimate is None


def test_different_commits_are_not_flaky():
    runs = [_run(PUBLIC, "c1", "t", "pass"), _run(PUBLIC, "c2", "t", "fail")]
    report = build_flake_quarantine_report(runs)
    assert report.flaky_tests == ()
    assert report.total_runs == 2
    assert report.repeated_runs == 0


def test_whitespace_is_stripped_from_identifiers():
    runs = [_run(PUBLIC, " c1 ", "t ", "pass"), _run(PUBLIC, "c1", " t", "fail")]
    report = build_flake_quarantine_report(runs)
    assert len(report.flaky_tests) == 1
    assert report.flaky_tests[0].test == "t"
    assert report.flaky_tests[0].flaky_commits == ("c1",)


def test_attribute_objects_and_generators_are_accepted():
    runs = (SimpleNamespace(**run) for run in _runs())
    assert build_flake_quarantine_report(runs) == build_flake_quarantine_report(_runs())


def test_report_is_order_independent():
    assert build_flake_quarantine_report(list(reversed(_runs()))) == build_flake_quarantine_report(_runs())


def test_empty_input():
    report = build_flake_quarantine_report([])
    assert isinstance(report, FlakeQuarantineReport)
    assert report.flaky_tests == ()
    assert report.quarantined == ()
    assert report.total_runs == 0
    assert report.noise_estimate is None
    assert [repo.noise_estimate for repo in report.repos] == [None, None]


@pytest.mark.parametrize(
    "field, value",
    [
        ("repo", "public"),
        ("repo", None),
        ("commit", ""),
        ("commit", "   "),
        ("commit", 7),
        ("test", ""),
        ("test", None),
        ("outcome", "skip"),
        ("outcome", True),
    ],
)
def test_invalid_field_values_raise(field, value):
    run = _run(PUBLIC, "c1", "t", "pass")
    run[field] = value
    with pytest.raises(ValueError, match="run 0"):
        build_flake_quarantine_report([run])


@pytest.mark.parametrize("field", ["repo", "commit", "test", "outcome"])
def test_missing_fields_raise(field):
    run = _run(PUBLIC, "c1", "t", "pass")
    del run[field]
    with pytest.raises(ValueError, match=f"missing '{field}'"):
        build_flake_quarantine_report([run])
    with pytest.raises(ValueError, match=f"missing '{field}'"):
        build_flake_quarantine_report([SimpleNamespace(**run)])


@pytest.mark.parametrize("value", [1.5, "1", True, None])
def test_min_flaky_commits_type_errors(value):
    with pytest.raises(TypeError):
        build_flake_quarantine_report([], min_flaky_commits=value)


@pytest.mark.parametrize("value", [0, -1])
def test_min_flaky_commits_value_errors(value):
    with pytest.raises(ValueError):
        build_flake_quarantine_report([], min_flaky_commits=value)


@pytest.mark.parametrize("value", ["0.5", True, None])
def test_min_flake_rate_type_errors(value):
    with pytest.raises(TypeError):
        build_flake_quarantine_report([], min_flake_rate=value)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
def test_min_flake_rate_value_errors(value):
    with pytest.raises(ValueError):
        build_flake_quarantine_report([], min_flake_rate=value)


def test_render_markdown():
    text = render_report_markdown(build_flake_quarantine_report(_runs(), min_flaky_commits=2))
    assert text.startswith("# Verifier flake quarantine report\n")
    assert "- Runs: 16 (15 on repeated commits)" in text
    assert "- Flaky tests: 3 (1 quarantined)" in text
    assert "- Estimated flake noise: 33.33% (5 noise runs)" in text
    assert "flaked on at least 2 commit(s) with a flake rate of at least 0.00%" in text
    assert "| public repo | 12 | 11 | 3 | 27.27% |" in text
    assert "| private repo | 4 | 4 | 2 | 50.00% |" in text
    assert "| public repo | test_c | yes | 2/2 | 100.00% | 2/2 | 2 | c1, c2 |" in text
    assert "| public repo | test_a | no | 1/2 | 50.00% | 5/1 | 1 | c1 |" in text
    assert text.endswith("_Graded replay flake report prepared by The Ormas team._\n")


def test_render_markdown_empty_and_escaping():
    empty = render_report_markdown(build_flake_quarantine_report([]))
    assert "- Estimated flake noise: n/a (0 noise runs)" in empty
    assert "## Flaky tests\n\n_None._" in empty
    runs = [_run(PUBLIC, "c1", "a|b", "pass"), _run(PUBLIC, "c1", "a|b", "fail")]
    text = render_report_markdown(build_flake_quarantine_report(runs))
    assert "| public repo | a\\|b | yes |" in text


def test_render_is_deterministic():
    first = render_report_markdown(build_flake_quarantine_report(_runs()))
    second = render_report_markdown(build_flake_quarantine_report(list(reversed(_runs()))))
    assert first == second
