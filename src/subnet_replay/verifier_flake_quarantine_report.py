"""Verifier flake quarantine report: tests with inconsistent outcomes on identical commits.

Stdlib only. A test that both passes and fails on the same commit of the same
repo is flaky: its outcome is noise rather than signal, and Graded results
that depend on it are less trustworthy. This module finds such tests, decides
which ones to quarantine, and estimates how much flake noise the replay holds.

Each run is a mapping or an object with matching attributes providing:

``repo``
    Either ``"public repo"`` or ``"private repo"`` (see :data:`REPO_KINDS`).
``commit``
    Non-empty commit identifier. Surrounding whitespace is ignored.
``test``
    Non-empty test identifier. Surrounding whitespace is ignored.
``outcome``
    Either ``"pass"`` or ``"fail"`` (see :data:`OUTCOMES`).

Flake noise is measured per (repo, commit, test) group: in a flaky group the
runs with the minority outcome are counted as noise runs (on a tie, half the
runs). The overall noise estimate is the share of noise runs among all runs
in groups with at least two runs, since a single run cannot reveal a flake.

The report is deterministic: flaky tests are ranked by descending noise runs,
then descending flake rate, then repo kind order, then test identifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = [
    "OUTCOMES",
    "REPO_KINDS",
    "FlakeQuarantineReport",
    "FlakyTest",
    "RepoNoise",
    "build_flake_quarantine_report",
    "render_report_markdown",
]

REPO_KINDS: tuple[str, ...] = ("public repo", "private repo")
OUTCOMES: tuple[str, ...] = ("pass", "fail")
SIGNATURE = "The Ormas team"
DEFAULT_MIN_FLAKY_COMMITS = 1
DEFAULT_MIN_FLAKE_RATE = 0.0


@dataclass(frozen=True)
class FlakyTest:
    """A test that had inconsistent outcomes on at least one commit.

    ``repeated_commits`` counts the commits on which the test ran at least
    twice; ``flaky_commits`` lists, sorted, the commits on which it both
    passed and failed.
    """

    repo: str
    test: str
    runs: int
    passes: int
    failures: int
    repeated_commits: int
    flaky_commits: tuple[str, ...]
    noise_runs: int
    quarantined: bool

    @property
    def flake_rate(self) -> float:
        """Return the fraction of repeated commits on which the test flaked."""
        return len(self.flaky_commits) / self.repeated_commits

    @property
    def noise_rate(self) -> float:
        """Return the fraction of the test's runs counted as flake noise."""
        return self.noise_runs / self.runs


@dataclass(frozen=True)
class RepoNoise:
    """Flake noise totals for one repo kind."""

    repo: str
    runs: int
    repeated_runs: int
    noise_runs: int

    @property
    def noise_estimate(self) -> float | None:
        """Return the noise share of repeated runs, ``None`` without repeats."""
        return None if self.repeated_runs == 0 else self.noise_runs / self.repeated_runs


@dataclass(frozen=True)
class FlakeQuarantineReport:
    """Flaky tests, the quarantine decision for each, and noise totals."""

    flaky_tests: tuple[FlakyTest, ...]
    repos: tuple[RepoNoise, ...]
    min_flaky_commits: int
    min_flake_rate: float

    @property
    def quarantined(self) -> tuple[FlakyTest, ...]:
        """Return the flaky tests selected for quarantine, in report order."""
        return tuple(item for item in self.flaky_tests if item.quarantined)

    @property
    def total_runs(self) -> int:
        """Return the number of runs in the report."""
        return sum(repo.runs for repo in self.repos)

    @property
    def repeated_runs(self) -> int:
        """Return the number of runs in groups with at least two runs."""
        return sum(repo.repeated_runs for repo in self.repos)

    @property
    def noise_runs(self) -> int:
        """Return the number of runs counted as flake noise."""
        return sum(repo.noise_runs for repo in self.repos)

    @property
    def noise_estimate(self) -> float | None:
        """Return the overall noise share of repeated runs, ``None`` without repeats."""
        repeated = self.repeated_runs
        return None if repeated == 0 else self.noise_runs / repeated


def build_flake_quarantine_report(
    runs: Iterable[Any],
    *,
    min_flaky_commits: int = DEFAULT_MIN_FLAKY_COMMITS,
    min_flake_rate: float = DEFAULT_MIN_FLAKE_RATE,
) -> FlakeQuarantineReport:
    """Aggregate verifier ``runs`` into a :class:`FlakeQuarantineReport`.

    A flaky test is quarantined when it flaked on at least
    ``min_flaky_commits`` commits and its flake rate is at least
    ``min_flake_rate``. Raises :class:`TypeError` or :class:`ValueError` for
    malformed runs or thresholds.
    """
    if isinstance(min_flaky_commits, bool) or not isinstance(min_flaky_commits, int):
        raise TypeError(f"min_flaky_commits must be an integer, got {min_flaky_commits!r}")
    if min_flaky_commits < 1:
        raise ValueError(f"min_flaky_commits must be at least 1, got {min_flaky_commits!r}")
    if isinstance(min_flake_rate, bool) or not isinstance(min_flake_rate, (int, float)):
        raise TypeError(f"min_flake_rate must be a number, got {min_flake_rate!r}")
    if not 0.0 <= min_flake_rate <= 1.0:
        raise ValueError(f"min_flake_rate must be within [0, 1], got {min_flake_rate!r}")

    groups: dict[tuple[str, str, str], list[int]] = {}
    for index, run in enumerate(runs):
        repo, commit, test, outcome = _parse(run, index)
        counts = groups.setdefault((repo, test, commit), [0, 0])
        counts[OUTCOMES.index(outcome)] += 1

    per_test: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    for (repo, test, commit), (passes, failures) in groups.items():
        per_test.setdefault((repo, test), []).append((commit, passes, failures))

    flaky_tests = []
    for (repo, test), commits in per_test.items():
        flaky = sorted(commit for commit, passes, failures in commits if passes and failures)
        if not flaky:
            continue
        repeated = sum(1 for _, passes, failures in commits if passes + failures > 1)
        flake_rate = len(flaky) / repeated
        flaky_tests.append(
            FlakyTest(
                repo=repo,
                test=test,
                runs=sum(passes + failures for _, passes, failures in commits),
                passes=sum(passes for _, passes, _ in commits),
                failures=sum(failures for _, _, failures in commits),
                repeated_commits=repeated,
                flaky_commits=tuple(flaky),
                noise_runs=sum(min(passes, failures) for _, passes, failures in commits),
                quarantined=len(flaky) >= min_flaky_commits and flake_rate >= min_flake_rate,
            )
        )
    flaky_tests.sort(key=lambda item: (-item.noise_runs, -item.flake_rate, REPO_KINDS.index(item.repo), item.test))

    repos = []
    for repo in REPO_KINDS:
        sizes = [(sum(counts), min(counts)) for key, counts in groups.items() if key[0] == repo]
        repos.append(
            RepoNoise(
                repo=repo,
                runs=sum(size for size, _ in sizes),
                repeated_runs=sum(size for size, _ in sizes if size > 1),
                noise_runs=sum(noise for _, noise in sizes),
            )
        )
    return FlakeQuarantineReport(tuple(flaky_tests), tuple(repos), min_flaky_commits, float(min_flake_rate))


def render_report_markdown(report: FlakeQuarantineReport) -> str:
    """Render a :class:`FlakeQuarantineReport` as Markdown signed by the team."""
    lines = [
        "# Verifier flake quarantine report",
        "",
        f"- Runs: {report.total_runs} ({report.repeated_runs} on repeated commits)",
        f"- Flaky tests: {len(report.flaky_tests)} ({len(report.quarantined)} quarantined)",
        f"- Estimated flake noise: {_fmt_rate(report.noise_estimate)} ({report.noise_runs} noise runs)",
        f"- Quarantine rule: flaked on at least {report.min_flaky_commits} commit(s)"
        f" with a flake rate of at least {_fmt_rate(report.min_flake_rate)}",
        "",
        "## Noise by repo",
        "",
    ]
    repo_rows = [
        [repo.repo, str(repo.runs), str(repo.repeated_runs), str(repo.noise_runs), _fmt_rate(repo.noise_estimate)]
        for repo in report.repos
    ]
    lines += _md_table(["Repo", "Runs", "Repeated runs", "Noise runs", "Noise estimate"], repo_rows)

    test_rows = [
        [
            item.repo,
            _escape(item.test),
            "yes" if item.quarantined else "no",
            f"{len(item.flaky_commits)}/{item.repeated_commits}",
            _fmt_rate(item.flake_rate),
            f"{item.passes}/{item.failures}",
            str(item.noise_runs),
            _escape(", ".join(item.flaky_commits)),
        ]
        for item in report.flaky_tests
    ]
    lines += ["", "## Flaky tests", ""]
    lines += _md_table(
        ["Repo", "Test", "Quarantined", "Flaky commits", "Flake rate", "Pass/Fail", "Noise runs", "Commits"],
        test_rows,
    )
    lines += ["", f"_Graded replay flake report prepared by {SIGNATURE}._"]
    return "\n".join(lines) + "\n"


def _parse(run: Any, index: int) -> tuple[str, str, str, str]:
    repo = _field(run, "repo", index)
    if repo not in REPO_KINDS:
        raise ValueError(f"run {index} repo must be one of {REPO_KINDS!r}, got {repo!r}")
    commit = _text(_field(run, "commit", index), "commit", index)
    test = _text(_field(run, "test", index), "test", index)
    outcome = _field(run, "outcome", index)
    if outcome not in OUTCOMES:
        raise ValueError(f"run {index} outcome must be one of {OUTCOMES!r}, got {outcome!r}")
    return repo, commit, test, outcome


def _text(value: Any, name: str, index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"run {index} {name} must be a non-empty string, got {value!r}")
    return value.strip()


def _field(run: Any, name: str, index: int) -> Any:
    if isinstance(run, Mapping):
        if name not in run:
            raise ValueError(f"run {index} is missing {name!r}")
        return run[name]
    if not hasattr(run, name):
        raise ValueError(f"run {index} is missing {name!r}")
    return getattr(run, name)


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"
