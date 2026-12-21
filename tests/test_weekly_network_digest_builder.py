from datetime import date, datetime

import pytest

from subnet_replay.weekly_network_digest_builder import (
    PRIVATE_TITLE,
    REDACTED,
    SIGNATURE,
    build_weekly_network_digest,
    sanitize_text,
)

WEEK = "2026-12-14"


def _delivery(job_id="job_a1", **overrides):
    item = {
        "job_id": job_id,
        "title": "Add replay cache",
        "repo": "public repo",
        "status": "accepted",
        "delivered_on": "2026-12-15",
        "graded": True,
    }
    item.update(overrides)
    return item


def _uptime(day="2026-12-14", checks=100, successes=99):
    return {"day": day, "checks": checks, "successes": successes}


def test_full_digest_matches_expected_markdown():
    deliveries = [
        _delivery("job_b2", title="Fix *bold* | pipe", delivered_on="2026-12-16", graded=False),
        _delivery("job_a1"),
        _delivery("job_c3", repo="private repo", title="Internal work"),
        _delivery("job_d4", status="rejected"),
    ]
    uptime = [_uptime("2026-12-15", 200, 200), _uptime("2026-12-14", 100, 98)]
    expected = "\n".join(
        [
            "# Weekly network digest: 2026-12-14 to 2026-12-20",
            "",
            "## Summary",
            "",
            "- Accepted deliveries: 3 of 4 (75.0%)",
            "- Public repo: 2",
            "- Private repo: 1",
            "- Graded: 2",
            "- Network uptime: 99.33%",
            "",
            "## Accepted deliveries",
            "",
            "| Date | Job | Repo | Graded | Title |",
            "| --- | --- | --- | --- | --- |",
            "| 2026-12-15 | job\\_a1 | public repo | yes | Add replay cache |",
            f"| 2026-12-15 | job\\_c3 | private repo | yes | {PRIVATE_TITLE} |",
            "| 2026-12-16 | job\\_b2 | public repo | no | Fix \\*bold\\* \\| pipe |",
            "",
            "## Uptime",
            "",
            "| Day | Uptime | Checks |",
            "| --- | --- | --- |",
            "| 2026-12-14 | 98.00% | 98/100 |",
            "| 2026-12-15 | 100.00% | 200/200 |",
            "| 2026-12-16 | no data | 0/0 |",
            "| 2026-12-17 | no data | 0/0 |",
            "| 2026-12-18 | no data | 0/0 |",
            "| 2026-12-19 | no data | 0/0 |",
            "| 2026-12-20 | no data | 0/0 |",
            "",
            "---",
            "",
            "The Ormas team",
            "",
        ]
    )
    assert build_weekly_network_digest(WEEK, deliveries, uptime) == expected


def test_output_is_deterministic_regardless_of_input_order():
    deliveries = [_delivery(f"job_{i}", delivered_on=f"2026-12-{14 + i % 7}") for i in range(6)]
    uptime = [_uptime(f"2026-12-{14 + i}") for i in range(7)]
    first = build_weekly_network_digest(WEEK, deliveries, uptime)
    second = build_weekly_network_digest(date(2026, 12, 14), list(reversed(deliveries)), reversed(uptime))
    assert first == second


def test_empty_week_renders_placeholders_and_signature():
    digest = build_weekly_network_digest(WEEK, [], [])
    assert "- Accepted deliveries: 0 of 0\n" in digest
    assert "- Network uptime: no data" in digest
    assert "_No accepted deliveries this week._" in digest
    assert digest.endswith(f"\n{SIGNATURE}\n")


def test_max_listed_truncates_with_note():
    deliveries = [_delivery(f"job_{i}") for i in range(3)]
    digest = build_weekly_network_digest(WEEK, deliveries, [], max_listed=1)
    assert "job\\_0" in digest and "job\\_1" not in digest
    assert "_2 more accepted deliveries not shown._" in digest
    digest = build_weekly_network_digest(WEEK, deliveries, [], max_listed=0)
    assert "| Date |" not in digest
    assert "_3 more accepted deliveries not shown._" in digest
    digest = build_weekly_network_digest(WEEK, deliveries, [], max_listed=2)
    assert "_1 more accepted delivery not shown._" in digest


def test_private_repo_titles_and_unknown_fields_never_leak():
    delivery = _delivery(repo="private repo", title="secret roadmap", reserve_usd=12.5, margin_pct=30)
    digest = build_weekly_network_digest(WEEK, [delivery], [])
    assert "secret roadmap" not in digest
    assert "reserve" not in digest and "margin" not in digest
    assert "12.5" not in digest and "30" not in digest.split("## Uptime")[0]
    assert PRIVATE_TITLE in digest


def test_titles_are_redacted_and_cleaned():
    delivery = _delivery(title="Ping  ops@example.com\x00about\nACME tooling")
    digest = build_weekly_network_digest(WEEK, [delivery], [], redact_terms=["acme"])
    assert f"Ping {REDACTED} about {REDACTED} tooling" in digest
    assert "example.com" not in digest and "ACME" not in digest


def test_sanitize_text_escapes_markdown_and_prefers_longest_term():
    assert sanitize_text("a_b [x](y) <tag> # `c`") == "a\\_b \\[x\\](y) \\<tag\\> \\# \\`c\\`"
    assert sanitize_text("Acme Labs and acme", ["Acme", "acme labs"]) == f"{REDACTED} and {REDACTED}"
    assert sanitize_text("a*b", ["a*b"]) == REDACTED


def test_terminology_in_output():
    digest = build_weekly_network_digest(WEEK, [_delivery(), _delivery("job_p", repo="private repo")], [])
    assert "Public repo: 1" in digest and "Private repo: 1" in digest
    assert "Graded: 2" in digest


@pytest.mark.parametrize(
    "week_start, error",
    [
        ("2026-13-01", ValueError),
        ("2026-12-1", ValueError),
        ("", ValueError),
        (datetime(2026, 12, 14), TypeError),
        (20261214, TypeError),
        (None, TypeError),
    ],
)
def test_invalid_week_start(week_start, error):
    with pytest.raises(error):
        build_weekly_network_digest(week_start, [], [])


@pytest.mark.parametrize(
    "deliveries, error",
    [
        (None, TypeError),
        ("job", TypeError),
        ({"job_id": "x"}, TypeError),
        ([["job_a1"]], TypeError),
        ([_delivery(job_id="")], ValueError),
        ([_delivery(job_id="bad id")], ValueError),
        ([_delivery(), _delivery()], ValueError),
        ([_delivery(title="   ")], ValueError),
        ([_delivery(repo="public")], ValueError),
        ([_delivery(status="done")], ValueError),
        ([_delivery(delivered_on="2026-12-21")], ValueError),
        ([_delivery(delivered_on="2026-12-13")], ValueError),
        ([_delivery(graded="yes")], TypeError),
        ([{k: v for k, v in _delivery().items() if k != "repo"}], ValueError),
        ([{k: v for k, v in _delivery().items() if k != "delivered_on"}], ValueError),
    ],
)
def test_invalid_deliveries(deliveries, error):
    with pytest.raises(error):
        build_weekly_network_digest(WEEK, deliveries, [])


@pytest.mark.parametrize(
    "uptime, error",
    [
        (None, TypeError),
        ({"day": WEEK}, TypeError),
        ([42], TypeError),
        ([_uptime(), _uptime()], ValueError),
        ([_uptime(day="2026-12-21")], ValueError),
        ([_uptime(checks=0, successes=0)], ValueError),
        ([_uptime(checks=10, successes=11)], ValueError),
        ([_uptime(successes=-1)], ValueError),
        ([_uptime(checks=10.0)], TypeError),
        ([_uptime(successes=True)], TypeError),
        ([{"day": WEEK, "checks": 10}], ValueError),
    ],
)
def test_invalid_uptime(uptime, error):
    with pytest.raises(error):
        build_weekly_network_digest(WEEK, [], uptime)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"max_listed": -1}, ValueError),
        ({"max_listed": True}, ValueError),
        ({"redact_terms": "acme"}, TypeError),
        ({"redact_terms": [""]}, ValueError),
        ({"redact_terms": [3]}, ValueError),
    ],
)
def test_invalid_options(kwargs, error):
    with pytest.raises(error):
        build_weekly_network_digest(WEEK, [], [], **kwargs)


def test_sanitize_text_rejects_non_str():
    with pytest.raises(TypeError):
        sanitize_text(None)
