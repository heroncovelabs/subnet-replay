import datetime
import decimal
from decimal import Decimal

import pytest

from subnet_replay.daily_factory_kpi_summary import (
    MixEntry,
    build_daily_factory_kpi_summary,
    render_daily_factory_kpi_summary,
)

DAY = "2026-01-15"


def _record(delivery_id, accepted=True, tier="Graded", repo="public repo", day=DAY, **extra):
    return {
        "delivery_id": delivery_id,
        "day": day,
        "accepted": accepted,
        "tier": tier,
        "repo": repo,
        **extra,
    }


SAMPLE = [
    _record("d1"),
    _record("d2", repo="private repo"),
    _record("d3", tier="Ungraded"),
    _record("d4", accepted=False, tier="Ungraded", repo="private repo"),
]


def test_counts_rate_and_mix():
    summary = build_daily_factory_kpi_summary(SAMPLE, DAY)

    assert summary.day == datetime.date(2026, 1, 15)
    assert (summary.accepted_deliveries, summary.total_deliveries) == (3, 4)
    assert summary.acceptance_rate == Decimal("0.75")
    assert [(e.label, e.accepted) for e in summary.tier_mix] == [("Graded", 2), ("Ungraded", 1)]
    assert [(e.label, e.accepted) for e in summary.repo_mix] == [
        ("public repo", 2),
        ("private repo", 1),
    ]


def test_rendered_text_is_exact_and_signed():
    text = render_daily_factory_kpi_summary(build_daily_factory_kpi_summary(SAMPLE, DAY))

    assert text == (
        "# Software Factory daily KPI summary: 2026-01-15\n"
        "\n"
        "- Accepted deliveries: 3 of 4\n"
        "- Acceptance rate: 75.00%\n"
        "\n"
        "## Tier mix (accepted deliveries)\n"
        "\n"
        "- Graded: 2 (66.67%)\n"
        "- Ungraded: 1 (33.33%)\n"
        "\n"
        "## Repo mix (accepted deliveries)\n"
        "\n"
        "- public repo: 2 (66.67%)\n"
        "- private repo: 1 (33.33%)\n"
        "\n"
        "— The Ormas team\n"
    )


def test_result_is_independent_of_order_and_decimal_context():
    expected = build_daily_factory_kpi_summary(SAMPLE, DAY)
    expected_text = render_daily_factory_kpi_summary(expected)

    with decimal.localcontext() as context:
        context.prec = 2
        context.rounding = decimal.ROUND_DOWN
        summary = build_daily_factory_kpi_summary(iter(SAMPLE[::-1]), datetime.date(2026, 1, 15))
        text = render_daily_factory_kpi_summary(summary)

    assert summary == expected
    assert text == expected_text


def test_only_the_requested_day_is_counted():
    records = [
        _record("d1"),
        _record("d1", accepted=False, day="2026-01-14"),
        _record("d2", day=datetime.date(2026, 1, 16)),
    ]

    summary = build_daily_factory_kpi_summary(records, DAY)

    assert (summary.accepted_deliveries, summary.total_deliveries) == (1, 1)


def test_empty_day_reports_not_available():
    summary = build_daily_factory_kpi_summary([], DAY)

    assert summary.total_deliveries == 0
    assert summary.acceptance_rate is None
    assert summary.tier_mix == (MixEntry("Graded", 0, None), MixEntry("Ungraded", 0, None))
    text = render_daily_factory_kpi_summary(summary)
    assert "- Acceptance rate: n/a\n" in text
    assert "- private repo: 0 (n/a)\n" in text


def test_nothing_accepted_has_zero_rate_and_no_shares():
    summary = build_daily_factory_kpi_summary([_record("d1", accepted=False)], DAY)

    assert summary.acceptance_rate == 0
    assert all(e.share is None for e in summary.tier_mix + summary.repo_mix)
    assert "- Acceptance rate: 0.00%\n" in render_daily_factory_kpi_summary(summary)


def test_percentages_round_half_up():
    records = [_record(f"d{i}", accepted=i == 0) for i in range(32)]

    text = render_daily_factory_kpi_summary(build_daily_factory_kpi_summary(records, DAY))

    assert "- Acceptance rate: 3.13%\n" in text


def test_free_form_input_never_reaches_the_text():
    records = [_record("secret-id-123", note="internal-note-456")]

    text = render_daily_factory_kpi_summary(build_daily_factory_kpi_summary(records, DAY))

    assert "secret-id-123" not in text
    assert "internal-note-456" not in text


@pytest.mark.parametrize(
    "field, value",
    [
        ("delivery_id", "  "),
        ("delivery_id", 7),
        ("day", None),
        ("day", "20260115"),
        ("day", "2026-02-30"),
        ("day", datetime.datetime(2026, 1, 15)),
        ("accepted", 1),
        ("tier", "graded"),
        ("tier", ["Graded"]),
        ("repo", "public"),
        ("repo", None),
    ],
)
def test_invalid_record_field_is_rejected(field, value):
    record = _record("d1")
    record[field] = value

    with pytest.raises(ValueError, match=f"record 0: {field}"):
        build_daily_factory_kpi_summary([record], DAY)


def test_error_messages_do_not_echo_values():
    with pytest.raises(ValueError) as error:
        build_daily_factory_kpi_summary([_record("d1", tier="private-value")], DAY)

    assert "private-value" not in str(error.value)


def test_duplicate_delivery_id_within_a_day_is_rejected():
    with pytest.raises(ValueError, match="record 1: duplicate delivery_id"):
        build_daily_factory_kpi_summary([_record("d1"), _record(" d1 ")], DAY)


@pytest.mark.parametrize("records", [None, "abc", {"delivery_id": "d1"}, 5, [None]])
def test_non_iterable_or_non_mapping_records_are_rejected(records):
    with pytest.raises(TypeError):
        build_daily_factory_kpi_summary(records, DAY)


@pytest.mark.parametrize(
    "day, error",
    [(None, TypeError), (datetime.datetime(2026, 1, 15), TypeError), ("today", ValueError)],
)
def test_invalid_report_day_is_rejected(day, error):
    with pytest.raises(error):
        build_daily_factory_kpi_summary([], day)
