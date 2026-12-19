from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay import TraceRecord
from subnet_replay.replay_summary_card import (
    MAX_STEPS,
    build_summary_card,
    render_card_markdown,
    render_card_terminal,
)


def steps():
    return [
        TraceRecord(18, "quote", "d" * 64, 200, 100.0, 0.01),
        {"operation": "submit", "subnet_uid": 1, "status_code": 503, "latency_ms": 35.5, "cost_usd": "0.02"},
        {"method": "poll", "netuid": 18, "latency_ms": 0, "error": "timeout"},
    ]


def ok_step(index, latency=1.0, **extra):
    return {"operation": f"op{index}", "subnet_uid": 7, "status_code": 200, "latency_ms": latency, **extra}


def card(items=None, request_id="req-1"):
    return build_summary_card(steps() if items is None else items, request_id=request_id)


def test_card_fields():
    c = card()
    assert c.request_id == "req-1"
    assert c.outcome == "FAILED"
    assert c.subnets == (1, 18)
    assert c.total_latency_ms == 135.5
    assert c.total_cost_usd == Decimal("0.03")
    assert c.slowest.index == 1
    assert [s.index for s in c.failures] == [2, 3]
    assert [s.error for s in c.steps] == [None, "HTTP 503", "timeout"]
    assert c.steps[2].status_code is None and c.steps[2].cost_usd == Decimal(0)


def test_terminal_render_is_exact():
    assert render_card_terminal(card()) == (
        "Request req-1: [FAILED] 2 of 3 steps failed.\n"
        "Subnets: 1, 18\n"
        "Total latency: 135.50 ms\n"
        "Total cost: 0.03 USD\n"
        "Slowest step: #1 quote on subnet 18 (100.00 ms)\n"
        "First error: #2 submit on subnet 1: HTTP 503\n"
        "\n"
        "#  Subnet  Operation  Status    Latency  Cost (USD)  Error\n"
        "-  ------  ---------  ------  ---------  ----------  --------\n"
        "1      18  quote         200  100.00 ms        0.01  -\n"
        "2       1  submit        503   35.50 ms        0.02  HTTP 503\n"
        "3      18  poll          n/a    0.00 ms           0  timeout\n"
    )


def test_markdown_render_is_exact_and_truncates():
    assert render_card_markdown(card(), max_steps=2) == (
        "### Request `req-1`: FAILED\n"
        "\n"
        "2 of 3 steps failed.\n"
        "\n"
        "- **Subnets:** 1, 18\n"
        "- **Total latency:** 135.50 ms\n"
        "- **Total cost:** 0.03 USD\n"
        "- **Slowest step:** #1 quote on subnet 18 (100.00 ms)\n"
        "- **First error:** #2 submit on subnet 1: HTTP 503\n"
        "\n"
        "| # | Subnet | Operation | Status | Latency | Cost (USD) | Error |\n"
        "|---:|---:|---|---:|---:|---:|---|\n"
        "| 1 | 18 | quote | 200 | 100.00 ms | 0.01 | - |\n"
        "| 2 | 1 | submit | 503 | 35.50 ms | 0.02 | HTTP 503 |\n"
        "\n"
        "_... 1 more step not shown_\n"
    )


def test_rendering_is_deterministic():
    assert render_card_terminal(card()) == render_card_terminal(card())
    assert render_card_markdown(card()) == render_card_markdown(card())


def test_all_ok_has_no_error_line():
    c = card([ok_step(1, 5), ok_step(2, 5)])
    out = render_card_terminal(c)
    assert c.outcome == "OK"
    assert out.startswith("Request req-1: [OK] All 2 steps succeeded.\n")
    assert "First error" not in out
    assert "Slowest step: #1 op1 on subnet 7 (5.00 ms)\n" in out  # tie goes to the earliest
    assert "All 1 step succeeded." in render_card_terminal(card([ok_step(1)]))


def test_empty_request():
    c = card([])
    assert c.outcome == "EMPTY" and c.slowest is None
    assert render_card_terminal(c) == (
        "Request req-1: [EMPTY] No steps were recorded.\n"
        "Subnets: none\n"
        "Total latency: 0.00 ms\n"
        "Total cost: 0 USD\n"
    )
    assert render_card_markdown(c).endswith("- **Total cost:** 0 USD\n")


def test_step_table_is_capped_for_single_screen():
    c = card([ok_step(i) for i in range(1, MAX_STEPS + 4)])
    out = render_card_terminal(c)
    assert f"\n{MAX_STEPS:>2}  " in out and f"\n{MAX_STEPS + 1}  " not in out
    assert out.endswith("... 3 more steps not shown\n")
    assert "not shown" not in render_card_terminal(c, max_steps=MAX_STEPS + 3)
    zero = render_card_terminal(c, max_steps=0)
    assert zero.endswith("-----\n... 13 more steps not shown\n")


def test_error_reasons():
    c = card(
        [
            ok_step(1, error=True),
            ok_step(2, error="  "),
            ok_step(3, error="", status_code=404),
            ok_step(4, error="  boom  "),
        ]
    )
    assert [s.error for s in c.steps] == ["error", "error", "HTTP 404", "boom"]


def test_objects_and_exact_cost_sum():
    items = [SimpleNamespace(operation="a", subnet_uid=1, latency_ms=1, cost_usd=0.1)] * 3
    assert card(items).total_cost_usd == Decimal("0.3")
    big = [ok_step(1, cost_usd="1e30"), ok_step(2, cost_usd="0.000001")]
    assert card(big).total_cost_usd == Decimal("1000000000000000000000000000000.000001")


def test_untrusted_text_is_sanitized_and_clipped():
    c = card([ok_step(1, operation="a|b\x1b[31m" + "x" * 60, error="bad|pipe")], request_id="r`\n1")
    term = render_card_terminal(c)
    assert "\x1b" not in term and "\n1" not in term.splitlines()[0]
    assert "a|b?[31m" + "x" * 29 + "..." in term
    md = render_card_markdown(c)
    assert md.startswith("### Request `r'?1`: FAILED\n")
    assert "bad\\|pipe" in md and "a\\|b" in md


@pytest.mark.parametrize(
    ("items", "exc", "match"),
    [
        ("abc", TypeError, "steps must be"),
        ({"a": 1}, TypeError, "steps must be"),
        (None, TypeError, "steps must be"),
        ([{"subnet_uid": 1, "latency_ms": 1}], ValueError, "missing required field 'operation'"),
        ([{"operation": "x", "latency_ms": 1}], ValueError, "'subnet_uid'"),
        ([{"operation": "x", "subnet_uid": 1}], ValueError, "'latency_ms'"),
        ([{"operation": " ", "subnet_uid": 1, "latency_ms": 1}], ValueError, "operation"),
        ([{"operation": "x", "subnet_uid": True, "latency_ms": 1}], TypeError, "subnet_uid"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": "1"}], TypeError, "latency_ms"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": -1}], ValueError, "latency_ms"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": float("nan")}], ValueError, "latency_ms"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": 1, "status_code": "200"}], TypeError, "status_code"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": 1, "cost_usd": None}], TypeError, "cost_usd"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": 1, "cost_usd": "abc"}], ValueError, "cost_usd"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": 1, "cost_usd": "-1"}], ValueError, "cost_usd"),
        ([{"operation": "x", "subnet_uid": 1, "latency_ms": 1, "cost_usd": "Infinity"}], ValueError, "cost_usd"),
    ],
)
def test_invalid_steps_raise(items, exc, match):
    with pytest.raises(exc, match=match):
        build_summary_card(items, request_id="r")


@pytest.mark.parametrize("request_id", ["", "   ", None, 5])
def test_invalid_request_id(request_id):
    with pytest.raises(ValueError, match="request_id"):
        build_summary_card([], request_id=request_id)


@pytest.mark.parametrize("render", [render_card_terminal, render_card_markdown])
@pytest.mark.parametrize("max_steps", [-1, True, 1.5])
def test_invalid_max_steps(render, max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        render(card(), max_steps=max_steps)
