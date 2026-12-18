import decimal
from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay.terminal_view import TOP_REGRESSIONS, format_replay_terminal


def run(p50=10, p95=40.0, cost="0.10"):
    return {"p50_ms": p50, "p95_ms": p95, "cost_usd": cost}


def case(name, baseline_ms, candidate_ms):
    return {"name": name, "baseline_ms": baseline_ms, "candidate_ms": candidate_ms}


def suite(**overrides):
    result = {
        "name": "smoke",
        "passed": False,
        "baseline": run(),
        "candidate": run(p50=12.5, p95=30, cost=0.3),
        "cases": [case("a", 1, 3), case("bb", 5, 4), case("c", 0, 2)],
    }
    result.update(overrides)
    return result


def test_full_render_is_exact():
    assert format_replay_terminal(suite()) == (
        "Replay suite: smoke\n"
        "Gate: [FAIL]\n"
        "\n"
        "Metric       Baseline  Candidate                Delta\n"
        "-----------  --------  ---------  -------------------\n"
        "p50 latency  10.00 ms   12.50 ms   +2.50 ms (+25.00%)\n"
        "p95 latency  40.00 ms   30.00 ms  -10.00 ms (-25.00%)\n"
        "cost (USD)       0.10        0.3                +0.20\n"
        "\n"
        "Top regressions (2 of 2):\n"
        "Case  Baseline  Candidate                Delta\n"
        "----  --------  ---------  -------------------\n"
        "a      1.00 ms    3.00 ms  +2.00 ms (+200.00%)\n"
        "c      0.00 ms    2.00 ms             +2.00 ms\n"
    )


def test_output_is_deterministic():
    assert format_replay_terminal(suite()) == format_replay_terminal(suite())


def test_pass_badge_and_no_regressions():
    out = format_replay_terminal(suite(passed=True, cases=[case("x", 5, 5), case("y", 5, 1)]))
    assert "Gate: [PASS]\n" in out
    assert out.endswith("\nTop regressions: none\n")


def test_missing_cases_and_name_are_optional():
    out = format_replay_terminal({"passed": True, "baseline": run(), "candidate": run()})
    assert out.startswith("Replay suite\nGate: [PASS]\n")
    assert "Top regressions: none" in out


def test_accepts_objects():
    result = SimpleNamespace(
        name="obj",
        passed=True,
        baseline=SimpleNamespace(**run()),
        candidate=SimpleNamespace(**run()),
        cases=[SimpleNamespace(**case("slow", 1, 2))],
    )
    out = format_replay_terminal(result)
    assert "Replay suite: obj" in out
    assert "slow" in out


def test_cost_delta_is_exact_decimal():
    out = format_replay_terminal(
        suite(baseline=run(cost=0.1), candidate=run(cost=Decimal("0.30000000000000000000000000001")))
    )
    assert "+0.20000000000000000000000000001" in out


def test_cost_delta_ignores_global_decimal_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        out = format_replay_terminal(suite(baseline=run(cost="1.0001"), candidate=run(cost="2.0003")))
    assert "+1.0002" in out


def test_cost_delta_negative_and_zero():
    out = format_replay_terminal(suite(baseline=run(cost="0.50"), candidate=run(cost="0.25")))
    assert out.splitlines()[7].endswith("-0.25")
    out = format_replay_terminal(suite(baseline=run(cost="0.50"), candidate=run(cost="0.5")))
    assert out.splitlines()[7].endswith("  0.00")


def test_large_cost_uses_plain_notation():
    out = format_replay_terminal(suite(baseline=run(cost=Decimal("0")), candidate=run(cost=Decimal("1E+3"))))
    assert "+1000" in out and "E" not in out


def test_unknown_latency_renders_na():
    out = format_replay_terminal(suite(baseline=run(p50=None), candidate=run(p95=None)))
    lines = out.splitlines()
    assert lines[5].split() == ["p50", "latency", "n/a", "10.00", "ms", "n/a"]
    assert lines[6].split() == ["p95", "latency", "40.00", "ms", "n/a", "n/a"]


def test_zero_baseline_latency_omits_percentage():
    out = format_replay_terminal(suite(baseline=run(p50=0), candidate=run(p50=3)))
    assert out.splitlines()[5].endswith("+3.00 ms")


def test_regressions_sorted_and_truncated():
    cases = [case(f"c{i}", 0, i) for i in range(1, 8)] + [case("a", 10, 17)]
    out = format_replay_terminal(suite(cases=cases))
    assert f"Top regressions ({TOP_REGRESSIONS} of 8):" in out
    names = [line.split()[0] for line in out.splitlines()[-TOP_REGRESSIONS:]]
    assert names == ["a", "c7", "c6", "c5", "c4"]


def test_custom_top_n():
    out = format_replay_terminal(suite(), top_n=1)
    assert "Top regressions (1 of 2):" in out
    assert out.splitlines()[-1].startswith("a ")
    out = format_replay_terminal(suite(), top_n=0)
    assert out.endswith("Top regressions (0 of 2):\n")


def test_case_with_unknown_latency_is_not_a_regression():
    out = format_replay_terminal(suite(cases=[case("x", None, 5), case("y", 1, None)]))
    assert "Top regressions: none" in out


def test_control_characters_are_sanitized():
    out = format_replay_terminal(suite(name="evil\x1b[31m", cases=[case("line\nbreak", 1, 2)]))
    assert "\x1b" not in out
    assert "Replay suite: evil?[31m" in out
    assert "line?break" in out


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"passed": "yes"}, TypeError),
        ({"name": 3}, TypeError),
        ({"baseline": {"p50_ms": 1, "p95_ms": 2}}, ValueError),
        ({"candidate": run(p50=-1)}, ValueError),
        ({"candidate": run(p95=float("nan"))}, ValueError),
        ({"candidate": run(p95=True)}, TypeError),
        ({"candidate": run(cost="abc")}, ValueError),
        ({"candidate": run(cost="-1")}, ValueError),
        ({"candidate": run(cost=None)}, TypeError),
        ({"cases": "abc"}, TypeError),
        ({"cases": [{"name": "", "baseline_ms": 1, "candidate_ms": 2}]}, ValueError),
        ({"cases": [{"name": "x", "baseline_ms": 1}]}, ValueError),
    ],
)
def test_invalid_input_raises(overrides, error):
    with pytest.raises(error):
        format_replay_terminal(suite(**overrides))


def test_missing_passed_raises():
    result = suite()
    del result["passed"]
    with pytest.raises(ValueError, match="passed"):
        format_replay_terminal(result)


@pytest.mark.parametrize("top_n", [-1, True, 1.5])
def test_invalid_top_n(top_n):
    with pytest.raises(ValueError):
        format_replay_terminal(suite(), top_n=top_n)
