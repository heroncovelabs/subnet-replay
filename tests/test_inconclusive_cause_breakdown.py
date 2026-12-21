from types import SimpleNamespace

import pytest

from subnet_replay.inconclusive_cause_breakdown import (
    CAUSES,
    render_markdown,
    summarizeInconclusiveCauses,
)


def _r(cause, window=0, verdict="inconclusive"):
    return {"verdict": verdict, "cause": cause, "window": window}


def test_empty_gives_all_causes_zero():
    b = summarizeInconclusiveCauses([])
    assert b.total == 0
    assert [c.cause for c in b.causes] == list(CAUSES)
    assert all(c.count == 0 and c.share == 0.0 for c in b.causes)
    assert b.alerts == ()


def test_counts_order_and_ignores_other_verdicts():
    recs = [_r("platform"), _r("platform"), _r("artifact"), _r("verifier", verdict="Graded")]
    b = summarizeInconclusiveCauses(recs)
    assert b.total == 3
    assert [(c.cause, c.count) for c in b.causes] == [
        ("platform", 2), ("artifact", 1), ("verifier", 0)]
    assert b.causes[0].share == pytest.approx(2 / 3)


def test_ignored_verdict_needs_no_cause():
    b = summarizeInconclusiveCauses([{"verdict": "pass", "window": 1}])
    assert b.total == 0


def test_object_records_and_case_insensitive():
    rec = SimpleNamespace(verdict=" INCONCLUSIVE ", cause="Verifier", window=2)
    assert summarizeInconclusiveCauses([rec]).causes[0].cause == "verifier"


def test_trend_alert_on_rise():
    recs = [_r("artifact", 1), _r("platform", 1), _r("platform", 2), _r("platform", 2),
            _r("artifact", 0)]
    b = summarizeInconclusiveCauses(recs)
    assert len(b.alerts) == 1
    a = b.alerts[0]
    assert (a.cause, a.previous_window, a.latest_window) == ("platform", 1, 2)
    assert a.rise == pytest.approx(0.5)


def test_no_alert_single_window_or_small_rise():
    assert summarizeInconclusiveCauses([_r("artifact", 3)]).alerts == ()
    recs = [_r("artifact", 0), _r("platform", 0), _r("artifact", 1), _r("platform", 1)]
    assert summarizeInconclusiveCauses(recs).alerts == ()


def test_threshold_boundary_and_sorting():
    recs = [_r("artifact", 0)] * 4 + [_r("verifier", 1), _r("platform", 1), _r("artifact", 1),
                                      _r("artifact", 1), _r("artifact", 1)]
    b = summarizeInconclusiveCauses(recs, min_share_rise=0.2)
    assert [a.cause for a in b.alerts] == ["platform", "verifier"]


def test_input_order_independent():
    recs = [_r("artifact", 0), _r("platform", 1), _r("verifier", 1)]
    assert summarizeInconclusiveCauses(recs) == summarizeInconclusiveCauses(recs[::-1])


@pytest.mark.parametrize("bad", [None, "x", b"x", {"a": 1}])
def test_bad_container(bad):
    with pytest.raises(TypeError):
        summarizeInconclusiveCauses(bad)


@pytest.mark.parametrize(
    "rec",
    [
        {"cause": "artifact", "window": 0},
        {"verdict": "", "cause": "artifact", "window": 0},
        {"verdict": "inconclusive", "window": 0},
        {"verdict": "inconclusive", "cause": "other", "window": 0},
        {"verdict": "inconclusive", "cause": "artifact", "window": -1},
        {"verdict": "inconclusive", "cause": "artifact", "window": True},
        {"verdict": "inconclusive", "cause": "artifact", "window": 1.5},
        {"verdict": "inconclusive", "cause": 3, "window": 0},
    ],
)
def test_bad_record(rec):
    with pytest.raises(ValueError):
        summarizeInconclusiveCauses([rec])


def test_none_record_and_bad_threshold():
    with pytest.raises(TypeError):
        summarizeInconclusiveCauses([None])
    for t in (0, -1, 1.5, float("nan"), True, "a"):
        with pytest.raises(ValueError):
            summarizeInconclusiveCauses([], min_share_rise=t)


def test_markdown_deterministic():
    recs = [_r("artifact", 0), _r("platform", 1)]
    text = render_markdown(summarizeInconclusiveCauses(recs))
    assert text == render_markdown(summarizeInconclusiveCauses(recs))
    assert "| artifact | 1 | 50.0% |" in text
    assert "## Trend alerts" in text
    assert text.rstrip().endswith("The Ormas team")
    assert "No trend alerts." in render_markdown(summarizeInconclusiveCauses([]))
