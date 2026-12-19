import dataclasses
import math
import random
from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.miner_reliability_window_scorer import (
    ACCEPTED,
    DEFAULT_MIN_SAMPLES,
    NEUTRAL_PRIOR,
    OUTCOME_KINDS,
    REJECTED,
    TIMED_OUT,
    TIMEOUT_PENALTY,
    DeliveryOutcome,
    MinerReliabilityScore,
    score_miner_reliability,
)

AS_OF = 1_700_000_000.0
HOUR = 3600.0
SECRET = "sk-" + "secret" * 4


@dataclasses.dataclass
class Sample:
    miner: str
    timestamp: float
    outcome: str


def out(miner, offset, outcome=ACCEPTED, **extra):
    """A mapping outcome ``offset`` seconds away from ``AS_OF``."""
    return {"miner": miner, "timestamp": AS_OF + offset, "outcome": outcome, **extra}


def score(outcomes, **kwargs):
    kwargs.setdefault("as_of", AS_OF)
    kwargs.setdefault("half_life_s", HOUR)
    return score_miner_reliability(outcomes, **kwargs)


def _shrunk(raw_score, count, min_samples):
    """Pseudo-count shrinkage used by the minimum-sample guard."""
    return (count * raw_score + min_samples * NEUTRAL_PRIOR) / (count + min_samples)


# --- DeliveryOutcome -------------------------------------------------------


def test_delivery_outcome_normalizes_fields():
    outcome = DeliveryOutcome("miner-a", AS_OF - 10, "  ACCEPTED ")
    assert outcome.miner == "miner-a"
    assert outcome.timestamp == AS_OF - 10
    assert outcome.outcome == ACCEPTED
    assert outcome.accepted and not outcome.rejected and not outcome.timed_out


def test_delivery_outcome_is_frozen_and_hashable():
    first = DeliveryOutcome("miner-a", AS_OF, ACCEPTED)
    second = DeliveryOutcome("miner-a", AS_OF, "accepted")
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.outcome = REJECTED  # type: ignore[misc]


def test_delivery_outcome_defaults_to_accepted():
    assert DeliveryOutcome("m", AS_OF).outcome == ACCEPTED


def test_delivery_outcome_uses_utc_for_naive_datetimes():
    naive = datetime(2023, 11, 14, 22, 13, 20)
    aware = datetime(2023, 11, 14, 23, 13, 20, tzinfo=timezone(timedelta(hours=1)))
    assert DeliveryOutcome("m", naive).timestamp == AS_OF
    assert DeliveryOutcome("m", aware).timestamp == AS_OF


@pytest.mark.parametrize("outcome", OUTCOME_KINDS)
def test_delivery_outcome_accepts_every_kind(outcome):
    delivery = DeliveryOutcome("m", AS_OF, outcome)
    assert delivery.outcome == outcome
    assert delivery.rejected is (outcome == REJECTED)
    assert delivery.timed_out is (outcome == TIMED_OUT)


@pytest.mark.parametrize("miner", ["", "   ", None, 7, b"miner"])
def test_delivery_outcome_rejects_bad_miner(miner):
    with pytest.raises(ValueError):
        DeliveryOutcome(miner, AS_OF, ACCEPTED)


@pytest.mark.parametrize("kind", ["ok", "reject", "timeout", "timed-out", None, 1, True])
def test_delivery_outcome_rejects_unknown_kind(kind):
    with pytest.raises(ValueError):
        DeliveryOutcome("m", AS_OF, kind)


@pytest.mark.parametrize("timestamp", [-1, math.nan, math.inf, -math.inf, True, "now"])
def test_delivery_outcome_rejects_bad_timestamp(timestamp):
    with pytest.raises(ValueError):
        DeliveryOutcome("m", timestamp, ACCEPTED)


# --- happy paths -----------------------------------------------------------


def test_empty_outcomes_yield_empty_mapping():
    assert score([]) == {}
    assert score_miner_reliability(iter(()), as_of=AS_OF, half_life_s=HOUR) == {}


def test_single_fresh_accepted_outcome():
    scores = score([out("miner-a", 0, ACCEPTED)], min_samples=1)
    assert list(scores) == ["miner-a"]
    result = scores["miner-a"]
    assert isinstance(result, MinerReliabilityScore)
    assert result.miner == "miner-a"
    assert result.score == pytest.approx(1.0)
    assert result.acceptance_rate == pytest.approx(1.0)
    assert (result.rejected_rate, result.timeout_rate, result.penalty_mass) == (0.0, 0.0, 0.0)
    assert result.sample_weight == 1.0
    assert result.sufficient_samples is True
    assert result.reliable is True
    assert result.counts == {ACCEPTED: 1, REJECTED: 0, TIMED_OUT: 0}
    assert (result.accepted_count, result.rejected_count, result.timeout_count) == (1, 0, 0)
    assert result.outcome_count == 1
    assert result.first_outcome_at == AS_OF
    assert result.last_outcome_at == AS_OF


def test_raw_counts_are_unweighted_while_rates_are_decayed():
    outcomes = [
        out("miner-a", 0, ACCEPTED),
        out("miner-a", -1, REJECTED),
        out("miner-a", -2, ACCEPTED),
        out("miner-a", -3, TIMED_OUT),
    ]
    result = score(outcomes)["miner-a"]
    assert (result.accepted_count, result.rejected_count, result.timeout_count) == (2, 1, 1)
    assert result.outcome_count == 4
    weights = [0.5 ** (i / HOUR) for i in range(4)]
    total = math.fsum(weights)
    assert result.sample_weight == pytest.approx(total)
    assert result.acceptance_rate == pytest.approx((weights[0] + weights[2]) / total)
    assert result.rejected_rate == pytest.approx(weights[1] / total)
    assert result.timeout_rate == pytest.approx(weights[3] / total)
    assert result.penalty_mass == pytest.approx(result.rejected_rate + TIMEOUT_PENALTY * result.timeout_rate)
    assert result.score == pytest.approx(1.0 - result.penalty_mass)
    assert result.score == pytest.approx(
        result.acceptance_rate + (1.0 - TIMEOUT_PENALTY) * result.timeout_rate
    )
    assert result.sufficient_samples is True
    assert result.reliable is True


def test_timeout_scores_between_accept_and_reject():
    scores = score(
        [
            out("a", 0, ACCEPTED),
            out("a", -1, ACCEPTED),
            out("a", -2, ACCEPTED),
            out("r", 0, REJECTED),
            out("r", -1, REJECTED),
            out("r", -2, REJECTED),
            out("t", 0, TIMED_OUT),
            out("t", -1, TIMED_OUT),
            out("t", -2, TIMED_OUT),
        ],
        min_samples=1,
    )
    assert scores["a"].score == pytest.approx(1.0)
    assert scores["r"].score == pytest.approx(0.0)
    assert scores["t"].score == pytest.approx(1.0 - TIMEOUT_PENALTY)
    assert scores["a"].score > scores["t"].score > scores["r"].score


def test_repeated_timeouts_accumulate_penalty_up_to_a_full_rejection():
    outcomes = [out("t", -i, TIMED_OUT) for i in range(4)]
    lenient = score(outcomes, min_samples=1, timeout_penalty=0.25)["t"]
    assert lenient.timeout_rate == pytest.approx(1.0)
    assert lenient.penalty_mass == pytest.approx(0.25)
    assert lenient.score == pytest.approx(0.75)
    strict = score(outcomes, min_samples=1, timeout_penalty=1.0)["t"]
    assert strict.score == pytest.approx(0.0)


def test_mixed_timeouts_and_rejections_follow_penalty_formula():
    outcomes = [out("m", 0, ACCEPTED), out("m", -1, REJECTED), out("m", -2, TIMED_OUT)] * 2
    result = score(outcomes, min_samples=1)["m"]
    expected_mass = result.rejected_rate + TIMEOUT_PENALTY * result.timeout_rate
    assert result.penalty_mass == pytest.approx(expected_mass)
    assert result.score == pytest.approx(1.0 - expected_mass)
    assert result.score == pytest.approx(
        result.acceptance_rate + (1.0 - TIMEOUT_PENALTY) * result.timeout_rate
    )


def test_half_life_halves_weight_exactly():
    outcomes = [out("m", 0, ACCEPTED), out("m", -HOUR, REJECTED)]
    result = score(outcomes)["m"]
    # The fresh accepted outcome weighs 1.0, the one-half-life-old rejection 0.5.
    assert result.sample_weight == pytest.approx(1.5)
    assert result.acceptance_rate == pytest.approx(1.0 / 1.5)
    assert result.rejected_rate == pytest.approx(0.5 / 1.5)


def test_two_half_lives_scale_weight_by_one_quarter():
    outcomes = [out("m", 0, ACCEPTED), out("m", -2 * HOUR, REJECTED)]
    result = score(outcomes)["m"]
    assert result.sample_weight == pytest.approx(1.25)
    assert result.rejected_rate == pytest.approx(0.25 / 1.25)


def test_half_life_s_is_respected_in_weight_math():
    outcomes = [out("m", 0, ACCEPTED), out("m", -60, REJECTED)]
    result = score(outcomes, half_life_s=60.0)["m"]
    assert result.sample_weight == pytest.approx(1.0 + 0.5)
    assert result.rejected_rate == pytest.approx(0.5 / 1.5)


def test_fresh_evidence_outranks_old_evidence():
    old_bad = score([out("m", -10 * HOUR, REJECTED), out("m", 0, ACCEPTED)], min_samples=1)["m"]
    old_good = score([out("m", -10 * HOUR, ACCEPTED), out("m", 0, REJECTED)], min_samples=1)["m"]
    assert old_bad.score > 0.99
    assert old_good.score < 0.01
    assert old_bad.score > old_good.score


def test_window_s_drops_outcomes_older_than_the_window():
    outcomes = [
        out("m", -1000, REJECTED),
        out("m", -500, ACCEPTED),
    ]
    result = score(outcomes, window_s=800, min_samples=2)["m"]
    assert result.outcome_count == 1
    assert result.accepted_count == 1
    assert result.rejected_count == 0
    assert result.sample_weight == pytest.approx(0.5 ** (500 / HOUR))
    assert result.sufficient_samples is False


def test_window_s_zero_keeps_only_outcomes_at_as_of():
    outcomes = [out("m", -1, REJECTED), out("m", 0, ACCEPTED)]
    result = score(outcomes, window_s=0, min_samples=1)["m"]
    assert result.outcome_count == 1
    assert result.accepted_count == 1
    assert result.first_outcome_at == AS_OF and result.last_outcome_at == AS_OF


def test_window_boundary_is_inclusive():
    outcomes = [out("m", -HOUR, ACCEPTED), out("m", 0, REJECTED)]
    result = score(outcomes, window_s=HOUR, min_samples=2)["m"]
    assert result.outcome_count == 2
    assert result.sufficient_samples is True


def test_miner_with_only_old_outcomes_scores_neutral_prior():
    scores = score([out("m", -10 * HOUR, REJECTED)], window_s=HOUR)
    assert list(scores) == ["m"]
    result = scores["m"]
    assert result.score == pytest.approx(NEUTRAL_PRIOR)
    assert result.outcome_count == 0
    assert result.acceptance_rate == 0.0
    assert result.sufficient_samples is False
    assert result.reliable is False
    assert result.first_outcome_at is None and result.last_outcome_at is None
    assert result.sample_weight == 0.0


def test_minimum_sample_guard_shrinks_thin_evidence_toward_prior():
    result = score([out("m", 0, ACCEPTED)], min_samples=3)["m"]
    assert result.acceptance_rate == pytest.approx(1.0)
    expected = _shrunk(1.0, 1, 3)
    assert result.score == pytest.approx(expected)
    assert result.sufficient_samples is False
    assert result.reliable is False


def test_guard_threshold_blocks_reported_score_only_below_min_samples():
    outcomes = [out("m", 0, ACCEPTED), out("m", -1, REJECTED)]
    thin = score(outcomes, min_samples=3)["m"]
    ready = score(outcomes, min_samples=2)["m"]
    raw = ready.score
    assert ready.sufficient_samples is True
    assert thin.sufficient_samples is False
    assert thin.score == pytest.approx(_shrunk(raw, 2, 3))
    assert thin.score != pytest.approx(raw)


def test_minimum_sample_guard_shrinks_toward_the_prior():
    outcomes = [out("m", 0, ACCEPTED), out("m", -1, REJECTED)]
    thin = score(outcomes, min_samples=3)["m"]
    raw = 1.0 - thin.penalty_mass
    assert thin.score == pytest.approx((2 * raw + 3 * NEUTRAL_PRIOR) / 5)
    # Shrinking keeps a thin mixed record closer to neutral than the raw score.
    assert abs(thin.score - NEUTRAL_PRIOR) < abs(raw - NEUTRAL_PRIOR)


def test_minimum_sample_guard_does_not_shrink_reliable_scores():
    outcomes = [out("m", 0, ACCEPTED)] * 3 + [out("m", -1, REJECTED)]
    result = score(outcomes, min_samples=3)["m"]
    assert result.sufficient_samples is True
    assert result.score == pytest.approx(1.0 - result.penalty_mass)


def test_exact_minimum_sample_count_is_sufficient():
    result = score([out("m", 0, ACCEPTED)] * 2, min_samples=2)["m"]
    assert result.sufficient_samples is True
    assert result.reliable is True
    assert result.score == pytest.approx(1.0)


def test_default_min_samples_requires_three_outcomes():
    assert DEFAULT_MIN_SAMPLES == 3
    two = score([out("m", 0, ACCEPTED)] * 2)["m"]
    three = score([out("m", 0, ACCEPTED)] * 3)["m"]
    assert two.sufficient_samples is False
    assert three.sufficient_samples is True
    assert three.score == pytest.approx(1.0)


def test_min_samples_zero_disables_the_guard():
    outcomes = [out("m", 0, TIMED_OUT)] * 3
    result = score(outcomes, min_samples=0)["m"]
    assert result.sufficient_samples is True
    assert result.reliable is True
    assert result.score == pytest.approx(1.0 - TIMEOUT_PENALTY)


def test_min_samples_zero_with_only_old_outcomes_stays_neutral():
    result = score([out("m", -10 * HOUR, TIMED_OUT)], window_s=HOUR, min_samples=0)["m"]
    assert result.outcome_count == 0
    assert result.score == pytest.approx(NEUTRAL_PRIOR)
    assert result.sufficient_samples is True


def test_guard_uses_raw_window_count_not_decayed_weight():
    outcomes = [out("m", -25 * HOUR, ACCEPTED), out("m", -20 * HOUR, ACCEPTED)]
    result = score(outcomes, min_samples=2)["m"]
    assert result.sample_weight == pytest.approx(0.5 ** 25 + 0.5 ** 20)
    assert result.sufficient_samples is True
    assert result.score == pytest.approx(1.0)


def test_timeout_penalty_is_tunable():
    outcomes = [out("m", 0, TIMED_OUT)] * 2
    strict = score(outcomes, min_samples=2, timeout_penalty=1.0)["m"]
    lenient = score(outcomes, min_samples=2, timeout_penalty=0.0)["m"]
    assert strict.score == pytest.approx(0.0)
    assert lenient.score == pytest.approx(1.0)
    assert strict.penalty_mass == pytest.approx(1.0)
    assert lenient.penalty_mass == pytest.approx(0.0)
    assert strict.timeout_rate == pytest.approx(lenient.timeout_rate)


def test_default_timeout_penalty_matches_constant():
    result = score([out("m", 0, TIMED_OUT)] * 2, min_samples=1)["m"]
    assert result.score == pytest.approx(1.0 - TIMEOUT_PENALTY)
    assert TIMEOUT_PENALTY == 0.5


def test_all_decayed_weights_underflow_is_still_well_formed():
    # A half-life of 1e-3 s against a 1e9 s age underflows 0.5 ** exponent to 0.0.
    result = score([out("m", -1e9, ACCEPTED)], min_samples=1, half_life_s=1e-3)["m"]
    assert result.sample_weight == 0.0
    assert result.acceptance_rate == 0.0
    assert result.outcome_count == 1
    assert result.rejected_count == 0
    assert result.timeout_rate == 0.0
    assert result.first_outcome_at == result.last_outcome_at == AS_OF - 1e9


def test_rates_stay_within_unit_interval():
    result = score(
        [out("m", -1, ACCEPTED), out("m", 0, REJECTED), out("m", -2, TIMED_OUT)],
        min_samples=1,
    )["m"]
    assert 0.0 <= result.score <= 1.0
    assert all(0.0 <= value <= 1.0 for value in (result.acceptance_rate, result.rejected_rate, result.timeout_rate))
    assert result.acceptance_rate + result.rejected_rate + result.timeout_rate == pytest.approx(1.0)


def test_rejects_timestamps_after_as_of():
    with pytest.raises(ValueError, match="after as_of"):
        score([out("m", 1, ACCEPTED)])
    with pytest.raises(ValueError, match="after as_of"):
        score([out("m", 0, ACCEPTED), out("m", 0.001, REJECTED)])


# --- input forms and determinism -------------------------------------------


def test_accepts_dataclass_outcomes_and_dicts_interchangeably():
    samples = [
        DeliveryOutcome("m", AS_OF - 60, ACCEPTED),
        Sample("m", AS_OF - 30, REJECTED),
        {"miner": "m", "timestamp": AS_OF - 10, "outcome": "timed_out"},
    ]
    direct = score(samples)["m"]
    as_dicts = score(
        [
            {"miner": "m", "timestamp": AS_OF - 60, "outcome": "accepted"},
            {"miner": "m", "timestamp": AS_OF - 30, "outcome": "rejected"},
            {"miner": "m", "timestamp": AS_OF - 10, "outcome": "timed_out"},
        ]
    )["m"]
    assert direct == as_dicts


def test_accepts_int_and_datetime_timestamps():
    moment = datetime.fromtimestamp(AS_OF - 60, tz=timezone.utc)
    outcomes = [
        {"miner": "m", "timestamp": int(AS_OF), "outcome": ACCEPTED},
        {"miner": "m", "timestamp": moment, "outcome": ACCEPTED},
    ]
    result = score(outcomes, min_samples=2)["m"]
    assert result.outcome_count == 2
    assert result.first_outcome_at == AS_OF - 60


def test_as_of_datetime_matches_epoch_seconds():
    moment = datetime.fromtimestamp(AS_OF, tz=timezone.utc)
    outcomes = [out("m", -10, ACCEPTED)]
    assert score_miner_reliability(outcomes, as_of=moment, half_life_s=HOUR) == score(outcomes)


def test_output_is_independent_of_input_order():
    rng = random.Random(2024)
    outcomes = [
        Sample(
            rng.choice(["miner-a", "miner-b", "miner-c", "miner-d"]),
            AS_OF - rng.uniform(0, 5 * HOUR),
            rng.choice(OUTCOME_KINDS + (" Accepted ", "TIMED_OUT")),
        )
        for _ in range(500)
    ]
    expected = score(outcomes, window_s=4 * HOUR, min_samples=3)
    shuffled = list(outcomes)
    rng.shuffle(shuffled)
    assert score(shuffled, window_s=4 * HOUR, min_samples=3) == expected


def test_miners_are_sorted_and_independent():
    outcomes = [
        out("zeta", 0, ACCEPTED),
        out("alpha", 0, REJECTED),
        out("zeta", -1, ACCEPTED),
        out("alpha", -1, REJECTED),
    ]
    scores = score(outcomes, min_samples=2)
    assert list(scores) == ["alpha", "zeta"]
    assert scores["alpha"].score == pytest.approx(0.0)
    assert scores["zeta"].score == pytest.approx(1.0)


def test_miner_order_does_not_affect_values():
    outcomes = [out("b", -i, ACCEPTED) for i in range(3)] + [out("a", -i, REJECTED) for i in range(3)]
    forward = score(outcomes, min_samples=1)
    backward = score(list(reversed(outcomes)), min_samples=1)
    assert forward == backward


def test_unexpected_fields_are_ignored():
    outcomes = [out("m", 0, ACCEPTED, hotkey=SECRET, payload={"token": SECRET})]
    result = score(outcomes)["m"]
    assert result == score([out("m", 0, ACCEPTED)])["m"]
    assert SECRET not in repr(result)
    assert set(result.__dataclass_fields__) == {
        "miner",
        "score",
        "acceptance_rate",
        "rejected_rate",
        "timeout_rate",
        "penalty_mass",
        "sample_weight",
        "sufficient_samples",
        "reliable",
        "accepted_count",
        "rejected_count",
        "timeout_count",
        "outcome_count",
        "first_outcome_at",
        "last_outcome_at",
    }


def test_derived_properties():
    result = score(
        [out("m", 0, ACCEPTED), out("m", -1, REJECTED), out("m", -2, TIMED_OUT)],
        min_samples=3,
    )["m"]
    assert result.success_rate == result.acceptance_rate
    assert result.failure_rate == pytest.approx(2 / 3)
    assert result.counts == {ACCEPTED: 1, REJECTED: 1, TIMED_OUT: 1}


def test_failure_rate_of_miner_with_no_window_outcomes_is_zero():
    result = score([out("m", -10 * HOUR, ACCEPTED)], window_s=HOUR)["m"]
    assert result.failure_rate == 0.0
    assert result.counts == {ACCEPTED: 0, REJECTED: 0, TIMED_OUT: 0}


def test_large_input_is_still_deterministic():
    outcomes = [out("m", -i * 0.25, OUTCOME_KINDS[i % 3]) for i in range(400)]
    first = score(outcomes, min_samples=10)["m"]
    second = score(list(reversed(outcomes)), min_samples=10)["m"]
    assert first == second
    assert first.outcome_count == 400


# --- validation -------------------------------------------------------------


@pytest.mark.parametrize("bad", [None, "abc", b"abc", {"miner": "m"}, 42])
def test_non_iterable_outcomes_raise_type_error(bad):
    with pytest.raises(TypeError):
        score(bad)


@pytest.mark.parametrize("missing", ["miner", "timestamp", "outcome"])
def test_missing_required_field_raises_value_error(missing):
    record = {"miner": "m", "timestamp": AS_OF, "outcome": ACCEPTED}
    del record[missing]
    with pytest.raises(ValueError, match="missing required field"):
        score([record])


def test_none_field_is_rejected_as_missing():
    with pytest.raises(ValueError, match="missing required field 'miner'"):
        score([{"miner": None, "timestamp": AS_OF, "outcome": ACCEPTED}])
    with pytest.raises(ValueError, match="missing required field 'timestamp'"):
        score([{"miner": "m", "timestamp": None, "outcome": ACCEPTED}])
    with pytest.raises(ValueError, match="missing required field 'outcome'"):
        score([{"miner": "m", "timestamp": AS_OF, "outcome": None}])


@pytest.mark.parametrize("miner", ["", "   ", 3, None, ["m"]])
def test_invalid_miner_value_raises_value_error(miner):
    with pytest.raises(ValueError):
        score([{"miner": miner, "timestamp": AS_OF, "outcome": ACCEPTED}])


@pytest.mark.parametrize("timestamp", [-1, math.nan, math.inf, True, "soon", None, -1e300])
def test_invalid_timestamp_value_raises_value_error(timestamp):
    with pytest.raises(ValueError):
        score([{"miner": "m", "timestamp": timestamp, "outcome": ACCEPTED}])


@pytest.mark.parametrize("kind", ["unknown", "", None, 3, "accepted_now"])
def test_invalid_outcome_value_raises_value_error(kind):
    with pytest.raises(ValueError):
        score([{"miner": "m", "timestamp": AS_OF, "outcome": kind}])


@pytest.mark.parametrize("half_life", [0, -1, math.nan, math.inf, True, "3600"])
def test_invalid_half_life_raises(half_life):
    with pytest.raises((TypeError, ValueError)):
        score([out("m", 0)], half_life_s=half_life)


@pytest.mark.parametrize("window", [-1, math.nan, math.inf, True, "60"])
def test_invalid_window_raises(window):
    with pytest.raises((TypeError, ValueError)):
        score([out("m", 0)], window_s=window)


@pytest.mark.parametrize("min_samples", [-1, 1.5, True, "3"])
def test_invalid_min_samples_raises(min_samples):
    with pytest.raises((TypeError, ValueError)):
        score([out("m", 0)], min_samples=min_samples)


@pytest.mark.parametrize("penalty", [-0.1, 1.5, math.nan, True, "0.5"])
def test_invalid_timeout_penalty_raises(penalty):
    with pytest.raises((TypeError, ValueError)):
        score([out("m", 0)], timeout_penalty=penalty)


@pytest.mark.parametrize("as_of", [True, "now", math.nan, math.inf])
def test_invalid_as_of_raises(as_of):
    with pytest.raises((TypeError, ValueError)):
        score_miner_reliability([out("m", 0)], as_of=as_of, half_life_s=HOUR)


def test_as_of_defaults_to_current_utc_time():
    before = datetime.now(tz=timezone.utc).timestamp()
    result = score_miner_reliability([DeliveryOutcome("m", before - 1, ACCEPTED)], half_life_s=HOUR)
    after = datetime.now(tz=timezone.utc).timestamp()
    assert result["m"].outcome_count == 1
    assert result["m"].acceptance_rate == 1.0
    assert before - 1 <= result["m"].last_outcome_at <= after


def test_invalid_outcome_error_does_not_echo_secret_payload():
    record = {"miner": "m", "timestamp": AS_OF, "outcome": SECRET, "hotkey": SECRET}
    with pytest.raises(ValueError) as excinfo:
        score([record])
    assert SECRET not in str(excinfo.value)


def test_timestamp_error_does_not_echo_other_fields():
    record = {"miner": "m", "timestamp": -5, "outcome": ACCEPTED, "hotkey": SECRET}
    with pytest.raises(ValueError) as excinfo:
        score([record])
    assert SECRET not in str(excinfo.value)
