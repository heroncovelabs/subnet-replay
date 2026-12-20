import dataclasses

import pytest

from subnet_replay.retry_recovery_yield_analyzer import (
    RetryAttemptYield,
    RetryRecoveryYieldReport,
    analyzeRetryRecoveryYield,
)


def rec(task_id, attempt_index, accepted):
    return {"task_id": task_id, "attempt_index": attempt_index, "accepted": accepted}


MIXED_LEDGER = [
    rec("a", 1, False),
    rec("b", 1, False),
    rec("c", 1, True),
    rec("a", 2, False),
    rec("b", 2, True),
    rec("a", 3, True),
    rec("d", 1, False),
    rec("d", 2, False),
]


def test_mixed_ledger_report():
    report = analyzeRetryRecoveryYield(MIXED_LEDGER)
    assert report == RetryRecoveryYieldReport(
        total_attempts=8,
        task_count=4,
        retried_tasks=3,
        recovered_tasks=2,
        attempt_indices=(1, 2, 3),
        eligible_by_attempt=(0, 3, 3),
        recovered_by_attempt=(0, 1, 1),
        yield_rates=(None, 1 / 3, 1 / 3),
    )
    assert report.recovery_yield == 2 / 3


def test_by_attempt_records_cover_every_index():
    report = analyzeRetryRecoveryYield(MIXED_LEDGER)
    assert report.by_attempt == (
        RetryAttemptYield(1, 0, 0),
        RetryAttemptYield(2, 3, 1),
        RetryAttemptYield(3, 3, 1),
    )
    assert [item.yield_rate for item in report.by_attempt] == [None, 1 / 3, 1 / 3]


def test_empty_ledger():
    report = analyzeRetryRecoveryYield([])
    assert report == RetryRecoveryYieldReport(0, 0, 0, 0, (), (), (), ())
    assert report.recovery_yield is None
    assert report.by_attempt == ()


def test_all_first_try_successes_yield_is_none():
    report = analyzeRetryRecoveryYield([rec("a", 1, True), rec("b", 1, True), rec(7, 1, True)])
    assert report.total_attempts == 3
    assert report.task_count == 3
    assert report.retried_tasks == 0
    assert report.recovered_tasks == 0
    assert report.attempt_indices == (1,)
    assert report.eligible_by_attempt == (0,)
    assert report.yield_rates == (None,)
    assert report.recovery_yield is None


def test_all_retries_fail_has_zero_yield():
    ledger = [rec("a", 1, False), rec("a", 2, False), rec("a", 3, False)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.retried_tasks == 1
    assert report.recovered_tasks == 0
    assert report.recovery_yield == 0.0
    assert report.attempt_indices == (1, 2, 3)
    assert report.eligible_by_attempt == (0, 1, 1)
    assert report.recovered_by_attempt == (0, 0, 0)
    assert report.yield_rates == (None, 0.0, 0.0)


def test_single_retry_then_success():
    report = analyzeRetryRecoveryYield([rec("a", 1, False), rec("a", 2, True)])
    assert report.task_count == 1
    assert report.retried_tasks == 1
    assert report.recovered_tasks == 1
    assert report.recovery_yield == 1.0
    assert report.eligible_by_attempt == (0, 1)
    assert report.recovered_by_attempt == (0, 1)
    assert report.yield_rates == (None, 1.0)


def test_first_try_success_does_not_count_as_eligible_or_recovered():
    ledger = [rec("a", 1, True), rec("a", 2, True), rec("b", 1, False), rec("b", 2, True)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.retried_tasks == 1
    assert report.recovered_tasks == 1
    assert report.eligible_by_attempt == (0, 1)
    assert report.recovered_by_attempt == (0, 1)
    assert report.yield_rates == (None, 1.0)


def test_recovery_then_later_failures_still_recovers_once():
    ledger = [rec("a", 1, False), rec("a", 2, True), rec("a", 3, False), rec("a", 4, True)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.retried_tasks == 1
    assert report.recovered_tasks == 1
    assert report.eligible_by_attempt == (0, 1, 1, 1)
    assert report.recovered_by_attempt == (0, 1, 0, 0)
    assert report.yield_rates == (None, 1.0, 0.0, 0.0)


def test_eligible_tasks_counts_each_task_once_at_an_index():
    ledger = [
        rec("a", 1, False),
        rec("b", 1, False),
        rec("b", 2, False),
        rec("c", 1, False),
        rec("c", 2, True),
        rec("c", 3, True),
    ]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.eligible_by_attempt == (0, 3, 3)
    assert report.recovered_by_attempt == (0, 1, 0)
    assert report.yield_rates == (None, 1 / 3, 0.0)


def test_interleaved_and_shuffled_input_is_order_independent():
    first = analyzeRetryRecoveryYield(MIXED_LEDGER)
    second = analyzeRetryRecoveryYield(list(reversed(MIXED_LEDGER)))
    shuffled = [MIXED_LEDGER[i] for i in (5, 0, 7, 2, 4, 1, 6, 3)]
    third = analyzeRetryRecoveryYield(shuffled)
    assert first == second == third


def test_accepts_generator():
    report = analyzeRetryRecoveryYield(record for record in MIXED_LEDGER)
    assert report == analyzeRetryRecoveryYield(list(MIXED_LEDGER))


def test_accepts_records_as_objects():
    class Attempt:
        def __init__(self, task_id, attempt_index, accepted):
            self.task_id = task_id
            self.attempt_index = attempt_index
            self.accepted = accepted

    objects = [Attempt(item["task_id"], item["attempt_index"], item["accepted"]) for item in MIXED_LEDGER]
    assert analyzeRetryRecoveryYield(objects) == analyzeRetryRecoveryYield(MIXED_LEDGER)


def test_integer_and_string_task_ids_are_distinct():
    ledger = [rec(1, 1, False), rec(1, 2, True), rec("1", 1, False), rec("1", 2, False)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.task_count == 2
    assert report.retried_tasks == 2
    assert report.recovered_tasks == 1
    assert report.recovery_yield == 0.5
    assert report.yield_rates == (None, 0.5)


def test_missing_attempt_index_gap_is_reported_with_none_yield():
    ledger = [rec("a", 1, False), rec("a", 4, True)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.attempt_indices == (1, 2, 3, 4)
    assert report.eligible_by_attempt == (0, 1, 1, 1)
    assert report.recovered_by_attempt == (0, 0, 0, 1)
    assert report.yield_rates == (None, 0.0, 0.0, 1.0)


def test_task_starting_after_index_one_is_not_a_recovery():
    ledger = [rec("a", 2, True), rec("b", 2, False), rec("b", 3, True)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.attempt_indices == (1, 2, 3)
    assert report.retried_tasks == 1
    assert report.recovered_tasks == 1
    assert report.eligible_by_attempt == (0, 0, 1)
    assert report.recovered_by_attempt == (0, 0, 1)
    assert report.yield_rates == (None, None, 1.0)


def test_rejection_at_highest_index_counts_as_retried_without_recovery():
    ledger = [rec("a", 1, False), rec("a", 2, True), rec("b", 2, False)]
    report = analyzeRetryRecoveryYield(ledger)
    assert report.task_count == 2
    assert report.retried_tasks == 2
    assert report.recovered_tasks == 1
    assert report.eligible_by_attempt == (0, 1)
    assert report.recovered_by_attempt == (0, 1)
    assert report.yield_rates == (None, 1.0)
    assert report.recovery_yield == 0.5


def test_yield_rates_use_exact_fractions():
    ledger = []
    for task in range(3):
        ledger.append(rec(task, 1, False))
        ledger.append(rec(task, 2, task == 0))
    report = analyzeRetryRecoveryYield(ledger)
    assert report.retried_tasks == 3
    assert report.recovered_tasks == 1
    assert report.recovery_yield == 1 / 3
    assert report.yield_rates == (None, 1 / 3)
    assert report.recovery_yield == float(1 / 3)


def test_extra_keys_do_not_affect_the_report():
    ledger = [
        {"task_id": "a", "attempt_index": 1, "accepted": False, "failure_reason": "timeout", "payload": "x"},
        {"task_id": "a", "attempt_index": 2, "accepted": True, "secret": "do-not-echo"},
    ]
    assert analyzeRetryRecoveryYield(ledger) == analyzeRetryRecoveryYield(
        [rec("a", 1, False), rec("a", 2, True)]
    )


def test_report_is_frozen():
    report = analyzeRetryRecoveryYield([rec("a", 1, True)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.total_attempts = 5
    attempt = RetryAttemptYield(2, 1, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        attempt.eligible_tasks = 3


def test_attempt_record_is_frozen():
    attempt = RetryAttemptYield(2, 1, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        attempt.recovered_tasks = 0


def test_input_records_are_not_mutated():
    ledger = [dict(item) for item in MIXED_LEDGER]
    snapshot = [dict(item) for item in ledger]
    analyzeRetryRecoveryYield(ledger)
    assert ledger == snapshot


@pytest.mark.parametrize(
    "attempts, error",
    [
        (None, TypeError),
        ("not a ledger", TypeError),
        (b"not a ledger", TypeError),
        (123, TypeError),
        ({"task_id": "a", "attempt_index": 1, "accepted": True}, TypeError),
        ([object()], TypeError),
        (["not a mapping"], TypeError),
    ],
)
def test_invalid_attempts_container_raises(attempts, error):
    with pytest.raises(error):
        analyzeRetryRecoveryYield(attempts)


@pytest.mark.parametrize(
    "record, error",
    [
        ({"accepted": True, "attempt_index": 1}, ValueError),
        ({"task_id": "", "attempt_index": 1, "accepted": True}, ValueError),
        ({"task_id": None, "attempt_index": 1, "accepted": True}, TypeError),
        ({"task_id": True, "attempt_index": 1, "accepted": True}, TypeError),
        ({"task_id": 1.5, "attempt_index": 1, "accepted": True}, TypeError),
        ({"task_id": "a", "accepted": True}, ValueError),
        ({"task_id": "a", "attempt_index": 0, "accepted": True}, ValueError),
        ({"task_id": "a", "attempt_index": -1, "accepted": True}, ValueError),
        ({"task_id": "a", "attempt_index": "1", "accepted": True}, TypeError),
        ({"task_id": "a", "attempt_index": True, "accepted": True}, TypeError),
        ({"task_id": "a", "attempt_index": 1.0, "accepted": True}, TypeError),
        ({"task_id": "a", "attempt_index": 1}, ValueError),
        ({"task_id": "a", "attempt_index": 1, "accepted": "yes"}, TypeError),
        ({"task_id": "a", "attempt_index": 1, "accepted": 1}, TypeError),
    ],
)
def test_malformed_records_raise(record, error):
    with pytest.raises(error):
        analyzeRetryRecoveryYield([rec("ok", 1, True), record])


@pytest.mark.parametrize("second", [True, False])
def test_duplicate_task_index_raises(second):
    ledger = [rec("a", 1, False), rec("a", 1, second)]
    with pytest.raises(ValueError):
        analyzeRetryRecoveryYield(ledger)


def test_duplicate_after_an_unrelated_task_still_raises():
    ledger = [rec("a", 1, True), rec("b", 1, True), rec("a", 1, True)]
    with pytest.raises(ValueError):
        analyzeRetryRecoveryYield(ledger)


def test_random_ledgers_match_brute_force_reference():
    import random

    def reference(ledger):
        tasks = {}
        for item in ledger:
            tasks.setdefault(item["task_id"], {})[item["attempt_index"]] = item["accepted"]
        max_index = max((max(per_task) for per_task in tasks.values()), default=0)
        eligible = [0] * (max_index + 1)
        recovered = [0] * (max_index + 1)
        retried = 0
        for per_task in tasks.values():
            rejected_before = lambda index: any(
                other_index < index and not accepted for other_index, accepted in per_task.items()
            )
            if any(not accepted for accepted in per_task.values()):
                retried += 1
            for index in range(1, max_index + 1):
                if rejected_before(index):
                    eligible[index] += 1
            accepted_indices = [index for index, accepted in per_task.items() if accepted]
            if accepted_indices and rejected_before(min(accepted_indices)):
                recovered[min(accepted_indices)] += 1
        return retried, sum(recovered), tuple(eligible[1:]), tuple(recovered[1:])

    rng = random.Random(20261220)
    for _ in range(500):
        ledger = []
        seen = set()
        for _ in range(rng.randint(0, 12)):
            task_id = rng.choice(["a", "b", "c", 1, 2])
            index = rng.randint(1, 5)
            if (task_id, index) in seen:
                continue
            seen.add((task_id, index))
            ledger.append(rec(task_id, index, rng.choice([True, False])))
        report = analyzeRetryRecoveryYield(ledger)
        expected = reference(ledger)
        assert (
            report.retried_tasks,
            report.recovered_tasks,
            report.eligible_by_attempt,
            report.recovered_by_attempt,
        ) == expected
        for eligible, rate in zip(report.eligible_by_attempt, report.yield_rates):
            assert (rate is None) == (eligible == 0)
        shuffled = ledger[:]
        rng.shuffle(shuffled)
        assert analyzeRetryRecoveryYield(shuffled) == report
