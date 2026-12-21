import unittest

from subnet_replay.miner_fleet_utilization_rollup import (
    miner_fleet_utilization_rollup,
    minerFleetUtilizationRollup as rollup,
)


def s(miner, busy, idle, done, depth, limit):
    return {
        "miner": miner,
        "busy_seconds": busy,
        "idle_seconds": idle,
        "completed": done,
        "queue_depth": depth,
        "queue_limit": limit,
    }


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class RollupTests(unittest.TestCase):
    def test_basic_per_miner_and_fleet(self):
        r = rollup([s("m2", 1800, 1800, 5, 5, 10), s("m1", 3000, 600, 30, 2, 10)])
        self.assertEqual([m.miner for m in r.miners], ["m1", "m2"])
        m1, m2 = r.miners
        self.assertEqual(m1.utilization, round(3000 / 3600, 6))
        self.assertEqual(m1.effective_hourly_throughput, 30.0)
        self.assertEqual(m2.utilization, 0.5)
        self.assertEqual(m2.effective_hourly_throughput, 5.0)
        self.assertEqual(m2.queue_saturation, 0.5)
        self.assertEqual(r.miner_count, 2)
        self.assertEqual(r.busy_seconds, 4800)
        self.assertEqual(r.idle_seconds, 2400)
        self.assertEqual(r.utilization, round(4800 / 7200, 6))
        self.assertEqual(r.effective_hourly_throughput, 17.5)
        self.assertEqual(r.mean_queue_saturation, 0.35)
        self.assertEqual(r.peak_queue_saturation, 0.5)
        self.assertEqual(r.saturated_miners, ())

    def test_aggregates_multiple_samples_per_miner(self):
        r = rollup([s("a", 100, 100, 1, 3, 10), s("a", 200, 0, 3, 8, 10)])
        (m,) = r.miners
        self.assertEqual(m.busy_seconds, 300)
        self.assertEqual(m.idle_seconds, 100)
        self.assertEqual(m.completed, 4)
        self.assertEqual(m.peak_queue_depth, 8)
        self.assertEqual(m.queue_saturation, 0.8)
        self.assertEqual(m.utilization, 0.75)

    def test_saturation_threshold_and_zero_limit(self):
        r = rollup(
            [
                s("a", 1, 1, 0, 10, 10),
                s("b", 1, 1, 0, 1, 0),
                s("c", 1, 1, 0, 0, 0),
                s("d", 1, 1, 0, 9, 10),
            ]
        )
        self.assertEqual(r.saturated_miners, ("a", "b"))
        self.assertEqual(r.miners[2].queue_saturation, 0.0)
        r = rollup([s("d", 1, 1, 0, 9, 10)], saturation_threshold=0.9)
        self.assertEqual(r.saturated_miners, ("d",))

    def test_overfull_queue_exceeds_one(self):
        r = rollup([s("a", 1, 1, 0, 15, 10)])
        self.assertEqual(r.miners[0].queue_saturation, 1.5)
        self.assertEqual(r.saturated_miners, ("a",))

    def test_zero_observation_and_empty(self):
        r = rollup([s("a", 0, 0, 7, 0, 5)])
        self.assertEqual(r.miners[0].utilization, 0.0)
        self.assertEqual(r.miners[0].effective_hourly_throughput, 0.0)
        e = rollup([])
        self.assertEqual(e.miners, ())
        self.assertEqual(e.utilization, 0.0)
        self.assertEqual(e.peak_queue_saturation, 0.0)
        self.assertEqual(e.mean_queue_saturation, 0.0)

    def test_objects_generators_and_alias(self):
        o = Obj(**s(1, 10, 10, 2, 1, 2))
        r = rollup(x for x in [o])
        self.assertEqual(r.miners[0].miner, 1)
        self.assertEqual(r.miners[0].effective_hourly_throughput, 360.0)
        self.assertIs(miner_fleet_utilization_rollup, rollup)

    def test_mixed_id_order_deterministic(self):
        a = rollup([s("b", 1, 1, 1, 0, 1), s(2, 1, 1, 1, 0, 1), s(1, 1, 1, 1, 0, 1)])
        b = rollup([s(1, 1, 1, 1, 0, 1), s(2, 1, 1, 1, 0, 1), s("b", 1, 1, 1, 0, 1)])
        self.assertEqual(a, b)
        self.assertEqual([m.miner for m in a.miners], [1, 2, "b"])

    def test_input_not_mutated_and_repeatable(self):
        data = [s("a", 5, 5, 1, 1, 2)]
        before = [dict(d) for d in data]
        self.assertEqual(rollup(data), rollup(data))
        self.assertEqual(data, before)

    def test_type_errors(self):
        for bad in (None, "abc", {"miner": 1}, 5, [5], [None]):
            with self.assertRaises(TypeError):
                rollup(bad)
        for miner in (True, 1.5, None):
            with self.assertRaises(TypeError):
                rollup([s(miner, 1, 1, 1, 1, 1)])
        for value in ("1", True, None):
            with self.assertRaises(TypeError):
                rollup([s("a", value, 1, 1, 1, 1)])
        with self.assertRaises(TypeError):
            rollup([], saturation_threshold="x")

    def test_value_errors(self):
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                rollup([s("a", value, 1, 1, 1, 1)])
        bad = s("a", 1, 1, 1, 1, 1)
        del bad["completed"]
        with self.assertRaises(ValueError):
            rollup([bad])
        with self.assertRaises(ValueError):
            rollup([], saturation_threshold=0)


if __name__ == "__main__":
    unittest.main()
