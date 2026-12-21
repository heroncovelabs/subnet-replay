import unittest

from subnet_replay.replay_diff_fingerprint_index import (
    ReplayDiffFingerprintIndex,
    canonicalize_diff,
    fingerprint_diff,
)

DIFF_A = (
    "diff --git a/x.py b/x.py\n"
    "index 111..222 100644\n"
    "--- a/x.py\t2024-01-01 00:00:00\n"
    "+++ b/x.py\t2024-01-02 00:00:00\n"
    "@@ -1,2 +1,2 @@\n"
    " keep\n"
    "-old\n"
    "+new\n"
)
DIFF_A_COSMETIC = (
    "--- x.py\n"
    "+++ x.py\n"
    "@@ -10,2 +40,2 @@ def f():\n"
    " keep\n"
    "-old\n"
    "+new\n"
).replace("\n", "\r\n")
DIFF_B = (
    "--- a/y.py\n+++ b/y.py\n@@ -1 +1 @@\n-a\n+b\n"
)
DIFF_C = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+other\n"


class CanonicalTests(unittest.TestCase):
    def test_cosmetic_differences_ignored(self):
        self.assertEqual(fingerprint_diff(DIFF_A), fingerprint_diff(DIFF_A_COSMETIC))

    def test_content_change_alters_fingerprint(self):
        self.assertNotEqual(fingerprint_diff(DIFF_A), fingerprint_diff(DIFF_C))

    def test_file_order_ignored(self):
        self.assertEqual(
            fingerprint_diff(DIFF_A + DIFF_B), fingerprint_diff(DIFF_B + DIFF_A)
        )

    def test_canonical_form(self):
        self.assertEqual(
            canonicalize_diff(DIFF_A),
            "--- x.py\n+++ x.py\n@@\n keep\n-old\n+new\n",
        )

    def test_empty_and_non_diff(self):
        self.assertEqual(canonicalize_diff(""), "")
        self.assertEqual(canonicalize_diff("hello\n"), "")

    def test_deleted_dash_line_in_body_kept(self):
        d = "--- a/f\n+++ b/f\n@@ -1,2 +1 @@\n--- not a header\n keep\n"
        self.assertIn("--- not a header", canonicalize_diff(d))

    def test_type_error(self):
        with self.assertRaises(TypeError):
            canonicalize_diff(b"x")  # type: ignore[arg-type]

    def test_deterministic_hex(self):
        fp = fingerprint_diff(DIFF_A)
        self.assertEqual(len(fp), 64)
        self.assertEqual(fp, fingerprint_diff(DIFF_A))


class IndexTests(unittest.TestCase):
    def build(self, order):
        idx = ReplayDiffFingerprintIndex()
        data = {
            ("c1", 1): DIFF_A,
            ("c2", 2): DIFF_A_COSMETIC,
            ("c3", 3): DIFF_C,
            ("c4", 3): DIFF_A,
        }
        for k in order:
            idx.add(k[0], k[1], data[k])
        return idx

    def test_duplicates(self):
        idx = self.build([("c1", 1), ("c2", 2), ("c3", 3), ("c4", 3)])
        groups = idx.duplicate_groups()
        self.assertEqual(len(groups), 1)
        self.assertEqual(list(groups.values())[0], [(1, "c1"), (2, "c2"), (3, "c4")])

    def test_order_independent(self):
        keys = [("c1", 1), ("c2", 2), ("c3", 3), ("c4", 3)]
        a = self.build(keys).convergence().as_dict()
        b = self.build(list(reversed(keys))).convergence().as_dict()
        self.assertEqual(a, b)
        self.assertEqual(self.build(keys).duplicate_groups(),
                         self.build(keys[::-1]).duplicate_groups())

    def test_convergence_metrics(self):
        r = self.build([("c1", 1), ("c2", 2), ("c3", 3), ("c4", 3)]).convergence()
        self.assertEqual(r.seeds, (1, 2, 3))
        self.assertEqual(r.total_candidates, 4)
        self.assertEqual(r.distinct_fingerprints, 2)
        self.assertEqual(r.duplicate_candidates, 2)
        self.assertEqual(r.modal_seed_count, 3)
        self.assertEqual(r.modal_fingerprint, fingerprint_diff(DIFF_A))
        self.assertEqual(r.convergence_ratio, 1.0)
        self.assertFalse(r.fully_converged)

    def test_full_convergence(self):
        idx = ReplayDiffFingerprintIndex()
        idx.add_many([("a", 1, DIFF_A), ("a", 2, DIFF_A_COSMETIC)])
        r = idx.convergence()
        self.assertTrue(r.fully_converged)
        self.assertEqual(r.convergence_ratio, 1.0)

    def test_partial_ratio(self):
        idx = ReplayDiffFingerprintIndex()
        idx.add("a", 1, DIFF_A)
        idx.add("a", 2, DIFF_A)
        idx.add("a", 3, DIFF_B)
        idx.add("a", 4, DIFF_C)
        r = idx.convergence()
        self.assertEqual(r.convergence_ratio, 0.5)
        self.assertEqual(r.distinct_fingerprints, 3)

    def test_empty(self):
        r = ReplayDiffFingerprintIndex().convergence()
        self.assertEqual(r.convergence_ratio, 0.0)
        self.assertIsNone(r.modal_fingerprint)
        self.assertFalse(r.fully_converged)
        self.assertEqual(ReplayDiffFingerprintIndex().duplicate_groups(), {})

    def test_idempotent_and_conflict(self):
        idx = ReplayDiffFingerprintIndex()
        idx.add("a", 1, DIFF_A)
        idx.add("a", 1, DIFF_A_COSMETIC)
        self.assertEqual(len(idx), 1)
        with self.assertRaises(ValueError):
            idx.add("a", 1, DIFF_C)

    def test_validation(self):
        idx = ReplayDiffFingerprintIndex()
        with self.assertRaises(ValueError):
            idx.add("", 1, DIFF_A)
        with self.assertRaises(TypeError):
            idx.add("a", 1.5, DIFF_A)
        with self.assertRaises(TypeError):
            idx.add("a", True, DIFF_A)

    def test_mixed_seed_types_sort(self):
        idx = ReplayDiffFingerprintIndex()
        idx.add("a", "s", DIFF_A)
        idx.add("a", 2, DIFF_A)
        self.assertEqual(idx.convergence().seeds, (2, "s"))
        self.assertEqual(list(idx.seed_fingerprints()), [2, "s"])


if __name__ == "__main__":
    unittest.main()
