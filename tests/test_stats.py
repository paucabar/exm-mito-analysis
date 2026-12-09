"""Unit tests for the permutation statistics (numpy/pandas only)."""
import unittest

import numpy as np
import pandas as pd

from tests._helpers import REPO  # noqa: F401  (puts the repo on sys.path)
from mitoexm.stats.permutation import (exact_permutation_test, gini_coefficient, l50_fraction,
                                       min_attainable_p, run_tests)


class TestExactPermutation(unittest.TestCase):
    def test_complete_separation_3v3_hits_floor(self):
        vals = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
        labels = ["A"] * 3 + ["B"] * 3
        diff, p, n = exact_permutation_test(vals, labels, "A", "B")
        self.assertEqual(n, 20)
        self.assertAlmostEqual(diff, -9.0)
        self.assertAlmostEqual(p, 0.10)
        self.assertAlmostEqual(min_attainable_p(3, 3), 0.10)

    def test_identical_groups_give_p_one(self):
        diff, p, n = exact_permutation_test([1.0, 1.0, 1.0, 1.0], ["A", "A", "B", "B"], "A", "B")
        self.assertEqual(diff, 0.0)
        self.assertEqual(p, 1.0)
        self.assertEqual(n, 6)

    def test_other_labels_are_ignored(self):
        vals = [1.0, 2.0, 3.0, 100.0, 10.0, 11.0, 12.0]
        labels = ["A", "A", "A", "C", "B", "B", "B"]
        _, p, n = exact_permutation_test(vals, labels, "A", "B")
        self.assertEqual(n, 20)
        self.assertAlmostEqual(p, 0.10)

    def test_run_tests_table(self):
        per_cell = pd.DataFrame({"condition": ["Control"] * 3 + ["BMP4"] * 3,
                                 "cell": list("abcdef"), "m": [3.0, 4.0, 5.0, 1.0, 1.5, 2.0]})
        t = run_tests(per_cell, ["m"], ["Control", "BMP4"])
        self.assertEqual(len(t), 1)
        row = t.iloc[0]
        self.assertEqual((row.group_a, row.group_b, row.n_cells_a, row.n_cells_b), ("Control", "BMP4", 3, 3))
        self.assertAlmostEqual(row.observed_diff, 2.5)
        self.assertAlmostEqual(row.exact_p, 0.10)


class TestSizeHeterogeneity(unittest.TestCase):
    def test_gini(self):
        self.assertAlmostEqual(gini_coefficient([1, 1, 1, 1]), 0.0)
        self.assertAlmostEqual(gini_coefficient([0, 0, 1]), 2 / 3)
        self.assertTrue(np.isnan(gini_coefficient([])))

    def test_l50(self):
        # largest object alone holds >= 50%
        self.assertAlmostEqual(l50_fraction([10, 1, 1, 1]), 1 / 4)
        # equal sizes: half of the objects are needed
        self.assertAlmostEqual(l50_fraction([1, 1, 1, 1]), 2 / 4)


if __name__ == "__main__":
    unittest.main()
