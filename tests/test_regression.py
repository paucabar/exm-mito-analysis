"""Regression test: compare a pipeline output tree with the frozen paper reference.

Slow inputs are not produced here. Run the pipeline first, then:

    MITOEXM_OUTPUT_DIR=<output_dir> python -m unittest tests.test_regression -v

MITOEXM_REFERENCE_DIR defaults to reference/paper_ctrl_bmp4 in this repository
(per-cell tables of the paper run, p-value tables, Bayesian summary).
Skipped when MITOEXM_OUTPUT_DIR is not set.
"""
import os
import unittest
from pathlib import Path

import pandas as pd

from tests._helpers import REPO
from mitoexm.compare import compare_bayes, compare_cell_tables, read_tsv, tables_equal
from mitoexm.config import load_config

OUTPUT = os.environ.get("MITOEXM_OUTPUT_DIR")
REFERENCE = Path(os.environ.get("MITOEXM_REFERENCE_DIR", REPO / "reference" / "paper_ctrl_bmp4"))
CONFIG = REPO / "config" / "paper_ctrl_bmp4.toml"


@unittest.skipUnless(OUTPUT, "set MITOEXM_OUTPUT_DIR to a pipeline output tree")
class TestPaperRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = Path(OUTPUT)
        cls.cfg = load_config(CONFIG)

    def test_per_cell_tables_identical(self):
        results = compare_cell_tables(self.out, REFERENCE, [c.rel_dir for c in self.cfg.cells])
        bad = [r for r in results if not r[1]]
        self.assertEqual(bad, [], msg="\n".join(f"{n}: {m}" for n, _, m in bad))

    def test_object_counts(self):
        for c in self.cfg.cells:
            n = len(pd.read_csv(self.out / c.rel_dir / "mito_features.tsv", sep="\t"))
            self.assertEqual(n, c.expected_n_objects, c.cell_id)

    def test_permutation_tables_identical(self):
        for ref in sorted((REFERENCE / "stats").glob("*.tsv")):
            with self.subTest(table=ref.name):
                out = self.out / "stats" / ref.name
                if not out.exists():
                    self.skipTest(f"{out} not produced (run --steps stats)")
                ok, msg = tables_equal(read_tsv(out), read_tsv(ref))
                self.assertTrue(ok, msg)

    def test_bayes_within_tolerance(self):
        out = self.out / "stats" / "bayes" / "bayesian_glm_summary.tsv"
        if not out.exists():
            self.skipTest("Bayesian summary not produced (run --steps bayes)")
        bad = [r for r in compare_bayes(out, REFERENCE / "stats" / "bayes" / "bayesian_glm_summary.tsv") if not r[1]]
        self.assertEqual(bad, [], msg=str(bad))


if __name__ == "__main__":
    unittest.main()
