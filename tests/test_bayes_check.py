"""Tests for the Bayesian model adequacy check.

The fast tests use a hand-made posterior (numpy/pandas only). The slow test fits the Gamma
model to simulated data and needs PyMC (stats environment); it is skipped elsewhere. It guards
against the constant-SD Gamma form used before 2026-12-09, which shrank condition effects:
simulated BMP4/Control ratio 0.4 was estimated near 0.8 and cell means were up to 81 % off.
"""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tests._helpers import REPO  # noqa: F401  (puts the repo on sys.path)
from mitoexm.stats.bayes import cell_mean_check

CONDITIONS = ["Control", "BMP4"]


def _data(means: dict[str, float], cond: dict[str, str], n=50, metric="x"):
    rows = [{"cell": c, "condition": cond[c], metric: m} for c, m in means.items() for _ in range(n)]
    return pd.DataFrame(rows)


def _trace(intercept, effect, cell_re, draws=4):
    """Posterior with identical draws (posterior mean = the given values)."""
    post = {"intercept": SimpleNamespace(values=np.full((1, draws), intercept)),
            "cond_effect": SimpleNamespace(values=np.full((1, draws, 1), effect)),
            "cell_re": SimpleNamespace(values=np.tile(np.asarray(cell_re, float), (1, draws, 1)))}
    return SimpleNamespace(posterior=post)


class TestCellMeanCheck(unittest.TestCase):
    cond = {"a1": "Control", "a2": "Control", "b1": "BMP4", "b2": "BMP4"}

    def test_exact_model_has_zero_deviation_log_link(self):
        means = {"a1": 2.0, "a2": 3.0, "b1": 0.8, "b2": 1.0}
        d = _data(means, self.cond)
        # cells are indexed in sorted order: a1, a2, b1, b2
        intercept, effect = np.log(2.0), np.log(0.4)
        cell_re = [0.0, np.log(1.5), 0.0, np.log(1.25)]
        out = cell_mean_check(_trace(intercept, effect, cell_re), d, "x", "log", CONDITIONS)
        self.assertEqual(list(out["cell"]), ["a1", "a2", "b1", "b2"])
        np.testing.assert_allclose(out["rel_dev"], 0.0, atol=1e-12)
        self.assertEqual(list(out["condition"]), ["Control", "Control", "BMP4", "BMP4"])

    def test_shrunk_effect_is_detected(self):
        means = {"a1": 2.0, "a2": 2.0, "b1": 0.8, "b2": 0.8}
        d = _data(means, self.cond)
        out = cell_mean_check(_trace(np.log(2.0), np.log(0.8), [0, 0, 0, 0]), d, "x", "log", CONDITIONS)
        self.assertAlmostEqual(float(out.loc[out.cell == "b1", "rel_dev"].iloc[0]), 1.0)  # 1.6 vs 0.8
        self.assertGreater(out["rel_dev"].abs().max(), 0.10)

    def test_logit_link(self):
        means = {"a1": 0.6, "a2": 0.6, "b1": 0.7, "b2": 0.7}
        d = _data(means, self.cond)
        logit = lambda p: np.log(p / (1 - p))
        out = cell_mean_check(_trace(logit(0.6), logit(0.7) - logit(0.6), [0, 0, 0, 0]), d, "x", "logit",
                              CONDITIONS)
        np.testing.assert_allclose(out["rel_dev"], 0.0, atol=1e-12)


@unittest.skipUnless(importlib.util.find_spec("pymc"), "needs PyMC (stats environment)")
class TestGammaFitReproducesMeans(unittest.TestCase):
    def test_simulated_skewed_data(self):
        from mitoexm.stats.bayes import fit_gamma
        rng = np.random.default_rng(1)
        shape = 0.8                                    # strongly right-skewed, as skeleton length
        cell_means = {"c1": 2.0, "c2": 2.5, "c3": 1.6, "b1": 0.9, "b2": 0.85, "b3": 0.7}
        rows = []
        for c, m in cell_means.items():
            cond = "Control" if c.startswith("c") else "BMP4"
            for v in rng.gamma(shape, m / shape, size=150):
                rows.append({"cell": c, "condition": cond, "y": v})
        raw = pd.DataFrame(rows)
        sampler = dict(draws=500, tune=500, chains=2, target_accept=0.95, progressbar=False, random_seed=0)
        trace, d, _ = fit_gamma(raw, "y", CONDITIONS, sampler)
        check = cell_mean_check(trace, d, "y", "log", CONDITIONS)
        self.assertLess(check["rel_dev"].abs().max(), 0.10, msg=check.to_string())
        ratio = float(np.exp(trace.posterior["cond_effect"].values).mean())
        observed = d[d.condition == "BMP4"].groupby("cell")["y"].mean().mean() / \
            d[d.condition == "Control"].groupby("cell")["y"].mean().mean()
        self.assertAlmostEqual(ratio, observed, delta=0.1)


if __name__ == "__main__":
    unittest.main()
