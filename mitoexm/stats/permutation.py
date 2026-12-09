"""Exact cell-level permutation tests.

The experimental unit is the cell. For each pair of conditions, the condition labels of
the cells of those two conditions are permuted exhaustively (C(n_a + n_b, n_a)
relabellings, 20 for 3 vs 3) and the two-sided p-value is the fraction of relabellings
whose |difference of condition means| is >= the observed one. The smallest attainable
p-value for 3 vs 3 is 0.10 (complete separation).

Per-cell values come from the split pipeline outputs:
- object metrics: mean over the cell's mitochondria (sphericity only over objects with
  has_sphericity == True; skeleton metrics include objects without a skeleton as 0);
- cell-level metrics: totals from cell_summary.tsv / mito_features.tsv;
- size heterogeneity: Gini, top-1/top-5 volume fraction, L50 fraction of per-object volume.

Formulas copied unchanged from export_permutation_stats.py,
export_cell_level_comparison.py and export_size_heterogeneity_comparison.py (snapshot ac04eef).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import CELL_LEVEL_METRICS, PERMUTATION_OBJECT_METRICS, SIZE_HETEROGENEITY_METRICS

OBJECT_METRICS = PERMUTATION_OBJECT_METRICS
CELL_METRICS = CELL_LEVEL_METRICS
SIZE_METRICS = SIZE_HETEROGENEITY_METRICS


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Exact two-sided permutation test on per-cell values.

    Returns (mean(a) - mean(b), p_value, n_relabellings)."""
    positions_a = [i for i, l in enumerate(true_labels) if l == group_a]
    positions_b = [i for i, l in enumerate(true_labels) if l == group_b]
    n_a, n_b = len(positions_a), len(positions_b)
    ab_positions = positions_a + positions_b
    ab_values = np.array([cell_values[i] for i in ab_positions])

    observed_diff = np.mean([cell_values[i] for i in positions_a]) - np.mean([cell_values[i] for i in positions_b])

    diffs = []
    for combo in itertools.combinations(range(n_a + n_b), n_a):
        a_vals = ab_values[list(combo)]
        b_vals = np.delete(ab_values, list(combo))
        diffs.append(a_vals.mean() - b_vals.mean())
    diffs = np.array(diffs)
    n_perm = len(diffs)
    # 1e-12 tolerance: relabellings tying the observed statistic count as "as extreme".
    p = np.mean(np.abs(diffs) >= np.abs(observed_diff) - 1e-12)
    return observed_diff, p, n_perm


def min_attainable_p(n_a: int, n_b: int) -> float:
    """Smallest two-sided p-value the exact test can return (no tied values): with equal group
    sizes the observed split and its mirror image are equally extreme."""
    n_perm = len(list(itertools.combinations(range(n_a + n_b), n_a)))
    return (2 if n_a == n_b else 1) / n_perm


def gini_coefficient(values) -> float:
    """Gini coefficient of non-negative values: 0 = all equal, -> 1 = one value holds everything."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    total = x.sum()
    if n == 0 or total <= 0:
        return float("nan")
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * x)) / (n * total) - (n + 1) / n)


def l50_fraction(values) -> float:
    """Smallest number of the largest objects holding >= 50% of the total volume, divided by
    the number of objects (genome-assembly L50 applied to mito volumes)."""
    x = np.sort(np.asarray(values, dtype=float))[::-1]
    n = len(x)
    total = x.sum()
    if n == 0 or total <= 0:
        return float("nan")
    cum = np.cumsum(x)
    l50 = int(np.searchsorted(cum, total / 2.0) + 1)
    return l50 / n


def _cell_dir(root: Path, cell) -> Path:
    return Path(root) / cell.sample / f"cell{cell.cell_value}"


def load_object_tables(root: Path, cells) -> pd.DataFrame:
    """All cells' mito_features.tsv concatenated (config order), with condition and cell columns."""
    rows = []
    for c in cells:
        df = pd.read_csv(_cell_dir(root, c) / "mito_features.tsv", sep="\t")
        df["condition"] = c.condition
        df["cell"] = c.cell_id
        rows.append(df)
    return pd.concat(rows, ignore_index=True, sort=False)


def object_metric_cell_means(root: Path, cells) -> pd.DataFrame:
    """One row per cell: per-cell means of the object metrics (columns: condition, cell, metrics)."""
    raw = load_object_tables(root, cells)
    has_sph = raw["has_sphericity"] if "has_sphericity" in raw.columns else pd.Series(False, index=raw.index)
    sph_valid = has_sph.fillna(False).astype(bool) & raw["sphericity"].notna()
    means = raw.groupby(["condition", "cell"])[
        ["skeleton_length_um", "n_branches", "elongation", "volume_um3", "solidity",
         "elongation_index", "flatness_index"]
    ].mean()
    means["sphericity"] = raw[sph_valid].groupby(["condition", "cell"])["sphericity"].mean()
    return means[OBJECT_METRICS].reset_index()


def cell_level_table(root: Path, cells) -> pd.DataFrame:
    """One row per cell (config order): totals and means used by the cell-level comparison."""
    rows = []
    for c in cells:
        d = _cell_dir(root, c)
        features = pd.read_csv(d / "mito_features.tsv", sep="\t")
        summary = pd.read_csv(d / "cell_summary.tsv", sep="\t").iloc[0]
        rows.append({
            "condition": c.condition,
            "cell": c.cell_id,
            "total_mito_volume_um3": float(summary["total_mito_volume_um3"]),
            "n_objects": int(summary["n_objects"]),
            "total_skeleton_length_um": float(features["skeleton_length_um"].sum()),
            "mean_dist_to_nucleus_um": float(features["dist_to_nucleus_um"].mean()),
            "mean_dist_to_membrane_um": float(features["dist_to_membrane_um"].mean()),
            "mito_volume_fraction_cytoplasm": (
                float(summary["mito_volume_fraction_cytoplasm"])
                if "mito_volume_fraction_cytoplasm" in summary.index else np.nan),
        })
    return pd.DataFrame(rows)


def size_heterogeneity_table(root: Path, cells) -> pd.DataFrame:
    """One row per cell (config order): size-distribution heterogeneity of per-object volume."""
    rows = []
    for c in cells:
        d = _cell_dir(root, c)
        volumes = pd.read_csv(d / "mito_features.tsv", sep="\t")["volume_um3"].values.astype(float)
        total_volume = float(volumes.sum())
        top1 = float(pd.read_csv(d / "cell_summary.tsv", sep="\t").iloc[0]["top1_volume_fraction"])
        n_top5 = min(5, len(volumes))
        top5 = float(np.sort(volumes)[-n_top5:].sum() / total_volume) if total_volume > 0 else np.nan
        rows.append({
            "condition": c.condition,
            "cell": c.cell_id,
            "n_objects": len(volumes),
            "gini_volume": gini_coefficient(volumes),
            "top1_volume_fraction": top1,
            "top5_volume_fraction": top5,
            "l50_fraction": l50_fraction(volumes),
        })
    return pd.DataFrame(rows)


def run_tests(per_cell: pd.DataFrame, metrics, conditions) -> pd.DataFrame:
    """Exact permutation test for every metric and every pair of conditions (config order).

    Cells with a missing value for a metric are left out of that metric's test."""
    rows = []
    for metric in metrics:
        valid = per_cell[metric].notna().values
        vals = per_cell[metric].values[valid]
        labels = list(per_cell["condition"].values[valid])
        for a, b in itertools.combinations(conditions, 2):
            diff, p, n_perm = exact_permutation_test(vals, labels, a, b)
            rows.append({"metric": metric, "group_a": a, "group_b": b,
                         "n_cells_a": labels.count(a), "n_cells_b": labels.count(b),
                         "mean_a": float(np.mean([v for v, l in zip(vals, labels) if l == a])),
                         "mean_b": float(np.mean([v for v, l in zip(vals, labels) if l == b])),
                         "observed_diff": float(diff), "exact_p": float(p), "n_permutations": n_perm,
                         "min_attainable_p": min_attainable_p(labels.count(a), labels.count(b))})
    return pd.DataFrame(rows)
