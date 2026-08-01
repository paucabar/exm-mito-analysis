"""
Exact cell-level permutation test -- assumption-free sanity check against
export_mixedlm_stats.py's p-values, which the user correctly flagged as
suspiciously low given the true independent sample size is 8 cells (2/3/3
across conditions), not the ~1000+ objects the mixed model's Wald z-test
implicitly leans on. statsmodels' MixedLM doesn't apply a small-sample
degrees-of-freedom correction (Satterthwaite/Kenward-Roger, standard in R's
lmerTest) -- with only 8 groups, that z-test is known to be anti-conservative,
and we'd already seen the random-effects variance was hard to estimate
reliably (some optimizers collapsed to a degenerate zero-variance solution).

This test permutes the condition LABEL assigned to each CELL (not each
object) -- respects the true n=8-cells structure, no normality/asymptotic
assumption at all. With 2 Control / 3 BD / 3 BMP4, there are only
8! / (2! 3! 3!) = 560 distinct label arrangements -- small enough to
enumerate EXHAUSTIVELY, giving an exact p-value with zero Monte Carlo error,
not an approximation.

Test statistic: same per-cell MEAN used in export_instance_stats_comparison.py
(one number per cell), difference of condition means -- deliberately the
simplest possible statistic so this is a clean, transparent check, not
another model with its own assumptions to doubt.
"""
import itertools
import numpy as np
import pandas as pd
from pathlib import Path

DATA_ROOT = Path("outputs_skeleton_split_naivews")
FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat_cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2/mito_features.tsv": ("Control", "nmat_cell2"),
    "bn_nhsesterstarred_tom20488_1_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_1"),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_2"),
    "bn_nhsesterstarred_tom20488_3_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_3"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_3"),
}
# whole-image, no per-cell crop / no split -- always the original unsplit
# file. Omitting this drops Control to n=2 cells, which structurally caps
# this test's minimum p-value at 0.1 against Control regardless of effect
# size -- caught only after initially forgetting it (see project memory).
NMAT2_PATH = Path("outputs") / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"
METRICS = ["skeleton_length_um", "n_branches", "elongation", "sphericity", "volume_um3", "solidity",
           "elongation_index", "flatness_index"]


def load_cell_means():
    rows = []
    for rel, (cond, cell) in FILE_MAP.items():
        df = pd.read_csv(DATA_ROOT / rel, sep="\t")
        df["condition"] = cond
        df["cell"] = cell
        rows.append(df)
    df = pd.read_csv(NMAT2_PATH, sep="\t")
    df["condition"] = "Control"
    df["cell"] = "nmat2"
    rows.append(df)
    raw = pd.concat(rows, ignore_index=True, sort=False)
    # sphericity's has_sphericity==False rows are placeholder sphericity=0.0
    # for objects too small for a meaningful surface mesh (see utils.py's
    # compute_sphericity) -- excluded before averaging so they don't drag a
    # cell's mean down artificially, same masking already used in
    # export_instance_stats_comparison.py's per_cell_means(). nmat2 predates
    # the metrics overhaul entirely (no sphericity/has_sphericity column at
    # all) -- fillna(False) before the bool cast so its NaN rows are
    # excluded rather than raising or silently coercing to True, which
    # correctly drops Control to n=2 cells for sphericity ONLY (nmat_cell1,
    # nmat_cell2 -- nmat2 has no sphericity data to contribute).
    has_sph = raw["has_sphericity"] if "has_sphericity" in raw.columns else pd.Series(False, index=raw.index)
    sph_valid = has_sph.fillna(False).astype(bool) & raw["sphericity"].notna()
    # solidity/elongation_index/flatness_index have no placeholder-false
    # pattern (unlike sphericity/skeleton) -- if a source TSV ever lacked one
    # of these columns, pd.concat would NaN-fill it and plain groupby().mean()
    # (skipna) already gives that cell a NaN per-cell mean, correctly caught
    # by _main()'s existing NaN-drop logic below. As of the 2026-08-01
    # backfill (backfill_elongation_flatness.py), all 9 cells including
    # nmat2 have every column -- this is a safety net, not an active gap.
    means = raw.groupby(["condition", "cell"])[
        ["skeleton_length_um", "n_branches", "elongation", "volume_um3", "solidity",
         "elongation_index", "flatness_index"]
    ].mean()
    sph_means = raw[sph_valid].groupby(["condition", "cell"])["sphericity"].mean()
    means["sphericity"] = sph_means
    return means[METRICS]


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """cell_values: array of per-cell metric means, in a fixed cell order.
    true_labels: array of condition labels in that same order.
    Returns (observed_diff, exact_p_two_sided, n_permutations)."""
    positions_a = [i for i, l in enumerate(true_labels) if l == group_a]
    positions_b = [i for i, l in enumerate(true_labels) if l == group_b]
    n_a, n_b = len(positions_a), len(positions_b)
    ab_positions = positions_a + positions_b
    ab_values = np.array([cell_values[i] for i in ab_positions])

    observed_diff = np.mean([cell_values[i] for i in positions_a]) - np.mean([cell_values[i] for i in positions_b])

    # enumerate every way to choose which n_a of the (n_a+n_b) combined
    # positions are "group A" -- this IS every distinct relabeling that
    # preserves the original group sizes, exhaustive not sampled.
    diffs = []
    for combo in itertools.combinations(range(n_a + n_b), n_a):
        a_vals = ab_values[list(combo)]
        b_vals = np.delete(ab_values, list(combo))
        diffs.append(a_vals.mean() - b_vals.mean())
    diffs = np.array(diffs)
    n_perm = len(diffs)
    p = np.mean(np.abs(diffs) >= np.abs(observed_diff) - 1e-12)
    return observed_diff, p, n_perm


def _main():
    means = load_cell_means()
    cell_order = list(means.index.get_level_values("cell"))
    cond_order = list(means.index.get_level_values("condition"))
    print(f"{len(cell_order)} cells: {list(zip(cond_order, cell_order))}\n")

    for metric in METRICS:
        vals = means[metric].values
        # sphericity: nmat2 has no sphericity data at all (predates the
        # metrics overhaul) -- drop that one NaN cell rather than propagate
        # NaN into the whole test, dropping Control to n=2 for THIS metric
        # only (nmat_cell1, nmat_cell2).
        valid = ~np.isnan(vals)
        vals_m, cond_order_m = vals[valid], [c for c, v in zip(cond_order, valid) if v]
        n_note = "" if valid.all() else f"  (n={sum(valid)}/{len(valid)} cells -- {[c for c, v in zip(cell_order, valid) if not v]} missing this metric)"
        print(f"=== {metric} ==={n_note}")
        for a, b in [("Control", "BD"), ("Control", "BMP4"), ("BD", "BMP4")]:
            diff, p, n_perm = exact_permutation_test(vals_m, cond_order_m, a, b)
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f} {star}  (n_permutations={n_perm})")
        print()


if __name__ == "__main__":
    _main()
