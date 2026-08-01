"""
Per-instance skeleton/shape statistic comparison across conditions, built on
SPLIT instance labels (naive watershed, min_dist=0.5um) rather than the
original merged objects -- now that large network objects are actually
separated, per-object stats (skeleton length, branch count, elongation,
sphericity, volume) reflect individual mitochondria more fairly than they
did on the original data, where some "objects" were secretly several
mitochondria of very different true sizes lumped into one inflated number.

Complementary to export_networkness_comparison.py (which aggregates by
ramification bin, not per-object identity) -- this asks "what does a
typical individual mitochondrion look like per condition" instead of "how
much material sits at each complexity level."

Statistical framing matches the networkness analysis: per-CELL summary
(mean across that cell's own objects -- median collapses to a trivial
constant for heavily right-skewed metrics like n_branches, see
per_cell_means()'s docstring) is the unit of comparison (n=3 cells/condition)
-- testing on raw per-object rows would pseudo-replicate (objects within one
cell aren't independent samples of the condition). Per-object distributions
are still shown (scatter) for qualitative richness, just not used directly
for significance.

Significance annotation uses the exact cell-level permutation test (same
`exact_permutation_test` as `export_permutation_stats.py`/
`export_cell_level_comparison.py`), NOT Welch's t-test -- an earlier version
of this script used Welch's t, which gave a visually inconsistent picture
against the permutation/Bayesian numbers actually being reported elsewhere
(e.g. sphericity showed no stars via Welch's t even though the permutation
test hits its floor -- p=0.10 -- for both Control comparisons; caught by the
user comparing the plot against the reported numbers). See
project_stats_methodology_smalln memory for why the permutation test (not
Welch's t) is the project's standing "proper" model-free significance check
for this n=3/condition hierarchical data. Floor-level results (p=0.10 for
this 3-vs-3 design -- the best this exact test can ever report, see that
memory for why) are marked with a dagger, not a star, matching
`export_cell_level_comparison.py`'s convention.
"""
import itertools
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent
DATA_ROOT = ROOT / os.environ.get("MITO_NETWORKNESS_DATA_ROOT", "outputs_skeleton_split_naivews")
COMPARISON_DIR = Path(os.environ.get("MITO_NETWORKNESS_OUTPUT_DIR", str(ROOT / "outputs_skeleton_split_naivews" / "comparison")))
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}
CONDITIONS = ["Control", "BD", "BMP4"]

FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2/mito_features.tsv": ("Control", "nmat cell2"),
    "bn_nhsesterstarred_tom20488_1_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_1"),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_2"),
    "bn_nhsesterstarred_tom20488_3_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_3"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_3"),
}
# whole-image, no per-cell crop -- not covered by naive-watershed splitting
# (no whole-image code path exists), so always the original unsplit file.
NMAT2_PATH = ROOT / "outputs" / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"

METRICS = [
    ("skeleton_length_um", "Skeleton length (um)", False),
    ("n_branches", "Branch count", False),
    ("elongation", "Elongation (major/minor axis -- superseded, see elongation_index)", False),
    ("sphericity", "Sphericity", False),
    ("volume_um3", "Volume (um3)", False),  # was log-scale for the raw scatter's skew; not needed for a bar-of-means
    ("solidity", "Solidity", False),
    ("elongation_index", "Elongation index (major/middle axis)", False),
    ("flatness_index", "Flatness index (middle/minor axis)", False),
]


def load_all():
    rows = []
    for rel_path, (cond, cell) in FILE_MAP.items():
        df = pd.read_csv(DATA_ROOT / rel_path, sep="\t")
        df["condition"] = cond
        df["cell"] = cell
        rows.append(df)
    df = pd.read_csv(NMAT2_PATH, sep="\t")
    df["condition"] = "Control"
    df["cell"] = "nmat2 (whole image, unsplit)"
    rows.append(df)
    all_df = pd.concat(rows, ignore_index=True, sort=False)
    # has_sphericity / has_skeleton mark objects where that specific metric
    # couldn't be computed (too small, degenerate mesh, etc.) -- exclude
    # from THAT metric's distribution rather than let a placeholder 0 skew it.
    return all_df


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Same exact cell-level permutation test as export_permutation_stats.py/
    export_cell_level_comparison.py -- permutes the condition LABEL assigned
    to each CELL (not object), enumerating every distinct relabeling that
    preserves group sizes. Exact p-value, zero Monte Carlo error, no
    distributional assumption -- the project's standing model-free
    significance check (see project_stats_methodology_smalln memory)."""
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
    p = np.mean(np.abs(diffs) >= np.abs(observed_diff) - 1e-12)
    return observed_diff, p, len(diffs)


def per_cell_means(df, metric_col, valid_mask=None):
    """Per-cell MEAN, not median -- most of these metrics (skeleton length,
    branch count) are heavily right-skewed (~74% of objects are unramified
    with n_branches==1 across the whole dataset), so the per-cell MEDIAN
    collapses to the same trivial value (1.0) in every cell regardless of
    condition, producing a degenerate p=nan test (0 variance both sides).
    Caught in a pre-launch dry-run against the complete original dataset,
    fixed before this was ever run unattended against the split data. Mean
    is pulled by the tail, which is exactly the part that actually differs
    between conditions."""
    d = df if valid_mask is None else df[valid_mask]
    m = d.groupby(["condition", "cell"])[metric_col].mean()
    out = {cond: {} for cond in CONDITIONS}
    for (cond, cell), v in m.items():
        out[cond][cell] = v
    return out


def plot_metric(df, metric_col, ylabel, log_scale, fname):
    valid_mask = None
    if metric_col == "skeleton_length_um" and "has_skeleton" in df.columns:
        valid_mask = df["has_skeleton"].astype(bool)
    elif metric_col == "sphericity" and "has_sphericity" in df.columns:
        valid_mask = df["has_sphericity"].astype(bool)

    cell_means = per_cell_means(df, metric_col, valid_mask)
    cond_arrays = {c: np.array(list(cell_means[c].values()), dtype=float) for c in CONDITIONS}
    cond_means = {c: np.nanmean(cond_arrays[c]) for c in CONDITIONS}
    cond_sds = {c: np.nanstd(cond_arrays[c], ddof=1) for c in CONDITIONS}

    # Flatten to (value, condition) pairs for the permutation test, dropping
    # any NaN cell (a cell can legitimately have zero valid objects for a
    # metric, e.g. sphericity failing for every object in one small cell) --
    # this drops that one cell's condition to n=2 for THIS metric only,
    # noted explicitly rather than silently propagating NaN.
    all_vals, all_conds = [], []
    for c in CONDITIONS:
        for v in cond_arrays[c]:
            if not np.isnan(v):
                all_vals.append(v)
                all_conds.append(c)
    n_missing = sum(len(cond_arrays[c]) for c in CONDITIONS) - len(all_vals)

    pairs = list(itertools.combinations(CONDITIONS, 2))
    pvals = {}
    n_note = f"  (n={len(all_vals)}/{sum(len(cond_arrays[c]) for c in CONDITIONS)} cells)" if n_missing else ""
    print(f"\n--- {metric_col}: exact cell-level permutation test (n=3/condition){n_note} ---")
    for a, b in pairs:
        diff, p, n_perm = exact_permutation_test(all_vals, all_conds, a, b)
        pvals[(a, b)] = p
        at_floor = abs(p - 0.10) < 1e-9
        label = "FLOOR" if at_floor else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")
        print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f} {label}  (n_permutations={n_perm})  "
              f"(cell means: {a}={cond_arrays[a].round(3).tolist()} {b}={cond_arrays[b].round(3).tolist()})")

    # Plain bar chart -- condition mean (of the 3 per-cell means) with SD
    # error bars, plus the 3 per-cell means as dots. Dropped the raw
    # per-object scatter cloud (hundreds of points per condition) that was
    # here before -- user feedback: "confusing for all the dots in that huge
    # range... a typical barplot could be easier to interpret." The per-cell
    # dots are kept since they ARE the statistical unit, just no longer
    # buried under the full per-object cloud.
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    x = np.arange(len(CONDITIONS))
    for ci, cond in enumerate(CONDITIONS):
        ax.bar(x[ci], cond_means[cond], width=0.6, color=COND_COLOR[cond], alpha=0.85, zorder=2)
        ax.errorbar(x[ci], cond_means[cond], yerr=cond_sds[cond], fmt="none",
                    ecolor="black", elinewidth=1.4, capsize=5, capthick=1.4, zorder=3)
        med_vals = list(cell_means[cond].values())
        ax.scatter(np.full(len(med_vals), x[ci]), med_vals, s=55, facecolors="white",
                   edgecolors="black", linewidths=1.3, zorder=4)

    # top of the tallest bar+errorbar (or per-cell dot, if that's higher) --
    # NOT the raw per-object max, which can be a huge outlier far above
    # anything actually drawn now that the per-object cloud is gone.
    bar_top = max(
        max(cond_means[c] + cond_sds[c], max(cell_means[c].values(), default=0)) for c in CONDITIONS
    )
    step = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.07
    level = 0
    for (a, b), p in pvals.items():
        at_floor = abs(p - 0.10) < 1e-9
        if p >= 0.05 and not at_floor:
            continue
        level += 1
        y = bar_top + level * step
        x1, x2 = x[CONDITIONS.index(a)], x[CONDITIONS.index(b)]
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.15, y + step * 0.15, y],
                color="black", linewidth=1.0, zorder=6)
        label = "† (floor)" if at_floor else ("***" if p < 0.001 else "**" if p < 0.01 else "*")
        ax.text((x1 + x2) / 2, y + step * 0.18, label, ha="center", va="bottom", fontsize=9, zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n=3 cells)" for c in CONDITIONS])
    ax.set_ylabel(ylabel)
    ax.set_title(f"Per-instance {ylabel} by condition\n(split labels -- naive watershed, min_dist=0.5um)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.text(
        0.02, -0.03,
        "Bar height: mean of the 3 per-cell means. Open circles: each cell's own mean "
        "(the actual statistical unit, n=3/condition). Error bars: SD across cell means. "
        "Exact cell-level permutation test (C(6,3)=20 permutations per pair), NOT run on raw "
        "per-object rows (would pseudo-replicate: objects within one cell aren't independent "
        "samples of the condition). † (floor) = p=0.10, the best this test can report at this "
        "n -- complete separation, not weak evidence. *p<0.05 **p<0.01 ***p<0.001.",
        fontsize=7.5, color="#555555", ha="left", va="top", wrap=True,
    )
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}")


def _main():
    df = load_all()
    print(f"Loaded {len(df)} objects across {df['cell'].nunique()} cells, data root: {DATA_ROOT}")
    for metric_col, ylabel, log_scale in METRICS:
        if metric_col not in df.columns:
            print(f"SKIP {metric_col}: column not present")
            continue
        try:
            plot_metric(df, metric_col, ylabel, log_scale, f"instance_{metric_col}_comparison.png")
        except Exception as e:
            print(f"ERROR on {metric_col}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
    print("\nALL DONE")


if __name__ == "__main__":
    _main()
