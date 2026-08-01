"""
Export the per-condition "networkness" comparison (skeleton ramification bins,
aggregated by total skeleton length / branch count rather than object count)
as static PNGs, matching this project's existing plot conventions
(COND_COLOR, dpi=150, outputs/comparison/).

Uses TWO different data sources deliberately, not one -- see 2026-08-01
project_networkness_analysis memory for the full reasoning:
- The 3 BINNED ramification plots (by_length/by_branches/by_volume) stay on
  the ORIGINAL UNSPLIT outputs/*/cell*/mito_features.tsv, by original design
  (user's explicit call, 2026-07-29: even an imperfectly-split merged object
  still reflects real local mitochondrial density/complexity, so exact
  instance boundaries don't matter for a per-bin classification question).
- The 3 SINGLE-CONTINUOUS-SCORE plots (weighted_mean, high_only,
  size_weighted_volume) use the SPLIT outputs_skeleton_split_naivews tree
  instead (switched 2026-08-01) -- these are volume/mass-weighted averages,
  which a single unsplit giant network object can dominate almost by itself
  (confirmed: switching to split data cut networkness_weighted_mean's
  Control-BD diff from +112.8 to +5.1, and REVERSED size_weighted_volume's
  Control-vs-BMP4 direction entirely -- not just noise reduction, a real
  finding change). The bin-based question ("how much material sits at each
  complexity level") is fairly insensitive to exact split boundaries; a
  mass-weighted AVERAGE is not.

nmat2 (whole-image, no per-cell crop) is NOT part of any split tree -- no
whole-image naive-watershed code exists -- so it's always read from the
original outputs/ regardless of which data source is in use.

See export_condition_comparison.py for the sibling radial/per-cell plots
this complements.
"""
import itertools
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).parent
UNSPLIT_DATA_ROOT = ROOT / os.environ.get("MITO_NETWORKNESS_DATA_ROOT", "outputs")
SPLIT_DATA_ROOT = ROOT / os.environ.get("MITO_NETWORKNESS_SPLIT_DATA_ROOT", "outputs_skeleton_split_naivews")
COMPARISON_DIR = Path(os.environ.get("MITO_NETWORKNESS_OUTPUT_DIR", str(ROOT / "outputs" / "comparison")))
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}
CONDITIONS = ["Control", "BD", "BMP4"]
BINS = ["Unramified\n(1)", "Low\n(2-5)", "Mid\n(6-15)", "High\n(16+)"]

# path relative to DATA_ROOT -> (condition, cell label)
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
# always the original (unsplit) whole-image file -- no split tree has one
NMAT2_PATH = ROOT / "outputs" / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"


def load_all(data_root):
    """Load every mito_features.tsv in FILE_MAP (from data_root) plus the
    always-original nmat2 whole-image file, tagged with condition/cell, with
    n_branches NaN (the nmat2 file's older schema, no has_skeleton column)
    filled to 0 -- same "no skeleton extracted" case as the explicit 0s in
    the other files, just encoded differently there."""
    rows = []
    for rel_path, (cond, cell) in FILE_MAP.items():
        df = pd.read_csv(data_root / rel_path, sep="\t")
        df["n_branches"] = df["n_branches"].fillna(0)
        df["condition"] = cond
        df["cell"] = cell
        rows.append(df)
    df = pd.read_csv(NMAT2_PATH, sep="\t")
    df["n_branches"] = df["n_branches"].fillna(0)
    df["condition"] = "Control"
    df["cell"] = "nmat2 (whole image, unsplit)"
    rows.append(df)
    return pd.concat(rows, ignore_index=True)


def bin_by_branches_incl_zero(n_branches):
    """4 explicit bins via np.select (not pd.cut) so the 0-branches edge case
    -- silently dropped by pd.cut's default left-exclusive interval, see
    2026-07-28 session notes -- can't recur by construction. 0 (no skeleton
    could be extracted) is merged into "unramified" rather than its own bin
    -- both are "not networked," just differ in whether skan found anything."""
    conditions = [
        n_branches <= 1,
        (n_branches >= 2) & (n_branches <= 5),
        (n_branches >= 6) & (n_branches <= 15),
        n_branches >= 16,
    ]
    choices = ["0-1 (unramified)", "2-5 (low)", "6-15 (mid)", "16+ (high)"]
    return np.select(conditions, choices, default="?")

# skeleton_length_um / n_branches / volume_um3 sums per bin, per cell --
# computed dynamically from whatever data root is passed in (previously these
# 2 were hand-transcribed constants matching only the original pre-split data
# -- switching DATA_ROOT had no effect on them, only on the volume plot
# further down. Fixed 2026-07-29 when recomputing against the naive-watershed
# split tree: all 3 metrics now come from the same load, always consistent
# with each other and with whatever data source is configured.
raw_unsplit = load_all(UNSPLIT_DATA_ROOT)
raw_unsplit["branch_bin"] = bin_by_branches_incl_zero(raw_unsplit["n_branches"].values)
raw_split = load_all(SPLIT_DATA_ROOT)
raw_split["branch_bin"] = bin_by_branches_incl_zero(raw_split["n_branches"].values)
_BIN_ORDER = ["0-1 (unramified)", "2-5 (low)", "6-15 (mid)", "16+ (high)"]
_CELL_ORDER = list(FILE_MAP.values())  # (condition, cell) in FILE_MAP's own order, nmat2 appended after


def _sums_by_cell(raw_df, value_col):
    out = {cond: {} for cond in CONDITIONS}
    for (cond, cell), g in raw_df.groupby(["condition", "cell"]):
        sums = g.groupby("branch_bin")[value_col].sum().reindex(_BIN_ORDER, fill_value=0.0)
        out[cond][cell] = sums.tolist()
    # stable display order: FILE_MAP's own order per condition, nmat2 last for Control
    for cond in CONDITIONS:
        order = [cell for c, cell in _CELL_ORDER if c == cond]
        if cond == "Control":
            order = order + ["nmat2 (whole image, unsplit)"]
        out[cond] = {k: out[cond][k] for k in order if k in out[cond]}
    return out


# BINNED plots: unsplit, by original design (see module docstring).
LENGTH_BY_CELL = _sums_by_cell(raw_unsplit, "skeleton_length_um")
BRANCHES_BY_CELL = _sums_by_cell(raw_unsplit, "n_branches")


def per_cell_fractions(by_cell):
    """{condition: array of shape (n_cells, 4)} of each cell's own %-per-bin."""
    out = {}
    for cond, cells in by_cell.items():
        arr = np.array(list(cells.values()), dtype=float)
        fracs = 100 * arr / arr.sum(axis=1, keepdims=True)
        out[cond] = fracs
    return out


def pairwise_stats(fracs, bin_labels, plot_name):
    """Welch's t-test (unequal-variance, doesn't assume equal spread across
    conditions) for every condition pair, per bin. At n=3/group this has very
    little power -- printed for transparency and used for significance
    brackets, but treat absence of significance as "underpowered to tell,"
    not "no difference." Returns {bin_index: {(condA, condB): p_value}}."""
    pairs = list(itertools.combinations(CONDITIONS, 2))
    result = {}
    print(f"\n--- pairwise Welch's t-test, {plot_name} (n=3/condition -- underpowered, read p-values not just stars) ---")
    for bi, label in enumerate(bin_labels):
        result[bi] = {}
        clean_label = label.replace("\n", " ")
        for a, b in pairs:
            t, p = stats.ttest_ind(fracs[a][:, bi], fracs[b][:, bi], equal_var=False)
            result[bi][(a, b)] = p
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"  {clean_label:20s} {a:8s} vs {b:6s}  p={p:.3f}  {star}")
    return result


def plot_networkness(by_cell, ylabel, title, fname, bin_labels=BINS, footnote=None):
    fracs = per_cell_fractions(by_cell)
    means = {c: fracs[c].mean(axis=0) for c in CONDITIONS}
    sds = {c: fracs[c].std(axis=0, ddof=1) for c in CONDITIONS}
    pvals = pairwise_stats(fracs, bin_labels, fname)

    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    n_cond = len(CONDITIONS)
    group_w = 0.72
    bar_w = group_w / n_cond
    x = np.arange(len(bin_labels))
    bar_x = {}  # condition -> array of bar-center x per bin

    for ci, cond in enumerate(CONDITIONS):
        offset = (ci - (n_cond - 1) / 2) * bar_w
        bx = x + offset
        bar_x[cond] = bx
        ax.bar(
            bx, means[cond], width=bar_w * 0.92, color=COND_COLOR[cond],
            label=f"{cond} (n={fracs[cond].shape[0]})", zorder=2,
        )
        ax.errorbar(
            bx, means[cond], yerr=sds[cond], fmt="none",
            ecolor="black", elinewidth=1.2, capsize=3, capthick=1.2, zorder=3,
        )
        # individual per-cell dots
        for row in fracs[cond]:
            ax.scatter(bx, row, s=22, facecolors="white", edgecolors="black",
                       linewidths=0.9, zorder=4, alpha=0.85)

    bar_top = max(m.max() + s.max() for m, s in zip(means.values(), sds.values()))
    # significance brackets: only pairs with p<0.05, stacked per bin so they
    # don't overlap when a bin has more than one significant pair.
    step = bar_top * 0.09
    for bi in range(len(bin_labels)):
        level = 0
        for (a, b), p in pvals[bi].items():
            if p >= 0.05:
                continue
            level += 1
            y = bar_top * 1.06 + level * step
            x1, x2 = bar_x[a][bi], bar_x[b][bi]
            ax.plot([x1, x1, x2, x2], [y, y + step * 0.18, y + step * 0.18, y], color="black", linewidth=1.0, zorder=5)
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*"
            ax.text((x1 + x2) / 2, y + step * 0.22, star, ha="center", va="bottom", fontsize=11, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    max_level = max((sum(1 for p in pvals[bi].values() if p < 0.05) for bi in range(len(bin_labels))), default=0)
    ax.set_ylim(0, bar_top * 1.08 + (max_level + 1) * step)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    if footnote is None:
        footnote = (
            "Bins by n_branches per object (skan skeleton branch count) -- unramified: 1, low: 2-5, mid: 6-15, high: 16+. "
            "skan always reports >=1 branch for any skeletonizable object, so 1 is the natural floor, not an arbitrary cutoff. "
            "Bars/dots are the % each bin contributes to that cell's own total (not raw object count); error bars = SD across cells (n=3)."
        )
    footnote += " Brackets: Welch's t-test *p<0.05 **p<0.01 ***p<0.001, n=3/condition -- underpowered, absence of a bracket means untested-for, not \"no difference.\""
    fig.text(0.01, -0.02, footnote, fontsize=7.5, color="#555555", ha="left", va="top", wrap=True)
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}")


plot_networkness(
    LENGTH_BY_CELL,
    ylabel="% of total skeleton length",
    title="Mitochondrial networkness by condition\n(ramification bins, aggregated by skeleton length)",
    fname="networkness_by_length.png",
)
plot_networkness(
    BRANCHES_BY_CELL,
    ylabel="% of total branch count",
    title="Mitochondrial networkness by condition\n(ramification bins, aggregated by branch count)",
    fname="networkness_by_branches.png",
)

# --- Alternative: aggregate by volume_um3, which actually includes the
# n_branches==0 / NaN objects (unlike length/branches, where they contribute
# 0 either way -- see bin_by_branches_incl_zero's docstring). Unsplit, same
# design rationale as LENGTH_BY_CELL/BRANCHES_BY_CELL above. ---
VOL_BINS = ["Unramified\n(0-1)", "Low\n(2-5)", "Mid\n(6-15)", "High\n(16+)"]
VOLUME_BY_CELL = _sums_by_cell(raw_unsplit, "volume_um3")
# SPLIT version, used only by HIGH_ONLY_BY_CELL below -- that metric is a
# mass-weighted proportion, same vulnerability to a single unsplit giant
# object as WEIGHTED_BY_CELL/SIZE_WEIGHTED_VOLUME_BY_CELL (see module
# docstring), so it needs split data even though this sibling BINNED plot
# stays unsplit.
VOLUME_BY_CELL_SPLIT = _sums_by_cell(raw_split, "volume_um3")

n_zero = int((raw_unsplit["n_branches"] == 0).sum())
plot_networkness(
    VOLUME_BY_CELL,
    ylabel="% of total mito volume",
    title="Mitochondrial networkness by condition\n(ramification bins, aggregated by volume, incl. n_branches=0)",
    fname="networkness_by_volume.png",
    bin_labels=VOL_BINS,
    footnote=(
        f"Bins by n_branches per object -- unramified (0-1) now correctly includes the {n_zero} objects with no "
        "extractable skeleton, merged in rather than a separate bin (both are simply \"not networked\"); this matters "
        "here, unlike the length/branch-aggregated plots, since a 0-branch object still has real volume. "
        "2-5: low, 6-15: mid, 16+: high. Bars/dots are the % each bin contributes to that cell's own total mito VOLUME "
        "(not skeleton length or object count); error bars = SD across cells (n=3)."
    ),
)


# ---------------------------------------------------------------------------
# Non-binned alternatives, per user request:
#   (1) a single continuous per-cell score (volume-weighted mean n_branches)
#       -- no cutoffs at all, avoids the boundary-sensitivity issue found in
#       nbmp_tom20_3 (top object at exactly 16 branches -- right on the old
#       cutoff) vs bn_3 (genuinely low, max 9 branches, not a boundary case).
#   (2) the SAME bin definitions as above, but collapsed to one proportion
#       ("% high" vs everything else) instead of 4 bins that must sum to
#       100% -- removes the compositional-data closure constraint (the 4
#       bins aren't statistically independent since they're forced to sum to
#       a fixed total) while keeping the exact same "high" definition.
# ---------------------------------------------------------------------------

def per_cell_single_metric(by_cell_value):
    """{condition: 1D array of shape (n_cells,)}."""
    return {c: np.array(list(cells.values()), dtype=float) for c, cells in by_cell_value.items()}


def _exact_permutation_test(cell_values, cell_labels, group_a, group_b):
    """Same exact cell-level permutation test used throughout this project's
    other stats scripts (export_permutation_stats.py, export_cell_level_
    comparison.py, export_instance_stats_comparison.py) -- permutes the
    condition LABEL per cell, enumerates every relabeling preserving group
    sizes. Chosen over a Bayesian hierarchical GLM here deliberately: these
    are already ONE aggregate number per cell (a weighted mean collapsing
    every object in that cell), so there's no remaining per-object structure
    for a hierarchical random-intercept model to use -- same reasoning
    already applied to export_cell_level_comparison.py's metrics (see
    project_networkness_analysis memory, "is bayesian the right call here" ->
    no). The permutation test is the right and sufficient tool for a
    single-number-per-cell metric."""
    positions_a = [i for i, l in enumerate(cell_labels) if l == group_a]
    positions_b = [i for i, l in enumerate(cell_labels) if l == group_b]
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


def plot_single_metric(by_cell_value, ylabel, title, fname, footnote, hline=None):
    vals = per_cell_single_metric(by_cell_value)
    means = {c: vals[c].mean() for c in CONDITIONS}
    sds = {c: vals[c].std(ddof=1) for c in CONDITIONS}

    all_vals = np.concatenate([vals[c] for c in CONDITIONS])
    all_conds = [c for c in CONDITIONS for _ in vals[c]]
    pairs = list(itertools.combinations(CONDITIONS, 2))
    print(f"\n--- exact cell-level permutation test, {fname} (n=3/condition) ---")
    pvals = {}
    for a, b in pairs:
        diff, p, n_perm = _exact_permutation_test(all_vals, all_conds, a, b)
        pvals[(a, b)] = p
        at_floor = abs(p - 0.10) < 1e-9
        label = "FLOOR" if at_floor else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")
        print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f} {label}  (n_permutations={n_perm})")

    fig, ax = plt.subplots(figsize=(5.5, 5.8))
    x = np.arange(len(CONDITIONS))
    for ci, cond in enumerate(CONDITIONS):
        ax.bar(x[ci], means[cond], width=0.6, color=COND_COLOR[cond], zorder=2)
        ax.errorbar(x[ci], means[cond], yerr=sds[cond], fmt="none", ecolor="black",
                    elinewidth=1.2, capsize=4, capthick=1.2, zorder=3)
        ax.scatter(np.full(len(vals[cond]), x[ci]), vals[cond], s=26, facecolors="white",
                   edgecolors="black", linewidths=0.9, zorder=4, alpha=0.85)

    if hline is not None:
        ax.axhline(hline, color="#999999", linewidth=1, linestyle="--", zorder=1)

    bar_top = max(means[c] + sds[c] for c in CONDITIONS)
    step = bar_top * 0.09
    level = 0
    for (a, b), p in pvals.items():
        at_floor = abs(p - 0.10) < 1e-9
        if p >= 0.05 and not at_floor:
            continue
        level += 1
        y = bar_top * 1.06 + level * step
        x1, x2 = x[CONDITIONS.index(a)], x[CONDITIONS.index(b)]
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.18, y + step * 0.18, y], color="black", linewidth=1.0, zorder=5)
        label = "† (floor)" if at_floor else ("***" if p < 0.001 else "**" if p < 0.01 else "*")
        ax.text((x1 + x2) / 2, y + step * 0.22, label, ha="center", va="bottom", fontsize=9, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={len(vals[c])})" for c in CONDITIONS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    max_level = sum(1 for p in pvals.values() if p < 0.05 or abs(p - 0.10) < 1e-9)
    ax.set_ylim(0, bar_top * 1.08 + (max_level + 1) * step)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    footnote += (" Exact cell-level permutation test (C(6,3)=20 permutations per pair), n=3/condition. "
                 "† (floor) = p=0.10, the best this test can report at this n -- complete separation, not weak "
                 "evidence. *p<0.05 **p<0.01 ***p<0.001, absence of a bracket means untested-for, not \"no difference.\"")
    fig.text(0.02, -0.03, footnote, fontsize=7.5, color="#555555", ha="left", va="top", wrap=True)
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}")


# (1) volume-weighted mean n_branches per cell -- one continuous number,
# no cutoff at all. SPLIT data (switched 2026-08-01, was unsplit) -- a
# mass-weighted average is exactly the shape of metric a single unsplit
# giant network object can dominate almost single-handedly; see module
# docstring for the confirmed before/after numbers.
weighted = (
    raw_split.groupby(["condition", "cell"])
    .apply(lambda g: np.average(g["n_branches"], weights=g["volume_um3"]), include_groups=False)
    .reset_index(name="w")
)
WEIGHTED_BY_CELL = {
    cond: dict(zip(weighted[weighted.condition == cond]["cell"], weighted[weighted.condition == cond]["w"]))
    for cond in CONDITIONS
}
for cond in CONDITIONS:  # preserve display order used elsewhere
    order = list(LENGTH_BY_CELL[cond].keys())
    WEIGHTED_BY_CELL[cond] = {k: WEIGHTED_BY_CELL[cond][k] for k in order}

plot_single_metric(
    WEIGHTED_BY_CELL,
    ylabel="Volume-weighted mean n_branches",
    title="Mitochondrial networkness by condition\n(single continuous score, no bin cutoffs -- split labels)",
    fname="networkness_weighted_mean.png",
    footnote=(
        "Per cell: sum(volume_i * n_branches_i) / sum(volume_i) across every object incl. n_branches=0 (naive "
        "watershed split labels, min_dist=0.5um) -- each object's ramification weighted by how much material it "
        "represents, no arbitrary tier cutoffs at all."
    ),
)

# (2) same "high" definition as the volume-binned plot, but as ONE proportion
# (high vs everything else) instead of 4 bins forced to sum to 100%. SPLIT
# data (switched 2026-08-01, was unsplit, via VOLUME_BY_CELL_SPLIT rather
# than the sibling by_volume plot's VOLUME_BY_CELL) -- same
# mass-weighted-proportion vulnerability as (1), see module docstring.
# NOTE: VOLUME_BY_CELL_SPLIT holds raw absolute um3 sums per bin, not
# fractions -- must divide by that cell's own total here, or this silently
# plots absolute volume mislabeled as a percentage (caught before shipping
# on the original unsplit version: the resulting bars looked numerically
# plausible as %, ~4-14, but didn't match the 4-bin plot's already-reported
# 52/20/25% for the same "high" definition).
HIGH_ONLY_BY_CELL = {
    cond: {
        cell: 100 * VOLUME_BY_CELL_SPLIT[cond][cell][-1] / sum(VOLUME_BY_CELL_SPLIT[cond][cell])
        for cell in VOLUME_BY_CELL_SPLIT[cond]
    }
    for cond in CONDITIONS
}
plot_single_metric(
    HIGH_ONLY_BY_CELL,
    ylabel="% of total mito volume in high-ramification (16+) objects",
    title="Mitochondrial networkness by condition\n(single proportion, not compositional bins -- split labels)",
    fname="networkness_high_only.png",
    footnote=(
        "Same 16+ branch definition and volume aggregation as the by_volume 4-bin plot, but on SPLIT labels (naive "
        "watershed, min_dist=0.5um -- the 4-bin sibling plot stays unsplit by design, see module docstring) and "
        "tested alone (high vs everything else) instead of as one of 4 bins that must sum to 100% per cell -- avoids "
        "the compositional-data independence problem of testing correlated proportions."
    ),
)

# (3) size-weighted mean volume per cell -- the volume analogue of (1)'s
# volume-weighted mean n_branches, per user request (2026-08-01). Per cell:
# sum(volume_i^2) / sum(volume_i) = np.average(volume, weights=volume) --
# NOT the same as the plain per-object mean volume already tested elsewhere
# (export_permutation_stats.py's volume_um3, no signal found there). The
# plain mean weights every OBJECT equally; this weights every UNIT OF MASS
# equally -- "if you picked one random unit of mitochondrial volume in this
# cell, how big is the object it's part of, on average". A condition whose
# mass sits mostly in a few giant objects scores much higher here than one
# with the same total mass spread over many small objects, even if their
# plain per-object mean volumes are identical. Same "no arbitrary cutoff"
# spirit as (1) and (2) -- a continuous alternative to top1_volume_fraction
# (already in cell_summary.tsv) without picking an arbitrary "top-N" cutoff.
# SPLIT data (switched 2026-08-01, was unsplit at introduction) -- this is
# THE most single-object-sensitive metric of the three, confirmed: switching
# to split data didn't just shrink the effect size, it REVERSED the
# Control-vs-BMP4 direction entirely (see module docstring).
size_weighted = (
    raw_split.groupby(["condition", "cell"])
    .apply(lambda g: np.average(g["volume_um3"], weights=g["volume_um3"]), include_groups=False)
    .reset_index(name="w")
)
SIZE_WEIGHTED_VOLUME_BY_CELL = {
    cond: dict(zip(size_weighted[size_weighted.condition == cond]["cell"], size_weighted[size_weighted.condition == cond]["w"]))
    for cond in CONDITIONS
}
for cond in CONDITIONS:  # preserve display order used elsewhere
    order = list(LENGTH_BY_CELL[cond].keys())
    SIZE_WEIGHTED_VOLUME_BY_CELL[cond] = {k: SIZE_WEIGHTED_VOLUME_BY_CELL[cond][k] for k in order}

plot_single_metric(
    SIZE_WEIGHTED_VOLUME_BY_CELL,
    ylabel="Size-weighted mean volume (um3)",
    title="Mitochondrial mass concentration by condition\n(single continuous score, no bin cutoffs -- split labels)",
    fname="networkness_size_weighted_volume.png",
    footnote=(
        "Per cell: sum(volume_i^2) / sum(volume_i) on naive watershed split labels (min_dist=0.5um) -- the object "
        "size experienced by a random UNIT OF MASS, not by a random object (that's the plain per-object mean volume, "
        "tested separately, no signal found). High when mass is concentrated in a few large objects; low when the "
        "same total mass is spread over many small ones. No arbitrary top-N cutoff, unlike top1_volume_fraction."
    ),
)
