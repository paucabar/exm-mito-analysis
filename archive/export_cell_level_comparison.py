"""
Cell-level (not per-instance) comparison: total mito volume, mito count, and
total skeleton length ("distance") per cell -- user's explicit request after
the per-instance-stats work ("what does a typical individual mitochondrion
look like"), to check a different, complementary question: how much total
mitochondrial mass/network length/count differs per CELL as a whole.
(mean_dist_to_nucleus_um/mean_dist_to_membrane_um kept too, from an initial
misreading of "distance" as distance-to-nucleus rather than total skeleton
length -- user corrected this; kept since dist_to_nucleus already showed a
real BD-vs-BMP4 floor result worth keeping on record.)
Explicitly expected to have LESS statistical power than the per-instance
work (still n=3 cells/condition, but no within-cell object-level averaging
cushions a single outlier cell the way a per-cell MEAN over 100+ objects
does) -- user asked to check anyway.

Same FILE_MAP / exact permutation test as export_permutation_stats.py, kept
in sync deliberately (floor = p=0.10 for a 3-vs-3 comparison, landing there
means complete separation -- see project_stats_methodology_smalln memory).
"""
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}
CONDITIONS = ["Control", "BD", "BMP4"]
DATA_ROOT = Path("outputs_final")
COMPARISON_DIR = DATA_ROOT / "comparison" / "morphology"
FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1": ("Control", "nmat_cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2": ("Control", "nmat_cell2"),
    "nmat_nhs_tom20_2_airyscanprocessing/cell1": ("Control", "nmat2"),
    "bn_nhsesterstarred_tom20488_1_airyscan_processing/cell1": ("BD", "bn_1"),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing/cell1": ("BD", "bn_2"),
    "bn_nhsesterstarred_tom20488_3_airyscan_processing/cell1": ("BD", "bn_3"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1": ("BMP4", "nbmp_tom20_3"),
}
METRICS = ["total_mito_volume_um3", "n_objects", "total_skeleton_length_um",
           "mean_dist_to_nucleus_um", "mean_dist_to_membrane_um",
           "mito_volume_fraction_cytoplasm"]


def load_cell_row(cell_dir: Path, condition: str, cell_label: str) -> dict:
    features = pd.read_csv(cell_dir / "mito_features.tsv", sep="\t")
    summary_path = cell_dir / "cell_summary.tsv"
    if summary_path.exists():
        # cell_summary.tsv's own n_objects/total_mito_volume_um3, computed by
        # the same pipeline that wrote mito_features.tsv -- trust it directly
        # rather than re-deriving, for the 8 per-cell samples that have one.
        summary = pd.read_csv(summary_path, sep="\t").iloc[0]
        total_volume = float(summary["total_mito_volume_um3"])
        n_objects = int(summary["n_objects"])
        # mito_volume_fraction_cytoplasm: total_mito_volume_um3 normalized by
        # (cell_volume_um3 - nucleus_volume_um3), added by
        # compute_cell_nucleus_volumes.py -- total_mito_volume_um3 alone is
        # confounded by overall cell size; cytoplasmic (not raw cell) volume
        # is the actual space available to mitochondria, since they can't
        # occupy the nucleus. NaN for any cell run before that script added
        # the column.
        mito_fraction_cytoplasm = (
            float(summary["mito_volume_fraction_cytoplasm"])
            if "mito_volume_fraction_cytoplasm" in summary.index else np.nan
        )
    else:
        # fallback if cell_summary.tsv is ever missing -- derive directly
        # from mito_features.tsv instead.
        total_volume = float(features["volume_um3"].sum())
        n_objects = len(features)
        mito_fraction_cytoplasm = np.nan
    return {
        "condition": condition,
        "cell": cell_label,
        "total_mito_volume_um3": total_volume,
        "n_objects": n_objects,
        "total_skeleton_length_um": float(features["skeleton_length_um"].sum()),
        "mean_dist_to_nucleus_um": float(features["dist_to_nucleus_um"].mean()),
        "mean_dist_to_membrane_um": float(features["dist_to_membrane_um"].mean())
            if "dist_to_membrane_um" in features.columns else np.nan,
        "mito_volume_fraction_cytoplasm": mito_fraction_cytoplasm,
    }


def load_all() -> pd.DataFrame:
    rows = []
    for rel, (cond, cell) in FILE_MAP.items():
        rows.append(load_cell_row(DATA_ROOT / rel, cond, cell))
    return pd.DataFrame(rows)


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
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


PLOT_METRICS = {
    # metric_col -> ylabel. Originally only the 3 metrics with at least one
    # AT-FLOOR (p=0.10, complete separation) pairwise result -- user asked
    # for plots of "features with signal", not all tested. mito_volume_
    # fraction_cytoplasm added unconditionally (2026-08-19) since it's a new
    # measurement the user explicitly asked to see plotted, signal or not.
    "total_mito_volume_um3": "Total mito volume per cell (um3)",
    "n_objects": "Mito count per cell",
    "mean_dist_to_nucleus_um": "Mean distance to nucleus per cell (um)",
    "total_skeleton_length_um": "Total skeleton length per cell (um)",
    "mito_volume_fraction_cytoplasm": "Mito volume fraction of cytoplasm (cell − nucleus)",
}


def plot_metric(df, metric_col, ylabel, pvals, fname):
    """Same bar+SD+per-cell-dot style as export_instance_stats_comparison.py
    (user preferred this over a raw scatter cloud). Floor-level exact
    permutation results (p=0.10 for this 3-vs-3 design) are marked with a
    dagger, not a star -- they never cross the conventional p<0.05 threshold
    by construction (see project_stats_methodology_smalln memory), but they
    ARE the strongest signal this test can show, so they still get flagged.
    """
    cond_arrays = {c: df.loc[df["condition"] == c, metric_col].values.astype(float) for c in CONDITIONS}
    cond_means = {c: np.nanmean(cond_arrays[c]) for c in CONDITIONS}
    cond_sds = {c: np.nanstd(cond_arrays[c], ddof=1) for c in CONDITIONS}
    cell_labels = {c: df.loc[df["condition"] == c, "cell"].tolist() for c in CONDITIONS}

    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    x = np.arange(len(CONDITIONS))
    for ci, cond in enumerate(CONDITIONS):
        ax.bar(x[ci], cond_means[cond], width=0.6, color=COND_COLOR[cond], alpha=0.85, zorder=2)
        ax.errorbar(x[ci], cond_means[cond], yerr=cond_sds[cond], fmt="none",
                    ecolor="black", elinewidth=1.4, capsize=5, capthick=1.4, zorder=3)
        vals = cond_arrays[cond]
        ax.scatter(np.full(len(vals), x[ci]), vals, s=55, facecolors="white",
                   edgecolors="black", linewidths=1.3, zorder=4)

    bar_top = max(max(cond_means[c] + cond_sds[c], np.nanmax(cond_arrays[c])) for c in CONDITIONS)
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
    ax.set_title(f"{ylabel} by condition\n(cell-level, not per-instance -- split labels, naive watershed min_dist=0.5um)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.text(
        0.02, -0.03,
        "Bar height: mean of the 3 per-cell values (NOT per-instance -- one number per cell, "
        f"less statistical power by design). Open circles: each cell's own value. Error bars: SD. "
        "Exact cell-level permutation test (n=3/condition, C(6,3)=20 permutations per pair). "
        "† (floor) = p=0.10, the best this test can report at this n -- complete separation, "
        "not weak evidence. *p<0.05 **p<0.01 ***p<0.001.",
        fontsize=7.5, color="#555555", ha="left", va="top", wrap=True,
    )
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    fig.savefig(COMPARISON_DIR / Path(fname).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname} (+ .pdf)")


def _main():
    df = load_all()
    print(df.to_string(index=False))
    print()

    cond_order = list(df["condition"])
    for metric in METRICS:
        vals = df[metric].values
        if np.isnan(vals).any():
            missing_cells = df.loc[df[metric].isna(), "cell"].tolist()
            print(f"=== {metric} === SKIPPED -- missing for {missing_cells} "
                  f"(older export layout predates this feature)\n")
            continue
        print(f"=== {metric} ===")
        for cond in ["Control", "BD", "BMP4"]:
            cvals = df.loc[df["condition"] == cond, metric].values
            print(f"  {cond:8s}: {list(np.round(cvals, 4))}  mean={cvals.mean():.4f}")
        pvals = {}
        for a, b in [("Control", "BD"), ("Control", "BMP4"), ("BD", "BMP4")]:
            diff, p, n_perm = exact_permutation_test(vals, cond_order, a, b)
            pvals[(a, b)] = p
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            floor_note = " <- AT FLOOR (complete separation)" if abs(p - 0.10) < 1e-9 else ""
            print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f} {star}  "
                  f"(n_permutations={n_perm}){floor_note}")
        print()

        if metric in PLOT_METRICS:
            plot_metric(df, metric, PLOT_METRICS[metric], pvals, f"cell_level_{metric}.png")


if __name__ == "__main__":
    _main()
