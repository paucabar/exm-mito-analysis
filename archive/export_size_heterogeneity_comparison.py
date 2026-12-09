"""
Quantifies a qualitative pattern the user noticed across the story_3_clip
gifs and renders: BMP4 cells look like they have a FEW large mitochondria
and MANY smaller ones (a lopsided/heavy-tailed size distribution), BD trends
the same way but more mildly/homogeneously, and Control looks structurally
different -- this pattern doesn't apply there at all.

Metric of choice: the GINI COEFFICIENT of each cell's own per-object
volume_um3 distribution (0 = every object the same size, -> 1 = a handful of
objects hold nearly all the volume). Scale-invariant by construction, so it
isolates distribution SHAPE from a cell simply having bigger/smaller mito
overall or more/fewer objects -- unlike mean/total volume, which conflate
"how big" with "how unevenly sized."

Paired with three simpler, more transparent complementary checks: top1_
volume_fraction (already computed by compute_network_summary, in
cell_summary.tsv), a new top5_volume_fraction (share of a cell's total mito
volume held by its 5 largest objects), and L50_fraction -- all should move
the same direction as Gini if the "few large dominate" story is real, not a
Gini-specific artifact.

top5's fixed count of 5 is an arbitrary pick, though (doesn't scale with a
cell's own object count, 99-239 here). L50_fraction fixes that: borrowed
from genome-assembly contiguity stats (N50/L50), it's the minimum number of
a cell's largest objects whose cumulative volume reaches >=50% of that
cell's total -- expressed as a FRACTION of that cell's own object count so
it's comparable across cells. No arbitrary top-N to pick: "half the mass"
isn't a tunable parameter. Small L50_fraction = a few objects account for
half the total volume (the "few big, many small" pattern); large
L50_fraction = volume is spread evenly across most objects.

Same FILE_MAP / exact permutation test / plot conventions as
export_cell_level_comparison.py (cell-level, n=3/condition, floor p=0.10).
Outputs go to their own comparison/size_heterogeneity/ subfolder (not
comparison/morphology/) -- distinct enough a sub-analysis to deserve its own
home rather than being mixed in with the general morphology comparisons.

Run: python export_size_heterogeneity_comparison.py   (mito-stats conda env)
"""
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}
CONDITIONS = ["Control", "BD", "BMP4"]
DATA_ROOT = Path("outputs_final")
COMPARISON_DIR = DATA_ROOT / "comparison" / "size_heterogeneity"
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
METRICS = ["gini_volume", "top1_volume_fraction", "top5_volume_fraction", "l50_fraction"]


def gini_coefficient(values) -> float:
    """Standard Gini coefficient on a non-negative array: 0 = perfectly
    equal, -> 1 = a single value holds (almost) everything."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    total = x.sum()
    if n == 0 or total <= 0:
        return float("nan")
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * x)) / (n * total) - (n + 1) / n)


def l50_fraction(values) -> float:
    """Minimum number of the largest objects whose cumulative volume
    reaches >=50% of the total, expressed as a fraction of the object
    count -- the genome-assembly N50/L50 statistic applied to mito volume.
    No arbitrary top-N: "half the mass" is the only threshold."""
    x = np.sort(np.asarray(values, dtype=float))[::-1]  # descending
    n = len(x)
    total = x.sum()
    if n == 0 or total <= 0:
        return float("nan")
    cum = np.cumsum(x)
    l50 = int(np.searchsorted(cum, total / 2.0) + 1)  # count of largest objects needed
    return l50 / n


def load_cell_row(cell_dir: Path, condition: str, cell_label: str) -> dict:
    features = pd.read_csv(cell_dir / "mito_features.tsv", sep="\t")
    volumes = features["volume_um3"].values.astype(float)
    total_volume = float(volumes.sum())

    summary_path = cell_dir / "cell_summary.tsv"
    if summary_path.exists():
        top1 = float(pd.read_csv(summary_path, sep="\t").iloc[0]["top1_volume_fraction"])
    else:
        top1 = float(np.sort(volumes)[-1] / total_volume) if total_volume > 0 else np.nan

    n_top5 = min(5, len(volumes))
    top5 = float(np.sort(volumes)[-n_top5:].sum() / total_volume) if total_volume > 0 else np.nan

    return {
        "condition": condition,
        "cell": cell_label,
        "n_objects": len(volumes),
        "gini_volume": gini_coefficient(volumes),
        "top1_volume_fraction": top1,
        "top5_volume_fraction": top5,
        "l50_fraction": l50_fraction(volumes),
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
    "gini_volume": "Gini coefficient of per-object volume (per cell)",
    "top1_volume_fraction": "Largest single object's share of total mito volume",
    "top5_volume_fraction": "5 largest objects' share of total mito volume",
    "l50_fraction": "Fraction of a cell's objects needed to reach 50% of its total mito volume (L50)",
}


def plot_metric(df, metric_col, ylabel, pvals, fname):
    """Same bar+SD+per-cell-dot style as export_cell_level_comparison.py."""
    cond_arrays = {c: df.loc[df["condition"] == c, metric_col].values.astype(float) for c in CONDITIONS}
    cond_means = {c: np.nanmean(cond_arrays[c]) for c in CONDITIONS}
    cond_sds = {c: np.nanstd(cond_arrays[c], ddof=1) for c in CONDITIONS}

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
    ax.set_title(f"{ylabel} by condition\n(cell-level size-distribution heterogeneity)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.text(
        0.02, -0.03,
        "Bar height: mean of the 3 per-cell values. Open circles: each cell's own value. Error bars: SD. "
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

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    cond_order = list(df["condition"])
    for metric in METRICS:
        vals = df[metric].values
        print(f"=== {metric} ===")
        for cond in CONDITIONS:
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

        plot_metric(df, metric, PLOT_METRICS[metric], pvals, f"cell_level_{metric}.png")

    out_path = COMPARISON_DIR / "size_heterogeneity_percell.tsv"
    df.to_csv(out_path, sep="\t", index=False)
    print(f"wrote {out_path}")
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()
