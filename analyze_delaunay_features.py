"""
Spatial x morphology coupling analysis (Direction 1 of the spatial-analysis
follow-up, 2026-08-01) -- does the SPATIAL ARRANGEMENT of morphology differ
by condition, not just raw graph geometry (already tested in
analyze_delaunay_stats.py, found almost no signal)? User's framing: "is
there a way we can combine distance, nearest neighbours, features, neighbour
features to check if there's a change on the network pattern?"

Two sub-analyses, both built on the label-identified Delaunay graph
(analyze_mito_delaunay.py's delaunay_edges.tsv, which now carries label_i/
label_j/sample -- added specifically for this) joined against each cell's
mito_features.tsv:

A. Spatial autocorrelation per feature, per cell -- Moran's I and Geary's C
   (PySAL's `esda`), asking "do spatially-neighboring mitochondria have more
   similar <feature> than random arrangement would predict." Each cell's
   Moran's I / Geary's C VALUE (not its own within-cell permutation p-value)
   becomes a per-cell summary number, then compared across conditions with
   the project's standard exact cell-level permutation test.

B. Neighbor-feature aggregation -- for each object, the mean of each
   Delaunay-neighbor's feature value, and "self minus neighbor-mean" as a
   local contrast. The per-cell MEAN of that contrast (same "per-cell mean
   of an object-level quantity" pattern used for every per-instance metric
   this session) is the per-cell summary number, again compared via the
   exact permutation test.

Deliberately NO Bayesian GLM here -- both A and B collapse to ONE number per
cell before any condition-level comparison, so there's no remaining
per-object structure for a hierarchical model to use (same reasoning as
export_cell_level_comparison.py / export_networkness_comparison.py's
single-continuous-score plots).

FEATURES tested: elongation_index, flatness_index, sphericity, solidity,
skeleton_length_um, n_branches, volume_um3, dist_to_nucleus_um,
dist_to_membrane_um, nearest_neighbor_dist_um -- the morphometric/spatial
columns this project has validated as trustworthy this session. (Previously
dist_to_membrane_um was excluded because the wrongly-included `nmat2` had no
cell-boundary annotation to compute it from -- now that the real Control 3rd
cell `2_nsc2_1_trial` is a normal per-cell sample with a real annotation,
this restriction no longer applies.)

27 total (feature x statistic) comparisons per condition pair -- reported
honestly as an exploratory sweep, no multiple-comparison correction (matches
every other multi-metric sweep in this project), floor-level (p=0.10)
results flagged as worth a second look, not as a single confirmed answer.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from esda.moran import Moran
from esda.geary import Geary
from libpysal.weights import W

DATA_DIR = Path(__file__).parent
SPLIT_ROOT = DATA_DIR / "outputs_final"
EDGES_PATH = SPLIT_ROOT / "comparison" / "spatial" / "delaunay_edges.tsv"
COMPARISON_DIR = SPLIT_ROOT / "comparison" / "spatial"

CONDITIONS = ["Control", "BD", "BMP4"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}

# Same (sample, cell) -> mito_features.tsv path convention as every other
# stats script this session (export_permutation_stats.py etc.) -- kept
# identical for direct comparability, not re-derived from FILE_MAP elsewhere.
FEATURES_PATHS = {
    "nmat_cell1": SPLIT_ROOT / "nmat_nhs_tom20_airyscanprocessing" / "cell1" / "mito_features.tsv",
    "nmat_cell2": SPLIT_ROOT / "nmat_nhs_tom20_airyscanprocessing" / "cell2" / "mito_features.tsv",
    "bn_1": SPLIT_ROOT / "bn_nhsesterstarred_tom20488_1_airyscan_processing" / "cell1" / "mito_features.tsv",
    "bn_2": SPLIT_ROOT / "bn_nhsesterstarred_tom20488_2_airyscan_processing" / "cell1" / "mito_features.tsv",
    "bn_3": SPLIT_ROOT / "bn_nhsesterstarred_tom20488_3_airyscan_processing" / "cell1" / "mito_features.tsv",
    "nbmp_cx43_1": SPLIT_ROOT / "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing" / "cell1" / "mito_features.tsv",
    "nbmp_tom20_2": SPLIT_ROOT / "nbmp_tom20_2_airyscan_processing" / "cell1" / "mito_features.tsv",
    "nbmp_tom20_3": SPLIT_ROOT / "nbmp_tom20_3_airyscan_processing" / "cell1" / "mito_features.tsv",
    "2_nsc2_1_trial": SPLIT_ROOT / "2_nsc2_1_trial_nhsesterstarred_dapi_airyscan_processing" / "cell1" / "mito_features.tsv",
}

FEATURES = [
    "elongation_index", "flatness_index", "sphericity", "solidity",
    "skeleton_length_um", "n_branches", "volume_um3",
    "dist_to_nucleus_um", "dist_to_membrane_um", "nearest_neighbor_dist_um",
]


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Identical logic to export_permutation_stats.py / analyze_delaunay_stats.py
    -- kept in sync deliberately rather than imported, matching how every
    stats script in this project carries its own copy of this small,
    stable function."""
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


def build_cell_graph(edges_cell):
    """{label: [neighbor labels]} from this cell's surviving-edge rows --
    only labels that appear in at least one edge are included, so every
    node in the resulting graph has degree >= 1 by construction (no islands
    for esda.Moran/Geary to choke on)."""
    neighbors = {}
    for _, row in edges_cell.iterrows():
        a, b = int(row["label_i"]), int(row["label_j"])
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    return {k: sorted(v) for k, v in neighbors.items()}


def cell_autocorrelation(neighbors, features_df, cell, condition, log_prefix, n_perm=999):
    """Moran's I / Geary's C per feature for one cell's graph. Returns a list
    of row dicts (cell, condition, feature, moran_i, moran_p_within_cell,
    geary_c, geary_p_within_cell)."""
    w = W(neighbors)
    w.transform = "r"  # row-standardized weights -- standard for Moran's I/Geary's C
    ordered_labels = list(w.id_order)
    feat_by_label = features_df.set_index("label")

    rows = []
    for feature in FEATURES:
        if feature not in feat_by_label.columns:
            print(f"  {log_prefix}: SKIP {feature} -- column not present")
            continue
        y = feat_by_label.loc[ordered_labels, feature].values.astype(float)
        if np.isnan(y).any() or np.nanstd(y) == 0:
            print(f"  {log_prefix}: SKIP {feature} -- NaN or zero-variance in this cell's graph")
            continue
        moran = Moran(y, w, permutations=n_perm)
        geary = Geary(y, w, permutations=n_perm)
        rows.append({
            "condition": condition, "cell": cell, "feature": feature,
            "n_nodes": len(ordered_labels),
            "moran_i": moran.I, "moran_p_within_cell": moran.p_sim,
            "geary_c": geary.C, "geary_p_within_cell": geary.p_sim,
        })
    return rows


def neighbor_feature_contrasts(neighbors, features_df, cell, condition):
    """Long-format per-object rows: self value, mean of Delaunay-neighbors'
    values, and self-minus-neighbor-mean, for each feature."""
    feat_by_label = features_df.set_index("label")
    rows = []
    for label, nbrs in neighbors.items():
        if label not in feat_by_label.index:
            continue
        valid_nbrs = [n for n in nbrs if n in feat_by_label.index]
        if not valid_nbrs:
            continue
        for feature in FEATURES:
            if feature not in feat_by_label.columns:
                continue
            self_val = feat_by_label.loc[label, feature]
            nbr_vals = feat_by_label.loc[valid_nbrs, feature].values.astype(float)
            if pd.isna(self_val) or np.isnan(nbr_vals).all():
                continue
            nbr_mean = float(np.nanmean(nbr_vals))
            rows.append({
                "condition": condition, "cell": cell, "label": int(label), "feature": feature,
                "self_value": float(self_val), "neighbor_mean": nbr_mean,
                "self_minus_neighbor": float(self_val) - nbr_mean,
            })
    return rows


def condition_pvals_per_feature(df, value_col, features_order):
    """{feature: {(a,b): p}} -- single source of truth shared by the console
    printout and the forest plots, so the two can never silently disagree
    (see the verification note in the spatial-analysis plan about
    cross-checking plotted numbers against console/memory values)."""
    out = {}
    for feature in features_order:
        sub = df[df["feature"] == feature]
        if sub.empty:
            continue
        cond_order = list(sub["condition"])
        vals = sub[value_col].values
        pvals = {}
        for a, b in [("Control", "BD"), ("Control", "BMP4"), ("BD", "BMP4")]:
            n_a, n_b = cond_order.count(a), cond_order.count(b)
            if n_a < 2 or n_b < 2:
                continue
            diff, p, n_perm = exact_permutation_test(vals, cond_order, a, b)
            pvals[(a, b)] = (diff, p, n_perm)
        out[feature] = pvals
    return out


def print_condition_pvals(pvals_by_feature, header):
    print(f"\n--- {header} ---")
    for feature, pvals in pvals_by_feature.items():
        print(f"\n{feature}:")
        for (a, b), (diff, p, n_perm) in pvals.items():
            at_floor = abs(p - 0.10) < 1e-9
            flag = " <- FLOOR, worth a second look" if at_floor else ""
            print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f}  "
                  f"(n_permutations={n_perm}){flag}")


def plot_forest(df, value_col, pvals_by_feature, features_order, title, xlabel, fname, ref_line=None):
    """One compact figure per sub-analysis instead of one file per
    (feature, statistic) combination -- one row per feature, per-condition
    mean+-SD as offset dot-and-whisker marks (COND_COLOR), floor-level
    (p=0.10) pairwise results marked with a dagger next to that feature's
    row label. Standard "forest plot" layout for many parallel per-feature
    group comparisons in one scannable figure."""
    fig_height = max(3.5, 0.55 * len(features_order) + 1.3)
    fig, ax = plt.subplots(figsize=(7.5, fig_height))
    y_positions = np.arange(len(features_order))[::-1]
    offsets = {"Control": 0.22, "BD": 0.0, "BMP4": -0.22}

    floor_features = set()
    for y, feature in zip(y_positions, features_order):
        sub = df[df["feature"] == feature]
        if sub.empty:
            continue
        for c in CONDITIONS:
            vals = sub.loc[sub["condition"] == c, value_col].values
            if len(vals) == 0:
                continue
            mean = vals.mean()
            sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
            ax.errorbar(mean, y + offsets[c], xerr=sd, fmt="o", color=COND_COLOR[c],
                        markersize=6, elinewidth=1.3, capsize=3, capthick=1.3, zorder=3)
        if any(abs(p - 0.10) < 1e-9 for _, p, _ in pvals_by_feature.get(feature, {}).values()):
            floor_features.add(feature)

    labels = [f"{f} †" if f in floor_features else f for f in features_order]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(features_order) - 0.4)
    if ref_line is not None:
        ax.axvline(ref_line, color="#999999", linewidth=1, linestyle="--", zorder=1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COND_COLOR[c],
                          markersize=7, label=c) for c in CONDITIONS]
    ax.legend(handles=handles, frameon=False, loc="best")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.text(0.02, -0.06, "Dot: per-condition mean (of that condition's 3 per-cell values); whisker: SD. "
             "† = at least one pairwise exact permutation test for this feature is at the p=0.10 floor "
             "(complete separation, the strongest signal this n=3/condition design can show) -- see console "
             "output / project_spatial_morphology_analysis memory for exact p-values per pair.",
             fontsize=7.5, color="#555555", ha="left", va="top", wrap=True)
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}", flush=True)


def _main():
    edges = pd.read_csv(EDGES_PATH, sep="\t")
    cell_condition = edges[["cell", "condition"]].drop_duplicates().set_index("cell")["condition"].to_dict()
    print(f"Loaded {len(edges)} surviving edges across {edges['cell'].nunique()} cells\n", flush=True)

    autocorr_rows, neighbor_rows = [], []
    for cell, condition in cell_condition.items():
        log_prefix = f"{condition}/{cell}"
        features_df = pd.read_csv(FEATURES_PATHS[cell], sep="\t")
        edges_cell = edges[edges["cell"] == cell]
        neighbors = build_cell_graph(edges_cell)
        print(f"{log_prefix}: {len(neighbors)} graph nodes, {len(edges_cell)} edges", flush=True)

        autocorr_rows.extend(cell_autocorrelation(neighbors, features_df, cell, condition, log_prefix))
        neighbor_rows.extend(neighbor_feature_contrasts(neighbors, features_df, cell, condition))

    autocorr_df = pd.DataFrame(autocorr_rows)
    neighbor_df = pd.DataFrame(neighbor_rows)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    autocorr_df.to_csv(COMPARISON_DIR / "delaunay_feature_autocorr.tsv", sep="\t", index=False)
    neighbor_df.to_csv(COMPARISON_DIR / "delaunay_neighbor_features.tsv", sep="\t", index=False)
    print(f"\nWrote delaunay_feature_autocorr.tsv ({len(autocorr_df)} rows), "
          f"delaunay_neighbor_features.tsv ({len(neighbor_df)} rows)\n", flush=True)

    # --- Condition-level tests ---
    print("=" * 78, flush=True)
    print("A. SPATIAL AUTOCORRELATION (Moran's I / Geary's C value per cell, per feature)", flush=True)
    print("=" * 78, flush=True)
    moran_pvals = condition_pvals_per_feature(autocorr_df, "moran_i", FEATURES)
    print_condition_pvals(moran_pvals, "Moran's I")
    geary_pvals = condition_pvals_per_feature(autocorr_df, "geary_c", FEATURES)
    print_condition_pvals(geary_pvals, "Geary's C")

    print("\n" + "=" * 78, flush=True)
    print("B. NEIGHBOR-FEATURE CONTRAST (self minus neighbor-mean, per-cell mean, per feature)", flush=True)
    print("=" * 78, flush=True)
    neighbor_per_cell = neighbor_df.groupby(["condition", "cell", "feature"])["self_minus_neighbor"].mean().reset_index()
    contrast_pvals = condition_pvals_per_feature(neighbor_per_cell, "self_minus_neighbor", FEATURES)
    print_condition_pvals(contrast_pvals, "self-minus-neighbor contrast")

    # --- Forest plots: one figure per sub-analysis, not one per (feature, statistic) ---
    print("\n" + "=" * 78, flush=True)
    print("PLOTS", flush=True)
    print("=" * 78, flush=True)
    plot_forest(autocorr_df, "moran_i", moran_pvals, FEATURES,
                "Spatial autocorrelation of morphology (Moran's I)\nper-cell value by condition, per feature",
                "Moran's I (per-cell)", "delaunay_moran_forest.png")
    plot_forest(autocorr_df, "geary_c", geary_pvals, FEATURES,
                "Spatial autocorrelation of morphology (Geary's C)\nper-cell value by condition, per feature",
                "Geary's C (per-cell)", "delaunay_geary_forest.png", ref_line=1.0)
    plot_forest(neighbor_per_cell, "self_minus_neighbor", contrast_pvals, FEATURES,
                "Neighbor-feature contrast (self minus neighbor-mean)\nper-cell mean by condition, per feature",
                "self - neighbor-mean (per-cell mean)", "delaunay_neighbor_contrast_forest.png", ref_line=0.0)

    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()
