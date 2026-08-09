"""
Unsupervised morphotyping (Direction 2 of the spatial-analysis follow-up,
2026-08-01) -- cluster mitochondria into morphological subtypes using the
7 features this session has validated as trustworthy, then test whether
morphotype PROPORTIONS differ by condition. Same workflow already published
for mitochondrial morphology (MitoCellPhe; a 2026 bioRxiv 3D morphotype
paper; older PLoS Comp Biol/PLoS ONE clustering-of-morphology-then-compare-
to-phenotype papers -- all found during Direction 1's research pass).

Deliberately clusters on morphology ALONE, not spatial features (dist_to_
nucleus_um etc.) -- keeps morphotypes interpretable as "what does this
object look like," with spatial relationships left as a separate follow-up
question once morphotypes exist (see project_spatial_morphology_analysis
memory for the deferred join-count spatial-enrichment step).

Pooled across all 9 cells before clustering (not per-condition) so cluster
LABELS mean the same thing in every condition -- essential for the
downstream proportion comparison to be valid.

GMM (not k-means): mitochondrial morphology is understood as a continuum
(fragmented -> intermediate -> networked/tubular), not naturally discrete
clusters -- soft/probabilistic assignment fits that better than k-means'
hard spherical-cluster assumption.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from analyze_delaunay_features import FEATURES_PATHS

DATA_DIR = Path(__file__).parent
COMPARISON_DIR = DATA_DIR / "outputs_final" / "comparison" / "spatial"

CONDITIONS = ["Control", "BD", "BMP4"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}

RAW_FEATURES = ["elongation_index", "flatness_index", "sphericity", "solidity",
                "skeleton_length_um", "n_branches", "volume_um3"]
LOG_FEATURES = ["elongation_index", "flatness_index", "skeleton_length_um", "volume_um3"]  # strictly positive, right-skewed
LOG1P_FEATURES = ["n_branches"]  # has zeros
DIRECT_FEATURES = ["sphericity", "solidity"]  # already bounded (0,1), no transform needed
K_RANGE = range(2, 9)
N_BOOTSTRAP = 10


def load_pooled():
    rows = []
    for cell, path in FEATURES_PATHS.items():
        df = pd.read_csv(path, sep="\t")
        # condition lookup: FEATURES_PATHS keys are cell labels, need condition too --
        # reconstruct from the same convention used everywhere else this session.
        # NOTE: prefix-based, not a dict lookup -- "2_nsc2_1_trial" doesn't start
        # with "nmat" or "bn", so it needs an explicit check, not just the
        # startswith("bn") fallback-to-BMP4 logic below.
        if cell.startswith("nmat") or cell == "2_nsc2_1_trial":
            cond = "Control"
        elif cell.startswith("bn"):
            cond = "BD"
        else:
            cond = "BMP4"
        df["condition"] = cond
        df["cell"] = cell
        rows.append(df)
    raw = pd.concat(rows, ignore_index=True, sort=False)

    # exclude objects that can't be placed in feature space -- same has_X
    # masking policy as every per-instance stats script this session.
    valid = pd.Series(True, index=raw.index)
    if "has_sphericity" in raw.columns:
        valid &= raw["has_sphericity"].fillna(False).astype(bool)
    if "has_skeleton" in raw.columns:
        valid &= raw["has_skeleton"].fillna(False).astype(bool)
    for col in RAW_FEATURES:
        valid &= raw[col].notna()
    n_dropped = (~valid).sum()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells; "
          f"{n_dropped} dropped (missing/degenerate feature), {valid.sum()} usable", flush=True)
    return raw[valid].reset_index(drop=True)


def build_feature_matrix(df):
    """Log-transform skewed features, z-score everything -- returns
    (X_scaled, scaler, transformed_column_names) for later inverse-reference."""
    X = pd.DataFrame(index=df.index)
    for col in LOG_FEATURES:
        vals = df[col].values.astype(float)
        assert (vals > 0).all(), f"{col} has non-positive values, log-transform would fail"
        X[col] = np.log(vals)
    for col in LOG1P_FEATURES:
        X[col] = np.log1p(df[col].values.astype(float))
    for col in DIRECT_FEATURES:
        X[col] = df[col].values.astype(float)
    X = X[RAW_FEATURES]  # fixed column order

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    return X_scaled


def select_k(X_scaled):
    print("\n--- BIC model selection ---", flush=True)
    bics = []
    for k in K_RANGE:
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=0)
        gmm.fit(X_scaled)
        bic = gmm.bic(X_scaled)
        bics.append(bic)
        print(f"  K={k}: BIC={bic:.1f}", flush=True)
    best_k = list(K_RANGE)[int(np.argmin(bics))]
    print(f"  -> best K by BIC minimum: {best_k}", flush=True)
    return best_k, dict(zip(K_RANGE, bics))


def stability_check(X_scaled, k, n_bootstrap=N_BOOTSTRAP):
    """Refit on bootstrap resamples of the pooled object set, compare cluster
    assignments (on the shared/original points, relabeled via the resampled
    model) against the reference fit via adjusted Rand index -- flags
    whether the clustering is stable or dominated by a few extreme objects."""
    print(f"\n--- stability check: {n_bootstrap} bootstrap resamples, K={k} ---", flush=True)
    rng = np.random.RandomState(0)
    reference = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=0).fit(X_scaled)
    reference_labels = reference.predict(X_scaled)

    aris = []
    n = X_scaled.shape[0]
    for b in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        boot_model = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=b).fit(X_scaled[idx])
        boot_labels_on_full = boot_model.predict(X_scaled)  # predict on ALL original points for a fair ARI comparison
        ari = adjusted_rand_score(reference_labels, boot_labels_on_full)
        aris.append(ari)
    aris = np.array(aris)
    print(f"  adjusted Rand index vs reference fit: mean={aris.mean():.3f}, "
          f"min={aris.min():.3f}, max={aris.max():.3f}", flush=True)
    if aris.mean() < 0.5:
        print("  WARNING: mean ARI < 0.5 -- clustering is NOT stable at this K/data volume, "
              "treat morphotype proportions as exploratory only.", flush=True)
    return reference, aris


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Identical logic to every other stats script this session -- kept in
    sync deliberately rather than imported."""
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


def plot_pca(df, X_scaled, morphotype, fname):
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 6.5))
    cmap = plt.get_cmap("tab10")
    for m in sorted(df["morphotype"].unique()):
        mask = morphotype == m
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.6, color=cmap(m % 10), label=f"morphotype {m}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("Mitochondrial morphotypes -- PCA of log/z-scored shape features\n(sanity-check visualization, not a statistical result)")
    ax.legend(frameon=False, markerscale=2, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}", flush=True)


def plot_proportion(prop_by_cell, morphotype, fname):
    vals = {c: np.array(list(prop_by_cell[c].values())) for c in CONDITIONS}
    means = {c: vals[c].mean() for c in CONDITIONS}
    sds = {c: vals[c].std(ddof=1) for c in CONDITIONS}
    cond_order = [c for c in CONDITIONS for _ in vals[c]]
    all_vals = np.concatenate([vals[c] for c in CONDITIONS])

    pairs = list(itertools.combinations(CONDITIONS, 2))
    pvals = {}
    print(f"\n--- morphotype {morphotype} proportion: exact cell-level permutation test ---", flush=True)
    for a, b in pairs:
        diff, p, n_perm = exact_permutation_test(all_vals, cond_order, a, b)
        pvals[(a, b)] = p
        at_floor = abs(p - 0.10) < 1e-9
        flag = " <- FLOOR" if at_floor else ""
        print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f}  (n_permutations={n_perm}){flag}", flush=True)

    fig, ax = plt.subplots(figsize=(5.5, 5.8))
    x = np.arange(len(CONDITIONS))
    for ci, cond in enumerate(CONDITIONS):
        ax.bar(x[ci], means[cond], width=0.6, color=COND_COLOR[cond], zorder=2)
        ax.errorbar(x[ci], means[cond], yerr=sds[cond], fmt="none", ecolor="black",
                    elinewidth=1.2, capsize=4, capthick=1.2, zorder=3)
        ax.scatter(np.full(len(vals[cond]), x[ci]), vals[cond], s=26, facecolors="white",
                   edgecolors="black", linewidths=0.9, zorder=4, alpha=0.85)
    bar_top = max(means[c] + sds[c] for c in CONDITIONS)
    step = bar_top * 0.09 if bar_top > 0 else 0.01
    level = 0
    for (a, b), p in pvals.items():
        at_floor = abs(p - 0.10) < 1e-9
        if p >= 0.05 and not at_floor:
            continue
        level += 1
        y = bar_top * 1.06 + level * step
        x1, x2 = x[CONDITIONS.index(a)], x[CONDITIONS.index(b)]
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.15, y + step * 0.15, y], color="black", linewidth=1.0, zorder=5)
        label = "† (floor)" if at_floor else ("***" if p < 0.001 else "**" if p < 0.01 else "*")
        ax.text((x1 + x2) / 2, y + step * 0.18, label, ha="center", va="bottom", fontsize=9, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n=3 cells)" for c in CONDITIONS])
    ax.set_ylabel(f"Proportion of objects (morphotype {morphotype})")
    ax.set_title(f"Morphotype {morphotype} proportion by condition")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.text(0.02, -0.03,
              "Exact cell-level permutation test (C(6,3)=20 permutations per pair). † (floor) = p=0.10, the best "
              "this test can report at this n. *p<0.05 **p<0.01 ***p<0.001.",
              fontsize=7.5, color="#555555", ha="left", va="top", wrap=True)
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}", flush=True)


def _main():
    df = load_pooled()
    X_scaled = build_feature_matrix(df)

    best_k, bic_curve = select_k(X_scaled)
    reference, aris = stability_check(X_scaled, best_k)
    morphotype = reference.predict(X_scaled)
    confidence = reference.predict_proba(X_scaled).max(axis=1)
    df["morphotype"] = morphotype
    df["morphotype_confidence"] = confidence

    out_cols = ["condition", "cell", "label", "morphotype", "morphotype_confidence"] + RAW_FEATURES
    out_path = COMPARISON_DIR / "morphotypes.tsv"
    df[out_cols].to_csv(out_path, sep="\t", index=False)
    print(f"\nWrote {out_path} ({len(df)} objects, K={best_k} morphotypes)", flush=True)

    print("\n--- morphotype portraits (mean raw feature value per morphotype) ---", flush=True)
    portrait = df.groupby("morphotype")[RAW_FEATURES + ["morphotype_confidence"]].mean()
    portrait["n_objects"] = df.groupby("morphotype").size()
    print(portrait.to_string(), flush=True)

    plot_pca(df, X_scaled, morphotype, "morphotypes_pca.png")

    print("\n" + "=" * 78, flush=True)
    print("CONDITION-LEVEL: morphotype proportions", flush=True)
    print("=" * 78, flush=True)
    for m in sorted(df["morphotype"].unique()):
        prop_by_cell = {cond: {} for cond in CONDITIONS}
        for (cond, cell), g in df.groupby(["condition", "cell"]):
            prop_by_cell[cond][cell] = float((g["morphotype"] == m).mean())
        plot_proportion(prop_by_cell, m, f"morphotype_{m}_proportion.png")

    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()
