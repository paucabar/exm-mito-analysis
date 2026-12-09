"""
Does any morphological feature vary with distance to nucleus?

Different question from every other stats script in this project so far --
those all compare a CATEGORICAL group (condition), this tests association
with a CONTINUOUS per-object covariate (dist_to_nucleus_um, already computed
by render.py's extract_features()). ANOVA is the wrong tool for a continuous
predictor; this reuses the same object-level Bayesian GLM machinery already
built and trusted here (export_bayesian_stats_v2.py/v3.py's per-metric
likelihood-matched families + a (1|cell) random intercept for the same
reason as always -- mitochondria within one cell aren't independent draws),
just swapping the categorical `cond_effect` predictor for a continuous,
standardized `dist_slope` on dist_to_nucleus_um.

Pooled across all 9 cells (not per-condition) as the first pass, per the
user's explicit choice -- if this turns up something, the natural follow-up
is a dist_to_nucleus_um x condition interaction to test whether the SLOPE
itself differs by condition, not done here.

Five features requested (the project's own "trusted" set): volume_um3
(Gamma), n_branches (Negative Binomial -- count data), sphericity ("real
circularity", Beta), solidity (Beta), elongation_index (max/middle axis,
the corrected 3-axis rod-ness metric, Gamma) -- NOT the old 2-axis
`elongation`, which this project already treats as superseded.

Each GLM result is paired with a simple, assumption-light complementary
check: per-cell Spearman correlation between the feature and
dist_to_nucleus_um (9 values, one per cell), summarized with a Wilcoxon
signed-rank test against zero -- same "pair a rich model with a transparent
check" pattern as the rest of this project.

Run: python analyze_dist_to_nucleus.py   (mito-stats conda env)
"""
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr, wilcoxon

DATA_ROOT = Path("outputs_final")
COMPARISON_DIR = DATA_ROOT / "comparison" / "morphology"
FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat_cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2/mito_features.tsv": ("Control", "nmat_cell2"),
    "nmat_nhs_tom20_2_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat2"),
    "bn_nhsesterstarred_tom20488_1_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_1"),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_2"),
    "bn_nhsesterstarred_tom20488_3_airyscan_processing/cell1/mito_features.tsv": ("BD", "bn_3"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_3"),
}
FEATURES = ["volume_um3", "n_branches", "sphericity", "solidity", "elongation_index"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}


def load_all():
    rows = []
    for rel, (cond, cell) in FILE_MAP.items():
        df = pd.read_csv(DATA_ROOT / rel, sep="\t")
        df["condition"] = cond
        df["cell"] = cell
        rows.append(df)
    return pd.concat(rows, ignore_index=True, sort=False)


def _cell_indices(d):
    cells = sorted(d["cell"].unique())
    cell_idx = d["cell"].map({c: i for i, c in enumerate(cells)}).values
    return cells, cell_idx


def _standardize_x(d):
    """Group-mean-centers dist_to_nucleus_um BY CELL before standardizing --
    with only a random INTERCEPT (not random slope) in the GLMs below, a
    single pooled slope fit on a globally-centered predictor can be
    contaminated by BETWEEN-cell differences (a cell with both a larger
    typical dist_to_nucleus_um range and a different average feature value
    would bias the slope even with zero true within-cell relationship).
    Centering within each cell first isolates the within-cell relationship,
    matching exactly what the per-cell Spearman complementary check measures
    -- added after the first run showed sphericity's GLM HDI cleanly
    excluding zero while its own per-cell correlation was inconsistent
    (4/9 cells positive), a textbook sign of exactly this confound."""
    cell_means = d.groupby("cell")["dist_to_nucleus_um"].transform("mean")
    centered = d["dist_to_nucleus_um"] - cell_means
    x_std = centered.std()
    x_z = (centered / x_std).values
    return x_z, float(cell_means.mean()), float(x_std)


def fit_gamma(raw, metric, target_accept=0.9):
    d = raw.dropna(subset=[metric, "dist_to_nucleus_um"]).copy()
    n_before = len(d)
    d = d[d[metric] > 0]
    n_dropped = n_before - len(d)

    cells, cell_idx = _cell_indices(d)
    x_z, x_mean, x_std = _standardize_x(d)
    y = d[metric].values
    y_scale = y.std()
    log_y_mean = float(np.log(y.mean()))

    with pm.Model():
        intercept = pm.Normal("intercept", mu=log_y_mean, sigma=2)
        dist_slope = pm.Normal("dist_slope", mu=0, sigma=2)  # per 1-SD of dist_to_nucleus_um, log scale
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        eta = intercept + dist_slope * x_z + cell_re[cell_idx]
        mu = pm.math.exp(eta)
        sigma = pm.HalfNormal("sigma", sigma=y_scale)
        pm.Gamma("y_obs", mu=mu, sigma=sigma, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace, n_dropped, x_mean, x_std


def fit_beta(raw, metric, target_accept=0.9):
    d = raw.dropna(subset=[metric, "dist_to_nucleus_um"]).copy()
    has_col = f"has_{metric}"
    if has_col in d.columns:
        d = d[d[has_col].astype(bool)]
    n_clipped = int((d[metric] > 1.0).sum())
    eps = 1e-4
    d[metric] = d[metric].clip(lower=eps, upper=1.0 - eps)

    cells, cell_idx = _cell_indices(d)
    x_z, x_mean, x_std = _standardize_x(d)
    y = d[metric].values
    y_mean = y.mean()
    logit_y_mean = float(np.log(y_mean / (1 - y_mean)))

    with pm.Model():
        intercept = pm.Normal("intercept", mu=logit_y_mean, sigma=2)
        dist_slope = pm.Normal("dist_slope", mu=0, sigma=2)  # per 1-SD of dist_to_nucleus_um, logit scale
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        eta = intercept + dist_slope * x_z + cell_re[cell_idx]
        mu = pm.math.invlogit(eta)
        kappa = pm.HalfNormal("kappa", sigma=50)
        pm.Beta("y_obs", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace, n_clipped, x_mean, x_std


def fit_negbinom(raw, metric="n_branches", target_accept=0.9):
    d = raw.dropna(subset=[metric, "dist_to_nucleus_um"]).copy()
    cells, cell_idx = _cell_indices(d)
    x_z, x_mean, x_std = _standardize_x(d)
    y = d[metric].values.astype(int)

    with pm.Model():
        intercept = pm.Normal("intercept", mu=np.log(y.mean() + 1), sigma=2)
        dist_slope = pm.Normal("dist_slope", mu=0, sigma=2)  # per 1-SD of dist_to_nucleus_um, log scale
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        eta = intercept + dist_slope * x_z + cell_re[cell_idx]
        mu = pm.math.exp(eta)
        alpha = pm.HalfNormal("alpha", sigma=5)
        pm.NegativeBinomial("y_obs", mu=mu, alpha=alpha, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace, 0, x_mean, x_std


def summarize(trace, label, note=""):
    summary = az.summary(trace, var_names=["dist_slope"], hdi_prob=0.94)
    row = summary.iloc[0]
    post = trace.posterior["dist_slope"].values.flatten()
    p_negative = float((post < 0).mean())
    p_positive = float((post > 0).mean())
    n_div = int(trace.sample_stats["diverging"].sum()) if "diverging" in trace.sample_stats else -1
    print(f"=== {label} ===  (divergences={n_div}){note}", flush=True)
    print(f"  dist_slope (per 1-SD WITHIN-cell dist_to_nucleus_um): posterior mean={row['mean']:+.4f}  "
          f"94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  "
          f"P(slope<0)={p_negative:.3f}  P(slope>0)={p_positive:.3f}  r_hat={row['r_hat']:.3f}", flush=True)
    return {
        "feature": label, "posterior_mean": float(row["mean"]),
        "hdi_3%": float(row["hdi_3%"]), "hdi_97%": float(row["hdi_97%"]),
        "p_negative": p_negative, "p_positive": p_positive, "r_hat": float(row["r_hat"]),
        "hdi_excludes_zero": bool(row["hdi_3%"] > 0 or row["hdi_97%"] < 0),
    }


def percell_correlation(raw, metric):
    """Per-cell Spearman correlation between metric and dist_to_nucleus_um
    (9 values), summarized with a Wilcoxon signed-rank test against zero --
    a simple, assumption-light complement to the GLM's pooled slope."""
    rows = []
    for cell, sub in raw.groupby("cell"):
        sub = sub.dropna(subset=[metric, "dist_to_nucleus_um"])
        has_col = f"has_{metric}"
        if has_col in sub.columns:
            sub = sub[sub[has_col].astype(bool)]
        if len(sub) < 5:
            continue
        rho, p = spearmanr(sub[metric], sub["dist_to_nucleus_um"])
        condition = sub["condition"].iloc[0]
        rows.append({"cell": cell, "condition": condition, "feature": metric, "n": len(sub), "spearman_rho": rho, "spearman_p": p})
    df = pd.DataFrame(rows)
    if len(df) >= 4 and not np.allclose(df["spearman_rho"], 0):
        stat, wilcoxon_p = wilcoxon(df["spearman_rho"])
    else:
        wilcoxon_p = np.nan
    return df, wilcoxon_p


def plot_forest(glm_results, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, r in enumerate(glm_results):
        color = "#2a78d6" if r["hdi_excludes_zero"] else "#999999"
        ax.errorbar(r["posterior_mean"], i, xerr=[[r["posterior_mean"] - r["hdi_3%"]], [r["hdi_97%"] - r["posterior_mean"]]],
                     fmt="o", color=color, capsize=4, markersize=8)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(range(len(glm_results)))
    ax.set_yticklabels([r["feature"] for r in glm_results])
    ax.set_xlabel("dist_slope (per 1-SD increase in dist_to_nucleus_um, link scale)")
    ax.set_title("Feature ~ distance-to-nucleus: pooled Bayesian GLM slopes (94% HDI)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_scatter(raw, out_path):
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(4 * len(FEATURES), 4))
    for ax, metric in zip(axes, FEATURES):
        d = raw.dropna(subset=[metric, "dist_to_nucleus_um"])
        has_col = f"has_{metric}"
        if has_col in d.columns:
            d = d[d[has_col].astype(bool)]
        for cond in ["Control", "BD", "BMP4"]:
            sub = d[d["condition"] == cond]
            ax.scatter(sub["dist_to_nucleus_um"], sub[metric], s=6, alpha=0.4, color=COND_COLOR[cond], label=cond)
        ax.set_xlabel("dist_to_nucleus_um")
        ax.set_ylabel(metric)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def _main():
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells\n", flush=True)

    glm_results = []
    all_percell = []

    print("--- volume_um3 (Gamma GLM, log link) ---", flush=True)
    trace, n_dropped, *_ = fit_gamma(raw, "volume_um3")
    glm_results.append(summarize(trace, "volume_um3", f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""))

    print("\n--- n_branches (Negative Binomial GLM, log link) ---", flush=True)
    trace, *_ = fit_negbinom(raw, "n_branches")
    glm_results.append(summarize(trace, "n_branches"))

    print("\n--- sphericity (Beta GLM, logit link) ---", flush=True)
    trace, n_clipped, *_ = fit_beta(raw, "sphericity")
    glm_results.append(summarize(trace, "sphericity", f"  (clipped {n_clipped} obs >1.0)" if n_clipped else ""))

    print("\n--- solidity (Beta GLM, logit link) ---", flush=True)
    trace, n_clipped, *_ = fit_beta(raw, "solidity")
    glm_results.append(summarize(trace, "solidity", f"  (clipped {n_clipped} obs >1.0)" if n_clipped else ""))

    print("\n--- elongation_index (Gamma GLM, log link -- major/middle axis) ---", flush=True)
    trace, n_dropped, *_ = fit_gamma(raw, "elongation_index")
    glm_results.append(summarize(trace, "elongation_index", f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""))

    print("\n--- per-cell Spearman correlations (complementary check) ---", flush=True)
    for metric in FEATURES:
        df, wilcoxon_p = percell_correlation(raw, metric)
        all_percell.append(df)
        n_pos = int((df["spearman_rho"] > 0).sum())
        n_neg = int((df["spearman_rho"] < 0).sum())
        print(f"  {metric}: {n_pos}/{len(df)} cells positive rho, {n_neg}/{len(df)} negative, "
              f"Wilcoxon signed-rank p={wilcoxon_p:.4f}", flush=True)

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    glm_df = pd.DataFrame(glm_results)
    glm_path = COMPARISON_DIR / "dist_to_nucleus_glm_slopes.tsv"
    glm_df.to_csv(glm_path, sep="\t", index=False)
    print(f"\nwrote {glm_path}")

    percell_df = pd.concat(all_percell, ignore_index=True)
    percell_path = COMPARISON_DIR / "dist_to_nucleus_percell_correlations.tsv"
    percell_df.to_csv(percell_path, sep="\t", index=False)
    print(f"wrote {percell_path}")

    plot_forest(glm_results, COMPARISON_DIR / "dist_to_nucleus_glm_forest.png")
    plot_scatter(raw, COMPARISON_DIR / "dist_to_nucleus_scatter.png")

    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()
