"""
v2 of export_bayesian_stats.py -- fixes the sampling pathology found on
n_branches. That metric is a discrete, over-dispersed COUNT (many objects
at 1-3 branches, a long tail out to dozens), which v1 approximated with
log1p(count) + a Normal likelihood -- a common shortcut, but a poor fit for
genuinely discrete/clumpy data, and almost certainly why the sampler needed
so many overflow-recovery retries (v1 was stuck on this metric for 90+
minutes with no sign of finishing, while skeleton_length_um -- also
log1p+Normal but genuinely continuous -- finished in reasonable time).

Fix: model n_branches directly with a Negative-Binomial likelihood (log
link, standard GLM for over-dispersed counts -- the biological/ecological
default whenever a Poisson's mean==variance assumption doesn't hold, which
it never does for skewed branch-count data like this). skeleton_length_um
and elongation are left as in v1 (Normal-on-log1p / raw Normal) since
neither showed the same pathology.

Also lowers target_accept from 0.95 to 0.9 -- a common, standard lever for
NUTS: 0.95 forces very small step sizes / deep trees to hit a strict
acceptance target, which is expensive without a C compiler; 0.9 is still a
conservative, safe target (well above the 0.8 default) and should reduce
per-iteration cost noticeably without close to the same numerical-stability
risk.

The original v1 run is left running in parallel in case it finishes anyway
-- this is a separate script/output, not a replacement in place.
"""
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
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
NMAT2_PATH = Path("outputs") / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"

CONDITIONS = ["Control", "BD", "BMP4"]


def load_all():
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
    return pd.concat(rows, ignore_index=True, sort=False)


def _cell_indices(d):
    cells = sorted(d["cell"].unique())
    cell_idx = d["cell"].map({c: i for i, c in enumerate(cells)}).values
    cell_condition = d.groupby("cell")["condition"].first().reindex(cells).values
    cond_idx_per_cell = np.array([CONDITIONS.index(c) for c in cell_condition])
    return cells, cell_idx, cond_idx_per_cell


def fit_gaussian(raw, metric, log_transform, target_accept=0.9):
    """Same approach as v1 -- unchanged, used for skeleton_length_um and elongation."""
    col = f"log1p_{metric}" if log_transform else metric
    if log_transform:
        raw[col] = np.log1p(raw[metric])
    d = raw.dropna(subset=[col]).copy()
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[col].values
    y_scale = y.std()

    with pm.Model():
        intercept = pm.Normal("intercept", mu=y.mean(), sigma=2 * y_scale)
        cond_effect = pm.Normal("cond_effect", mu=0, sigma=2 * y_scale, shape=2)
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=y_scale)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        cond_effect_full = pm.math.concatenate([[0.0], cond_effect])
        mu = (intercept + cond_effect_full[cond_idx_per_cell] + cell_re)[cell_idx]
        sigma = pm.HalfNormal("sigma", sigma=y_scale)
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace


def fit_negbinom(raw, metric="n_branches", target_accept=0.9):
    """Proper count-data model for n_branches -- log-link Negative Binomial
    GLM instead of forcing continuous Normal machinery onto discrete,
    over-dispersed counts."""
    d = raw.dropna(subset=[metric]).copy()
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[metric].values.astype(int)

    with pm.Model():
        intercept = pm.Normal("intercept", mu=np.log(y.mean() + 1), sigma=2)
        cond_effect = pm.Normal("cond_effect", mu=0, sigma=2, shape=2)
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        cond_effect_full = pm.math.concatenate([[0.0], cond_effect])
        eta = (intercept + cond_effect_full[cond_idx_per_cell] + cell_re)[cell_idx]
        mu = pm.math.exp(eta)
        alpha = pm.HalfNormal("alpha", sigma=5)  # dispersion -- smaller alpha = more overdispersion
        pm.NegativeBinomial("y_obs", mu=mu, alpha=alpha, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace


def summarize(trace, label):
    post = trace.posterior["cond_effect"]
    summary = az.summary(trace, var_names=["cond_effect"], hdi_prob=0.94)
    n_div = int(trace.sample_stats["diverging"].sum()) if "diverging" in trace.sample_stats else -1
    print(f"=== {label} ===  (divergences={n_div})")
    for i, name in enumerate(["BD", "BMP4"]):
        vals = post.isel(cond_effect_dim_0=i).values.flatten()
        p_negative = float((vals < 0).mean())
        p_positive = float((vals > 0).mean())
        row = summary.iloc[i]
        print(f"  Control vs {name}: posterior mean={row['mean']:+.4f}  "
              f"94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  "
              f"P(effect<0)={p_negative:.3f}  P(effect>0)={p_positive:.3f}  "
              f"r_hat={row['r_hat']:.3f}")
    print(flush=True)


def _main():
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells", flush=True)

    print("\n--- n_branches (Negative Binomial GLM, the fixed metric) ---", flush=True)
    trace = fit_negbinom(raw)
    summarize(trace, "n_branches (NegBinom)")

    print("--- skeleton_length_um (unchanged from v1) ---", flush=True)
    trace = fit_gaussian(raw, "skeleton_length_um", log_transform=True)
    summarize(trace, "skeleton_length_um (log1p, Normal)")

    print("--- elongation (unchanged from v1) ---", flush=True)
    trace = fit_gaussian(raw, "elongation", log_transform=False)
    summarize(trace, "elongation (Normal)")

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    _main()
