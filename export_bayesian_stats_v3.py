"""
v3 of export_bayesian_stats.py -- matched-likelihood GLMs for the metrics
not suited to a plain log1p+Normal shortcut: Gamma (log link) for the
continuous, strictly-positive, right-skewed metrics (skeleton_length_um,
elongation, volume_um3), and Beta (logit link) for sphericity, the one
metric here with bounded-(0,1) support rather than (0, inf).

v1 modeled the Gamma-eligible metrics as log1p(x) + Normal. That's a common
shortcut, but checking the actual data shows it doesn't fully work: even
after log1p, both metrics are still skewed (skew=1.53 for skeleton_length_um,
1.38 for elongation, vs. 6.17/3.26 raw) -- and log1p+Normal still lets the
model imagine negative raw lengths/elongation in the tails, which are
impossible. Same reasoning as why NegBinom replaced Normal-on-log1p for
n_branches in v2: match the likelihood to the data's actual support and
shape instead of transforming and hoping a Normal fits.

Gamma (log link, mu/sigma parametrization) is the standard GLM choice for
continuous positive right-skewed data -- support is (0, inf), matching
skeleton_length_um/elongation/volume_um3's real range. Beta (logit link,
mu/kappa parametrization) is the correct analogue for sphericity -- Gamma
would let the model's posterior predictive imagine sphericity > 1, which is
dimensionally meaningless (a perfect sphere is the mathematical ceiling of
the Wadell sphericity formula). See fit_beta()'s docstring for how the
handful of real sphericity>1 values (marching-cubes discretization noise)
are handled.

skeleton_length_um has 8/1324 (0.6%) exact zeros, which fall outside Gamma's
support -- these are dropped (single-voxel fragments with no meaningful
skeleton), not modeled with a hurdle component, since they're a negligible
fraction. elongation and volume_um3 have no zero/negative values, so no
dropping needed there.

n_branches is NOT covered here -- that's discrete count data, already
correctly handled by v2's Negative-Binomial GLM.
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


def fit_gamma(raw, metric, target_accept=0.9):
    """Log-link Gamma GLM for continuous, positive, right-skewed metrics."""
    d = raw.dropna(subset=[metric]).copy()
    n_before = len(d)
    d = d[d[metric] > 0]
    n_dropped = n_before - len(d)

    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[metric].values
    y_scale = y.std()
    log_y_mean = float(np.log(y.mean()))

    with pm.Model():
        intercept = pm.Normal("intercept", mu=log_y_mean, sigma=2)
        cond_effect = pm.Normal("cond_effect", mu=0, sigma=2, shape=2)  # [BD, BMP4] vs Control, log scale
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        cond_effect_full = pm.math.concatenate([[0.0], cond_effect])
        eta = (intercept + cond_effect_full[cond_idx_per_cell] + cell_re)[cell_idx]
        mu = pm.math.exp(eta)
        sigma = pm.HalfNormal("sigma", sigma=y_scale)  # Gamma scale (mu/sigma parametrization)
        pm.Gamma("y_obs", mu=mu, sigma=sigma, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace, n_dropped


def fit_beta(raw, metric, target_accept=0.9):
    """Logit-link Beta GLM for a bounded-(0,1) proportion-like metric
    (sphericity, solidity). Gamma (unbounded above) is the wrong family here
    -- it would let the model's posterior predictive imagine values > 1,
    which is dimensionally meaningless (1.0 is the mathematical ceiling of
    both the Wadell sphericity formula and a convex-hull-relative solidity).

    Real sphericity values run up to 1.255 in this dataset -- confirmed
    marching-cubes surface-area discretization noise on small/near-spherical
    objects (mesh_surface_area slightly underestimates true surface area for
    a coarse, highly-curved mesh), not a genuine value above the ceiling.
    Clipped to 1.0 (same precedent as utils.py's existing solidity>1 clip,
    same underlying cause: a numerical artifact around a hard geometric
    bound -- solidity is already clipped upstream in utils.py, so this is a
    no-op safety net for it, not a second independent clip). Beta's support
    is the OPEN interval (0,1), so exact 0/1 values (post-clip) are nudged
    inward by a negligible epsilon -- same spirit as fit_gamma() dropping
    exact-zero skeleton_length_um rows rather than building a
    boundary-inflated model for a negligible fraction of points.
    """
    d = raw.dropna(subset=[metric]).copy()
    has_col = f"has_{metric}"
    if has_col in d.columns:
        d = d[d[has_col].astype(bool)]
    n_clipped = int((d[metric] > 1.0).sum())
    eps = 1e-4
    d[metric] = d[metric].clip(lower=eps, upper=1.0 - eps)

    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[metric].values
    y_mean = y.mean()
    logit_y_mean = float(np.log(y_mean / (1 - y_mean)))

    with pm.Model():
        intercept = pm.Normal("intercept", mu=logit_y_mean, sigma=2)
        cond_effect = pm.Normal("cond_effect", mu=0, sigma=2, shape=2)  # [BD, BMP4] vs Control, logit scale
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        cond_effect_full = pm.math.concatenate([[0.0], cond_effect])
        eta = (intercept + cond_effect_full[cond_idx_per_cell] + cell_re)[cell_idx]
        mu = pm.math.invlogit(eta)
        kappa = pm.HalfNormal("kappa", sigma=50)  # Beta concentration (dispersion nuisance param)
        pm.Beta("y_obs", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace, n_clipped


def summarize(trace, label, note=""):
    post = trace.posterior["cond_effect"]
    summary = az.summary(trace, var_names=["cond_effect"], hdi_prob=0.94)
    n_div = int(trace.sample_stats["diverging"].sum()) if "diverging" in trace.sample_stats else -1
    print(f"=== {label} ===  (divergences={n_div}){note}", flush=True)
    for i, name in enumerate(["BD", "BMP4"]):
        vals = post.isel(cond_effect_dim_0=i).values.flatten()
        p_negative = float((vals < 0).mean())
        p_positive = float((vals > 0).mean())
        row = summary.iloc[i]
        print(f"  Control vs {name}: posterior mean={row['mean']:+.4f}  "
              f"94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  "
              f"P(effect<0)={p_negative:.3f}  P(effect>0)={p_positive:.3f}  "
              f"r_hat={row['r_hat']:.3f}", flush=True)
    print(flush=True)


def _main():
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells", flush=True)

    print("\n--- skeleton_length_um (Gamma GLM, log link) ---", flush=True)
    trace, n_dropped = fit_gamma(raw, "skeleton_length_um")
    note = f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""
    summarize(trace, "skeleton_length_um (Gamma)", note)

    print("--- elongation (Gamma GLM, log link) ---", flush=True)
    trace, n_dropped = fit_gamma(raw, "elongation")
    note = f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""
    summarize(trace, "elongation (Gamma)", note)

    print("--- volume_um3 (Gamma GLM, log link) ---", flush=True)
    trace, n_dropped = fit_gamma(raw, "volume_um3")
    note = f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""
    summarize(trace, "volume_um3 (Gamma)", note)

    print("--- sphericity (Beta GLM, logit link) ---", flush=True)
    trace, n_clipped = fit_beta(raw, "sphericity")
    note = f"  (clipped {n_clipped} obs >1.0 down to 1.0)" if n_clipped else ""
    summarize(trace, "sphericity (Beta)", note)

    print("--- solidity (Beta GLM, logit link) ---", flush=True)
    trace, n_clipped = fit_beta(raw, "solidity")
    note = f"  (clipped {n_clipped} obs >1.0 down to 1.0)" if n_clipped else ""
    summarize(trace, "solidity (Beta)", note)

    print("--- elongation_index (Gamma GLM, log link -- corrected major/middle ratio) ---", flush=True)
    trace, n_dropped = fit_gamma(raw, "elongation_index")
    note = f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""
    summarize(trace, "elongation_index (Gamma)", note)

    print("--- flatness_index (Gamma GLM, log link -- middle/minor ratio) ---", flush=True)
    trace, n_dropped = fit_gamma(raw, "flatness_index")
    note = f"  (dropped {n_dropped} non-positive obs)" if n_dropped else ""
    summarize(trace, "flatness_index (Gamma)", note)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    _main()
