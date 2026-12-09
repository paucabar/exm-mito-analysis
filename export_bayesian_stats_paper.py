"""
Bayesian hierarchical GLMs for the mCAT paper: Control vs BMP4 only (6 cells).

Same model structure, priors and sampler settings as export_bayesian_stats_v3.py
(Gamma / Beta GLMs) and export_bayesian_stats_v2.py (Negative-Binomial GLM for
n_branches), refitted on the two conditions reported in the paper. The 9-cell,
3-condition analysis (with the BD coculture) stays in v2/v3 untouched; the
paper has no coculture, so its between-cell variance must be estimated from
the Control and BMP4 cells alone.

Model, per metric:
    y_ij ~ Likelihood(mu_ij, dispersion)
    link(mu_ij) = intercept + cond_effect[condition of cell j] + cell_re_j
    cell_re_j = cell_re_raw_j * cell_sigma   (non-centred random intercept per cell)
with Control as the reference level, so cond_effect is the BMP4 effect on the
link scale (log for Gamma / NegBinom, logit for Beta).

Outputs (outputs_final/comparison/paper_ctrl_bmp4/):
    bayesian_glm_summary.tsv   one row per metric, appended after each fit
    trace_<metric>.nc          full posterior (ArviZ InferenceData, NetCDF)

Run in the mito-stats env from the repo root:
    python export_bayesian_stats_paper.py
Continuous metrics run first (fast); n_branches (NegBinom) runs last (hours).
"""
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from pathlib import Path

DATA_ROOT = Path("outputs_final")
OUT_DIR = DATA_ROOT / "comparison" / "paper_ctrl_bmp4"
SUMMARY_TSV = OUT_DIR / "bayesian_glm_summary.tsv"

FILE_MAP = {
    "nmat_nhs_tom20_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat_cell1"),
    "nmat_nhs_tom20_airyscanprocessing/cell2/mito_features.tsv": ("Control", "nmat_cell2"),
    "nmat_nhs_tom20_2_airyscanprocessing/cell1/mito_features.tsv": ("Control", "nmat2"),
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_cx43_1"),
    "nbmp_tom20_2_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_2"),
    "nbmp_tom20_3_airyscan_processing/cell1/mito_features.tsv": ("BMP4", "nbmp_tom20_3"),
}
CONDITIONS = ["Control", "BMP4"]          # first = reference level
N_EFFECTS = len(CONDITIONS) - 1
SAMPLER = dict(draws=2000, tune=2000, chains=4, target_accept=0.9,
               progressbar=False, random_seed=0)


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
    cell_condition = d.groupby("cell")["condition"].first().reindex(cells).values
    cond_idx_per_cell = np.array([CONDITIONS.index(c) for c in cell_condition])
    return cells, cell_idx, cond_idx_per_cell


def _linear_predictor(intercept_mu, n_cells, cell_idx, cond_idx_per_cell):
    """Shared hierarchical structure: intercept + condition effect + cell random intercept."""
    intercept = pm.Normal("intercept", mu=intercept_mu, sigma=2)
    cond_effect = pm.Normal("cond_effect", mu=0, sigma=2, shape=N_EFFECTS)
    cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
    cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=n_cells)
    cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
    cond_effect_full = pm.math.concatenate([[0.0], cond_effect])
    return (intercept + cond_effect_full[cond_idx_per_cell] + cell_re)[cell_idx]


def fit_gamma(raw, metric):
    """Log-link Gamma GLM for continuous, positive, right-skewed metrics.
    Non-positive values fall outside Gamma support and are dropped (as in v3)."""
    d = raw.dropna(subset=[metric]).copy()
    n_before = len(d)
    d = d[d[metric] > 0]
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[metric].values
    with pm.Model():
        eta = _linear_predictor(float(np.log(y.mean())), len(cells), cell_idx, cond_idx_per_cell)
        sigma = pm.HalfNormal("sigma", sigma=y.std())
        pm.Gamma("y_obs", mu=pm.math.exp(eta), sigma=sigma, observed=y)
        trace = pm.sample(**SAMPLER)
    return trace, len(d), f"dropped {n_before - len(d)} non-positive"


def fit_beta(raw, metric):
    """Logit-link Beta GLM for bounded (0, 1) metrics (sphericity, solidity).
    Values > 1 are marching-cubes discretisation noise and are clipped to 1,
    then all values nudged into the open interval (as in v3)."""
    d = raw.dropna(subset=[metric]).copy()
    has_col = f"has_{metric}"
    if has_col in d.columns:
        d = d[d[has_col].astype(bool)]
    n_clipped = int((d[metric] > 1.0).sum())
    eps = 1e-4
    d[metric] = d[metric].clip(lower=eps, upper=1.0 - eps)
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[metric].values
    with pm.Model():
        eta = _linear_predictor(float(np.log(y.mean() / (1 - y.mean()))), len(cells),
                                cell_idx, cond_idx_per_cell)
        mu = pm.math.invlogit(eta)
        kappa = pm.HalfNormal("kappa", sigma=50)
        pm.Beta("y_obs", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=y)
        trace = pm.sample(**SAMPLER)
    return trace, len(d), f"clipped {n_clipped} >1"


def fit_negbinom(raw, metric):
    """Log-link Negative-Binomial GLM for over-dispersed counts (n_branches), as in v2."""
    d = raw.dropna(subset=[metric]).copy()
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d)
    y = d[metric].values.astype(int)
    with pm.Model():
        eta = _linear_predictor(float(np.log(y.mean() + 1)), len(cells), cell_idx, cond_idx_per_cell)
        alpha = pm.HalfNormal("alpha", sigma=5)
        pm.NegativeBinomial("y_obs", mu=pm.math.exp(eta), alpha=alpha, observed=y)
        trace = pm.sample(**SAMPLER)
    return trace, len(d), "none"


def summarize(trace, metric, family, link, n_obs, handling):
    """Print and append one summary row; save the full posterior."""
    az.to_netcdf(trace, OUT_DIR / f"trace_{metric}.nc")
    s = az.summary(trace, var_names=["cond_effect"], hdi_prob=0.94).iloc[0]
    vals = trace.posterior["cond_effect"].isel(cond_effect_dim_0=0).values.ravel()
    n_div = int(trace.sample_stats["diverging"].sum())
    ratio_name = "odds_ratio" if link == "logit" else "ratio"
    row = {
        "metric": metric, "family": family, "link": link,
        "comparison": f"{CONDITIONS[1]} vs {CONDITIONS[0]}",
        "n_objects": n_obs, "n_cells": len(FILE_MAP), "data_handling": handling,
        "effect_mean": s["mean"], "hdi_3%": s["hdi_3%"], "hdi_97%": s["hdi_97%"],
        "ratio_type": ratio_name,
        "ratio_mean": float(np.exp(vals).mean()),
        "ratio_hdi_3%": float(np.exp(s["hdi_3%"])), "ratio_hdi_97%": float(np.exp(s["hdi_97%"])),
        "p_effect_lt0": float((vals < 0).mean()), "p_effect_gt0": float((vals > 0).mean()),
        "hdi_excludes_0": bool(s["hdi_3%"] > 0 or s["hdi_97%"] < 0),
        "r_hat": s["r_hat"], "ess_bulk": s["ess_bulk"], "divergences": n_div,
    }
    pd.DataFrame([row]).to_csv(SUMMARY_TSV, sep="\t", index=False, mode="a",
                               header=not SUMMARY_TSV.exists())
    print(f"=== {metric} ({family}, {link}) n={n_obs} [{handling}] ===", flush=True)
    print(f"  BMP4 vs Control: effect={row['effect_mean']:+.4f} "
          f"94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  "
          f"{ratio_name}={row['ratio_mean']:.3f} [{row['ratio_hdi_3%']:.3f}, {row['ratio_hdi_97%']:.3f}]  "
          f"P(<0)={row['p_effect_lt0']:.3f}  r_hat={row['r_hat']:.3f}  "
          f"ess={row['ess_bulk']:.0f}  div={n_div}\n", flush=True)


def _main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SUMMARY_TSV.exists():
        raise FileExistsError(f"{SUMMARY_TSV} exists; move it aside before re-running")
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells "
          f"({raw.groupby('condition')['cell'].nunique().to_dict()})", flush=True)

    plan = [  # fast continuous metrics first, slow count model last
        ("skeleton_length_um", fit_gamma, "Gamma", "log"),
        ("elongation_index", fit_gamma, "Gamma", "log"),
        ("volume_um3", fit_gamma, "Gamma", "log"),
        ("sphericity", fit_beta, "Beta", "logit"),
        ("solidity", fit_beta, "Beta", "logit"),
        ("n_branches", fit_negbinom, "NegativeBinomial", "log"),
    ]
    for metric, fit, family, link in plan:
        print(f"--- fitting {metric} ---", flush=True)
        trace, n_obs, handling = fit(raw, metric)
        summarize(trace, metric, family, link, n_obs, handling)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    _main()
