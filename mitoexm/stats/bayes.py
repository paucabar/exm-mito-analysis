"""Bayesian hierarchical GLMs on per-mitochondrion measurements (PyMC).

Model, per metric:
    y_ij ~ Likelihood(mu_ij, dispersion)
    link(mu_ij) = intercept + cond_effect[condition of cell j] + cell_re_j
    cell_re_j = cell_re_raw_j * cell_sigma        (non-centred random intercept per cell)
The first condition in the config is the reference level, so ``cond_effect`` is the effect
of the second condition on the link scale (log for Gamma / NegativeBinomial, logit for Beta).

Gamma dispersion: constant shape (alpha), so the SD scales with the mean (the standard Gamma
GLM). The snapshot code (c97da69) used a constant SD (PyMC mu/sigma form); that model failed the
adequacy check below (model-implied cell means up to 81 % off the observed ones) and was replaced
on 2026-12-09.

Adequacy check (every model): the posterior mean of each cell's implied mean,
inverse_link(intercept + cond_effect + cell_re), is compared with the observed mean of the
values the model was fitted to. Results go to model_check_cell_means.tsv and the summary
columns max_rel_dev_cell_mean / adequate; the bayes step fails if any model exceeds
adequacy_max_rel_dev. Convergence (r_hat, ESS) is reported in the 'converged' column.

Data handling (unchanged from export_bayesian_stats_paper.py, snapshot c97da69):
- Gamma: rows with a value <= 0 are dropped (e.g. objects without a skeleton have
  skeleton_length_um == 0).
- Beta: only rows with has_<metric> == True (if that column exists); values are clipped to
  [1e-4, 1 - 1e-4] (sphericity can exceed 1 by marching-cubes discretisation).
- NegativeBinomial: all rows.
Cells are indexed in sorted cell_id order; rows are in config order. Changing cell ids or
their order changes the MCMC draws (not the model).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import BAYES_PLAN
from .permutation import load_object_tables


def _sampler(cfg, target_accept=None, metric=None) -> dict:
    """NUTS settings from [bayes]; [bayes.metric_overrides.<metric>] replaces draws / tune /
    target_accept for that metric; an explicit ``target_accept`` (sensitivity refit) wins."""
    b = cfg.bayes
    s = dict(draws=b["draws"], tune=b["tune"], chains=b["chains"], target_accept=b["target_accept"],
             progressbar=False, random_seed=b["random_seed"])
    if metric is not None:
        s.update(b.get("metric_overrides", {}).get(metric, {}))
    if target_accept is not None:
        s["target_accept"] = target_accept
    return s


def _cell_indices(d, conditions):
    cells = sorted(d["cell"].unique())
    cell_idx = d["cell"].map({c: i for i, c in enumerate(cells)}).values
    cell_condition = d.groupby("cell")["condition"].first().reindex(cells).values
    cond_idx_per_cell = np.array([conditions.index(c) for c in cell_condition])
    return cells, cell_idx, cond_idx_per_cell


def _linear_predictor(pm, intercept_mu, n_cells, n_effects, cell_idx, cond_idx_per_cell):
    intercept = pm.Normal("intercept", mu=intercept_mu, sigma=2)
    cond_effect = pm.Normal("cond_effect", mu=0, sigma=2, shape=n_effects)
    cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
    cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=n_cells)
    cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
    cond_effect_full = pm.math.concatenate([[0.0], cond_effect])
    return (intercept + cond_effect_full[cond_idx_per_cell] + cell_re)[cell_idx]


def fit_gamma(raw, metric, conditions, sampler):
    """Log-link Gamma GLM with constant shape (continuous, positive, right-skewed);
    non-positive values dropped. Returns (trace, fitted data, data-handling note)."""
    import pymc as pm
    d = raw.dropna(subset=[metric]).copy()
    n_before = len(d)
    d = d[d[metric] > 0]
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d, conditions)
    y = d[metric].values
    with pm.Model():
        eta = _linear_predictor(pm, float(np.log(y.mean())), len(cells), len(conditions) - 1, cell_idx, cond_idx_per_cell)
        shape = pm.HalfNormal("shape", sigma=10)
        pm.Gamma("y_obs", alpha=shape, beta=shape / pm.math.exp(eta), observed=y)
        trace = pm.sample(**sampler)
    return trace, d, f"dropped {n_before - len(d)} non-positive"


def fit_beta(raw, metric, conditions, sampler):
    """Logit-link Beta GLM for (0, 1) metrics; values clipped into the open interval."""
    import pymc as pm
    d = raw.dropna(subset=[metric]).copy()
    has_col = f"has_{metric}"
    if has_col in d.columns:
        d = d[d[has_col].astype(bool)]
    n_clipped = int((d[metric] > 1.0).sum())
    eps = 1e-4
    d[metric] = d[metric].clip(lower=eps, upper=1.0 - eps)
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d, conditions)
    y = d[metric].values
    with pm.Model():
        eta = _linear_predictor(pm, float(np.log(y.mean() / (1 - y.mean()))), len(cells), len(conditions) - 1,
                                cell_idx, cond_idx_per_cell)
        mu = pm.math.invlogit(eta)
        kappa = pm.HalfNormal("kappa", sigma=50)
        pm.Beta("y_obs", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=y)
        trace = pm.sample(**sampler)
    return trace, d, f"clipped {n_clipped} >1"


def fit_negbinom(raw, metric, conditions, sampler):
    """Log-link Negative-Binomial GLM for over-dispersed counts (n_branches)."""
    import pymc as pm
    d = raw.dropna(subset=[metric]).copy()
    cells, cell_idx, cond_idx_per_cell = _cell_indices(d, conditions)
    y = d[metric].values.astype(int)
    with pm.Model():
        eta = _linear_predictor(pm, float(np.log(y.mean() + 1)), len(cells), len(conditions) - 1, cell_idx, cond_idx_per_cell)
        alpha = pm.HalfNormal("alpha", sigma=5)
        pm.NegativeBinomial("y_obs", mu=pm.math.exp(eta), alpha=alpha, observed=y)
        trace = pm.sample(**sampler)
    return trace, d, "none"


FITTERS = {"Gamma": fit_gamma, "Beta": fit_beta, "NegativeBinomial": fit_negbinom}

# Convergence thresholds for the informational 'converged' column (Vehtari et al. 2021).
MAX_R_HAT = 1.01
MIN_ESS_BULK = 400


def cell_mean_check(trace, d, metric, link, conditions) -> pd.DataFrame:
    """Model-implied vs observed mean per cell (adequacy check).

    d is the data the model was fitted to (after dropping/clipping). Returns one row per cell
    with the observed mean, the posterior mean of inverse_link(intercept + cond_effect +
    cell_re) and their relative deviation (model / observed - 1)."""
    cells, _, cond_idx_per_cell = _cell_indices(d, conditions)
    post = trace.posterior
    intercept = post["intercept"].values.reshape(-1)
    effect = post["cond_effect"].values.reshape(-1, len(conditions) - 1)
    cell_re = post["cell_re"].values.reshape(-1, len(cells))
    observed = d.groupby("cell")[metric].mean()
    rows = []
    for j, cell in enumerate(cells):
        k = cond_idx_per_cell[j]
        eta = intercept + (effect[:, k - 1] if k > 0 else 0.0) + cell_re[:, j]
        mu = 1.0 / (1.0 + np.exp(-eta)) if link == "logit" else np.exp(eta)
        model_mean = float(mu.mean())
        rows.append({"metric": metric, "cell": cell, "condition": conditions[k],
                     "observed_mean": float(observed[cell]), "model_mean": model_mean,
                     "rel_dev": model_mean / float(observed[cell]) - 1.0})
    return pd.DataFrame(rows)


def summarize(trace, metric, family, link, n_obs, handling, cfg, out_dir: Path, log,
              check: pd.DataFrame | None = None) -> dict:
    """Save the posterior, append one summary row to bayesian_glm_summary.tsv and log it."""
    import arviz as az
    conditions = cfg.conditions
    az.to_netcdf(trace, out_dir / f"trace_{metric}.nc")
    hdi = cfg.bayes["hdi_prob"]
    s = az.summary(trace, var_names=["cond_effect"], hdi_prob=hdi).iloc[0]
    lo_name, hi_name = f"hdi_{(1 - hdi) / 2 * 100:g}%", f"hdi_{(1 + hdi) / 2 * 100:g}%"
    vals = trace.posterior["cond_effect"].isel(cond_effect_dim_0=0).values.ravel()
    n_div = int(trace.sample_stats["diverging"].sum())
    ratio_name = "odds_ratio" if link == "logit" else "ratio"
    row = {
        "metric": metric, "family": family, "link": link,
        "comparison": f"{conditions[1]} vs {conditions[0]}",
        "n_objects": n_obs, "n_cells": len(cfg.cells), "data_handling": handling,
        "effect_mean": s["mean"], lo_name: s[lo_name], hi_name: s[hi_name],
        "ratio_type": ratio_name,
        "ratio_mean": float(np.exp(vals).mean()),
        f"ratio_{lo_name}": float(np.exp(s[lo_name])), f"ratio_{hi_name}": float(np.exp(s[hi_name])),
        "p_effect_lt0": float((vals < 0).mean()), "p_effect_gt0": float((vals > 0).mean()),
        "hdi_excludes_0": bool(s[lo_name] > 0 or s[hi_name] < 0),
        "r_hat": s["r_hat"], "ess_bulk": s["ess_bulk"], "divergences": n_div,
        "converged": bool(s["r_hat"] <= MAX_R_HAT and s["ess_bulk"] >= MIN_ESS_BULK),
    }
    if check is not None:
        max_dev = float(check["rel_dev"].abs().max())
        row["max_rel_dev_cell_mean"] = max_dev
        row["adequate"] = bool(max_dev <= cfg.bayes["adequacy_max_rel_dev"])
    summary_tsv = out_dir / "bayesian_glm_summary.tsv"
    pd.DataFrame([row]).to_csv(summary_tsv, sep="\t", index=False, mode="a", header=not summary_tsv.exists())
    log(f"=== {metric} ({family}, {link}) n={n_obs} [{handling}] ===")
    log(f"  {conditions[1]} vs {conditions[0]}: effect={row['effect_mean']:+.4f} "
        f"{hdi:.0%} HDI=[{row[lo_name]:.4f}, {row[hi_name]:.4f}]  "
        f"{ratio_name}={row['ratio_mean']:.3f} [{row[f'ratio_{lo_name}']:.3f}, {row[f'ratio_{hi_name}']:.3f}]  "
        f"P(<0)={row['p_effect_lt0']:.3f}  r_hat={row['r_hat']:.3f}  "
        f"ess={row['ess_bulk']:.0f}  div={n_div}  converged={row['converged']}")
    if check is not None:
        log(f"  adequacy: max |model/observed - 1| of cell means = {row['max_rel_dev_cell_mean']:.3f} "
            f"(limit {cfg.bayes['adequacy_max_rel_dev']}) -> {'OK' if row['adequate'] else 'FAILED'}")
    log("")
    return row


def _check_two_conditions(cfg):
    if len(cfg.conditions) != 2:
        raise ValueError("the Bayesian models here compare exactly two conditions "
                         f"(config lists {cfg.conditions})")


def run_all(cfg, out_dir: Path, log) -> list[str]:
    """Fit every model in BAYES_PLAN (fast continuous metrics first, count model last).

    Returns the metrics whose model failed the adequacy check (empty list = all passed)."""
    _check_two_conditions(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_tsv = out_dir / "bayesian_glm_summary.tsv"
    check_tsv = out_dir / "model_check_cell_means.tsv"
    for f in (summary_tsv, check_tsv):
        if f.exists():
            f.unlink()  # only reached with --overwrite (guarded by the caller)
    raw = load_object_tables(cfg.path("output_dir"), cfg.cells)
    log(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells "
        f"({raw.groupby('condition')['cell'].nunique().to_dict()}); sampler {_sampler(cfg)}")
    failed = []
    for metric, family, link in BAYES_PLAN:
        sampler = _sampler(cfg, metric=metric)
        log(f"--- fitting {metric} ---" + (f" (sampler override: {cfg.bayes['metric_overrides'][metric]})"
                                             if metric in cfg.bayes.get("metric_overrides", {}) else ""))
        trace, d, handling = FITTERS[family](raw, metric, cfg.conditions, sampler)
        check = cell_mean_check(trace, d, metric, link, cfg.conditions)
        check.to_csv(check_tsv, sep="\t", index=False, mode="a", header=not check_tsv.exists())
        row = summarize(trace, metric, family, link, len(d), handling, cfg, out_dir, log, check=check)
        if not row["adequate"]:
            failed.append(metric)
    log("ALL DONE" if not failed else f"ALL FITTED; adequacy check FAILED for: {', '.join(failed)}")
    return failed


def run_sensitivity(cfg, out_dir: Path, log) -> None:
    """Refit elongation_index with a higher target_accept (fewer divergences) to check that
    the HDI does not move. Writes trace_elongation_index_ta095.nc and
    check_elongation_index_ta095.txt (file names kept from the paper run)."""
    import arviz as az
    _check_two_conditions(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    ta = cfg.bayes["sensitivity_target_accept"]
    raw = load_object_tables(cfg.path("output_dir"), cfg.cells)
    trace, d, handling = fit_gamma(raw, "elongation_index", cfg.conditions, _sampler(cfg, target_accept=ta))
    n_obs = len(d)
    az.to_netcdf(trace, out_dir / "trace_elongation_index_ta095.nc")
    hdi = cfg.bayes["hdi_prob"]
    lo_name, hi_name = f"hdi_{(1 - hdi) / 2 * 100:g}%", f"hdi_{(1 + hdi) / 2 * 100:g}%"
    s = az.summary(trace, var_names=["cond_effect"], hdi_prob=hdi).iloc[0]
    vals = trace.posterior["cond_effect"].values.ravel()
    line = (f"elongation_index target_accept={ta} n={n_obs}: effect={s['mean']:+.4f} "
            f"{hdi:.0%} HDI=[{s[lo_name]:.4f}, {s[hi_name]:.4f}] "
            f"ratio={np.exp(vals).mean():.3f} [{np.exp(s[lo_name]):.3f}, {np.exp(s[hi_name]):.3f}] "
            f"P(<0)={(vals < 0).mean():.3f} r_hat={s['r_hat']:.3f} ess={s['ess_bulk']:.0f} "
            f"div={int(trace.sample_stats['diverging'].sum())}")
    log(line)
    (out_dir / "check_elongation_index_ta095.txt").write_text(line + "\n", encoding="utf-8")
