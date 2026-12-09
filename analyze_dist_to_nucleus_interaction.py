"""
Follow-up to analyze_dist_to_nucleus.py: does the feature-vs-distance-to-
nucleus relationship differ BY CONDITION -- i.e. is the SLOPE itself
different for Control/BD/BMP4, not just the pooled average?

Originally built for sphericity alone (the one feature whose pooled GLM
slope robustly excluded zero, HDI [0.048, 0.107]) -- that run found Control
and BMP4 share essentially the same slope (interaction HDI centered on 0),
while BD's own slope wasn't significant and came CLOSE to (but didn't quite)
differing from Control's. Generalized to all 5 features on the user's
explicit follow-up ("is BD generally weaker, not just for sphericity") --
pooling across conditions in analyze_dist_to_nucleus.py could in principle
mask a real per-condition effect for a feature that showed nothing pooled
(e.g. opposite-sign slopes in different conditions cancelling out).

Same Beta/Gamma/Negative-Binomial GLM families (matched to each feature,
same as analyze_dist_to_nucleus.py/export_bayesian_stats_v2.py/v3.py) +
(1|cell) random intercept + within-cell-centered predictor, but with
intercept and slope both getting a condition main effect / interaction
(2 deltas each, BD/BMP4 vs Control). The actual interaction test is
`slope_delta` -- does BD's (or BMP4's) slope differ from Control's -- not
just whether each condition's own slope excludes zero individually.

Run: python analyze_dist_to_nucleus_interaction.py   (mito-stats conda env)
"""
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt

from analyze_dist_to_nucleus import load_all, COMPARISON_DIR, COND_COLOR, FEATURES

CONDITIONS = ["Control", "BD", "BMP4"]
FAMILY = {
    "volume_um3": "gamma",
    "n_branches": "negbinom",
    "sphericity": "beta",
    "solidity": "beta",
    "elongation_index": "gamma",
}


def _indices(d):
    cells = sorted(d["cell"].unique())
    cell_idx = d["cell"].map({c: i for i, c in enumerate(cells)}).values
    cond_idx = d["condition"].map({c: i for i, c in enumerate(CONDITIONS)}).values
    return cells, cell_idx, cond_idx


def _standardize_x_within_cell(d):
    """Same within-cell group-mean-centering as analyze_dist_to_nucleus.py's
    _standardize_x -- confirmed (by rerunning the pooled sphericity model
    with vs without it) not to change the pooled result much, but kept for
    the same principled reason: isolates the within-cell relationship rather
    than letting a between-cell difference in typical dist_to_nucleus_um
    leak into the slope estimate."""
    cell_means = d.groupby("cell")["dist_to_nucleus_um"].transform("mean")
    centered = d["dist_to_nucleus_um"] - cell_means
    x_std = centered.std()
    return (centered / x_std).values


def fit_interaction_beta(raw, metric, target_accept=0.95):
    d = raw.dropna(subset=[metric, "dist_to_nucleus_um"]).copy()
    has_col = f"has_{metric}"
    if has_col in d.columns:
        d = d[d[has_col].astype(bool)]
    n_note = int((d[metric] > 1.0).sum())
    eps = 1e-4
    d[metric] = d[metric].clip(lower=eps, upper=1.0 - eps)
    y_mean = d[metric].mean()
    logit_y_mean = float(np.log(y_mean / (1 - y_mean)))

    with pm.Model():
        cells, cell_idx, cond_idx = _indices(d)
        x_z = _standardize_x_within_cell(d)
        y = d[metric].values
        intercept = pm.Normal("intercept", mu=logit_y_mean, sigma=2)
        cond_intercept_delta = pm.Normal("cond_intercept_delta", mu=0, sigma=2, shape=2)
        slope_control = pm.Normal("slope_control", mu=0, sigma=2)
        slope_delta = pm.Normal("slope_delta", mu=0, sigma=2, shape=2)
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        pm.Deterministic("slope_BD", slope_control + slope_delta[0])
        pm.Deterministic("slope_BMP4", slope_control + slope_delta[1])
        intercept_full = pm.math.concatenate([[0.0], cond_intercept_delta])
        slope_full = pm.math.concatenate([[0.0], slope_delta])
        eta = intercept + intercept_full[cond_idx] + (slope_control + slope_full[cond_idx]) * x_z + cell_re[cell_idx]
        mu = pm.math.invlogit(eta)
        kappa = pm.HalfNormal("kappa", sigma=50)
        pm.Beta("y_obs", alpha=mu * kappa, beta=(1 - mu) * kappa, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept, progressbar=False, random_seed=0)
    return trace, f"clipped {n_note} obs >1.0" if n_note else ""


def fit_interaction_gamma(raw, metric, target_accept=0.95):
    d = raw.dropna(subset=[metric, "dist_to_nucleus_um"]).copy()
    n_before = len(d)
    d = d[d[metric] > 0]
    n_dropped = n_before - len(d)
    y_scale = d[metric].std()
    log_y_mean = float(np.log(d[metric].mean()))

    with pm.Model():
        cells, cell_idx, cond_idx = _indices(d)
        x_z = _standardize_x_within_cell(d)
        y = d[metric].values
        intercept = pm.Normal("intercept", mu=log_y_mean, sigma=2)
        cond_intercept_delta = pm.Normal("cond_intercept_delta", mu=0, sigma=2, shape=2)
        slope_control = pm.Normal("slope_control", mu=0, sigma=2)
        slope_delta = pm.Normal("slope_delta", mu=0, sigma=2, shape=2)
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        pm.Deterministic("slope_BD", slope_control + slope_delta[0])
        pm.Deterministic("slope_BMP4", slope_control + slope_delta[1])
        intercept_full = pm.math.concatenate([[0.0], cond_intercept_delta])
        slope_full = pm.math.concatenate([[0.0], slope_delta])
        eta = intercept + intercept_full[cond_idx] + (slope_control + slope_full[cond_idx]) * x_z + cell_re[cell_idx]
        mu = pm.math.exp(eta)
        sigma = pm.HalfNormal("sigma", sigma=y_scale)
        pm.Gamma("y_obs", mu=mu, sigma=sigma, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept, progressbar=False, random_seed=0)
    return trace, f"dropped {n_dropped} non-positive obs" if n_dropped else ""


def fit_interaction_negbinom(raw, metric="n_branches", target_accept=0.95):
    d = raw.dropna(subset=[metric, "dist_to_nucleus_um"]).copy()

    with pm.Model():
        cells, cell_idx, cond_idx = _indices(d)
        x_z = _standardize_x_within_cell(d)
        y = d[metric].values.astype(int)
        intercept = pm.Normal("intercept", mu=np.log(y.mean() + 1), sigma=2)
        cond_intercept_delta = pm.Normal("cond_intercept_delta", mu=0, sigma=2, shape=2)
        slope_control = pm.Normal("slope_control", mu=0, sigma=2)
        slope_delta = pm.Normal("slope_delta", mu=0, sigma=2, shape=2)
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=1)
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)
        pm.Deterministic("slope_BD", slope_control + slope_delta[0])
        pm.Deterministic("slope_BMP4", slope_control + slope_delta[1])
        intercept_full = pm.math.concatenate([[0.0], cond_intercept_delta])
        slope_full = pm.math.concatenate([[0.0], slope_delta])
        eta = intercept + intercept_full[cond_idx] + (slope_control + slope_full[cond_idx]) * x_z + cell_re[cell_idx]
        mu = pm.math.exp(eta)
        alpha = pm.HalfNormal("alpha", sigma=5)
        pm.NegativeBinomial("y_obs", mu=mu, alpha=alpha, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept, progressbar=False, random_seed=0)
    return trace, ""


FIT_FUNCS = {"beta": fit_interaction_beta, "gamma": fit_interaction_gamma, "negbinom": fit_interaction_negbinom}


def report_slope(trace, var_name, label):
    summary = az.summary(trace, var_names=[var_name], hdi_prob=0.94)
    row = summary.iloc[0]
    post = trace.posterior[var_name].values.flatten()
    p_pos, p_neg = float((post > 0).mean()), float((post < 0).mean())
    excludes_zero = bool(row["hdi_3%"] > 0 or row["hdi_97%"] < 0)
    print(f"  {label}: posterior mean={row['mean']:+.4f}  94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  "
          f"P(>0)={p_pos:.3f}  P(<0)={p_neg:.3f}  r_hat={row['r_hat']:.3f}  "
          f"{'EXCLUDES ZERO' if excludes_zero else ''}", flush=True)
    return {"label": label, "posterior_mean": float(row["mean"]), "hdi_3%": float(row["hdi_3%"]),
            "hdi_97%": float(row["hdi_97%"]), "p_positive": p_pos, "p_negative": p_neg,
            "r_hat": float(row["r_hat"]), "hdi_excludes_zero": excludes_zero}


def plot_condition_slopes(all_rows, out_path):
    features = list(dict.fromkeys(r["feature"] for r in all_rows))
    fig, axes = plt.subplots(len(features), 1, figsize=(6, 2.6 * len(features)), squeeze=False)
    for ax_row, feature in zip(axes, features):
        ax = ax_row[0]
        rows = [r for r in all_rows if r["feature"] == feature]
        for i, r in enumerate(rows):
            cond = r["label"].replace(" (per-condition slope)", "")
            color = COND_COLOR.get(cond, "#333333")
            ax.errorbar(r["posterior_mean"], i, xerr=[[r["posterior_mean"] - r["hdi_3%"]], [r["hdi_97%"] - r["posterior_mean"]]],
                         fmt="o", color=color, capsize=4, markersize=7)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r["label"].replace(" (per-condition slope)", "") for r in rows])
        ax.set_title(feature, fontsize=10)
    fig.suptitle("Per-condition slope vs within-cell dist_to_nucleus_um (link scale, per 1-SD)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path}")


def _main():
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells\n", flush=True)

    all_slope_rows = []
    all_interaction_rows = []
    for metric in FEATURES:
        family = FAMILY[metric]
        print(f"--- {metric} ~ dist_to_nucleus_um * condition ({family} GLM) ---", flush=True)
        trace, note = FIT_FUNCS[family](raw, metric)
        n_div = int(trace.sample_stats["diverging"].sum())
        print(f"(divergences={n_div}{', ' + note if note else ''})\n", flush=True)

        print("  Per-condition slopes:", flush=True)
        for cond, var_name in [("Control", "slope_control"), ("BD", "slope_BD"), ("BMP4", "slope_BMP4")]:
            row = report_slope(trace, var_name, f"{cond} (per-condition slope)")
            row["feature"] = metric
            all_slope_rows.append(row)

        print("  Interaction test (slope difference from Control):", flush=True)
        summary = az.summary(trace, var_names=["slope_delta"], hdi_prob=0.94)
        post_delta = trace.posterior["slope_delta"]
        for i, name in enumerate(["BD", "BMP4"]):
            vals = post_delta.isel(slope_delta_dim_0=i).values.flatten()
            row = summary.iloc[i]
            p_pos, p_neg = float((vals > 0).mean()), float((vals < 0).mean())
            excludes_zero = bool(row["hdi_3%"] > 0 or row["hdi_97%"] < 0)
            print(f"    {name} slope - Control slope: posterior mean={row['mean']:+.4f}  "
                  f"94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  P(>0)={p_pos:.3f}  P(<0)={p_neg:.3f}  "
                  f"{'EXCLUDES ZERO' if excludes_zero else ''}", flush=True)
            all_interaction_rows.append({"feature": metric, "comparison": f"{name} slope - Control slope",
                                          "posterior_mean": float(row["mean"]), "hdi_3%": float(row["hdi_3%"]),
                                          "hdi_97%": float(row["hdi_97%"]), "p_positive": p_pos, "p_negative": p_neg,
                                          "hdi_excludes_zero": excludes_zero})
        print(flush=True)

    out_dir = COMPARISON_DIR
    pd.DataFrame(all_slope_rows).to_csv(out_dir / "dist_to_nucleus_percond_slopes.tsv", sep="\t", index=False)
    pd.DataFrame(all_interaction_rows).to_csv(out_dir / "dist_to_nucleus_interaction.tsv", sep="\t", index=False)
    plot_condition_slopes(all_slope_rows, out_dir / "dist_to_nucleus_percond_slopes.png")
    print(f"wrote {out_dir / 'dist_to_nucleus_percond_slopes.tsv'} and dist_to_nucleus_interaction.tsv")

    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()
