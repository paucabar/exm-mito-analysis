"""
Bayesian hierarchical model -- same structure as export_mixedlm_stats.py
(metric ~ condition, cell as a random intercept) but with a proper prior on
the between-cell variance instead of a single point-estimate MLE. This is
what fixes the frequentist model's actual failure mode: with only 9 cells,
the MLE for the random-effects variance kept collapsing to a degenerate
zero-variance boundary solution (or landing on wildly different values
depending on optimizer) -- a weakly-informative HalfNormal prior on that
variance regularizes away from that boundary without forcing a particular
answer, and properly propagates the genuine uncertainty into the posterior
instead of reporting a falsely-precise point estimate.

Does NOT "compensate" for having only 9 cells -- with this little data the
posterior for the condition effect should come out wide (probably including
near-zero), similar in spirit to what the exact permutation test already
showed. The value here is a more honest, non-degenerate uncertainty
estimate and a directional probability statement (e.g. "82% probability
Control > BD"), not manufactured significance.

Runs in the `mito-stats` env (pymc + arviz, no C compiler available on this
machine -- PyTensor falls back to its Python backend, confirmed fine for a
model this small: a few seconds per fit).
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
# whole-image Control replicate, no split code path -- always the original.
NMAT2_PATH = Path("outputs") / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"

METRICS = [
    ("skeleton_length_um", True),
    ("n_branches", True),
    ("elongation", False),
]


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


def fit_one(raw, metric, log_transform):
    col = f"log1p_{metric}" if log_transform else metric
    if log_transform:
        raw[col] = np.log1p(raw[metric])
    d = raw.dropna(subset=[col]).copy()

    cells = sorted(d["cell"].unique())
    cell_idx = d["cell"].map({c: i for i, c in enumerate(cells)}).values
    cell_condition = d.groupby("cell")["condition"].first().reindex(cells).values
    conditions = ["Control", "BD", "BMP4"]
    cond_idx_per_cell = np.array([conditions.index(c) for c in cell_condition])
    y = d[col].values
    y_scale = y.std()  # for weakly-informative priors scaled to the data's own magnitude

    with pm.Model() as model:
        intercept = pm.Normal("intercept", mu=y.mean(), sigma=2 * y_scale)
        cond_effect = pm.Normal("cond_effect", mu=0, sigma=2 * y_scale, shape=2)  # [BD, BMP4] vs Control
        cell_sigma = pm.HalfNormal("cell_sigma", sigma=y_scale)  # the key regularizer -- no boundary collapse
        cell_re_raw = pm.Normal("cell_re_raw", mu=0, sigma=1, shape=len(cells))
        cell_re = pm.Deterministic("cell_re", cell_re_raw * cell_sigma)

        cond_effect_full = pm.math.concatenate([[0.0], cond_effect])  # Control is the reference, effect=0
        mu_per_cell = intercept + cond_effect_full[cond_idx_per_cell] + cell_re
        mu = mu_per_cell[cell_idx]

        sigma = pm.HalfNormal("sigma", sigma=y_scale)
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)

        trace = pm.sample(2000, tune=2000, chains=4, target_accept=0.95, progressbar=False, random_seed=0)

    return trace


def summarize(trace, metric_label):
    post = trace.posterior["cond_effect"]
    summary = az.summary(trace, var_names=["cond_effect"], hdi_prob=0.94)
    print(f"=== {metric_label} ===")
    for i, name in enumerate(["BD", "BMP4"]):
        vals = post.isel(cond_effect_dim_0=i).values.flatten()
        p_negative = float((vals < 0).mean())
        p_positive = float((vals > 0).mean())
        row = summary.iloc[i]
        print(f"  Control vs {name}: posterior mean={row['mean']:+.4f}  "
              f"94% HDI=[{row['hdi_3%']:.4f}, {row['hdi_97%']:.4f}]  "
              f"P(effect<0)={p_negative:.3f}  P(effect>0)={p_positive:.3f}  "
              f"r_hat={row['r_hat']:.3f}")
    print()


def _main():
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells\n")
    for metric, log_transform in METRICS:
        label = metric + (" (log1p)" if log_transform else "")
        trace = fit_one(raw, metric, log_transform)
        summarize(trace, label)
    print("ALL DONE")


if __name__ == "__main__":
    _main()
