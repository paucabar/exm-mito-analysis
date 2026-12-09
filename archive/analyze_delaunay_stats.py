"""
Statistics for the Delaunay-graph analysis (analyze_mito_delaunay.py) --
does per-cell/per-condition graph structure distinguish Control/BD/BMP4?
User's explicit framing: "even if distances may not represent exactly what
i describe i want to explore if using delaunay graphs we can distinguish
conditions."

Two levels, mirroring the already-trusted methodology from the
networkness/instance-stats work (see project_stats_methodology_smalln
memory) rather than inventing a new approach:

1. Exact cell-level permutation test (model-free, no distributional
   assumption) on the per-cell summary stats (delaunay_summary.tsv) --
   mean_edge_um, cv_edge, mean_degree. Same design as
   export_permutation_stats.py: C(6,3)=20 permutations per pairwise
   comparison, p=0.10 floor for a 3-vs-3 comparison (see that established
   gotcha in memory -- landing exactly at 0.10 means COMPLETE SEPARATION,
   not "no evidence").

2. Bayesian hierarchical Gamma GLM (log link, non-centered cell random
   intercept) on the surviving edge lengths themselves
   (delaunay_edges.tsv) -- same proven structure as
   export_bayesian_stats_v3.py's fit_gamma for skeleton_length_um/elongation
   (continuous, strictly positive, right-skewed data -- edge length is the
   same kind of quantity). Runs in mito-stats env.
"""
import itertools
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from pathlib import Path

DATA_DIR = Path(__file__).parent
COMPARISON_DIR = DATA_DIR / "outputs_skeleton_split_naivews" / "comparison"
SUMMARY_PATH = COMPARISON_DIR / "delaunay_summary.tsv"
EDGES_PATH = COMPARISON_DIR / "delaunay_edges.tsv"

CONDITIONS = ["Control", "BD", "BMP4"]
SUMMARY_METRICS = ["mean_edge_um", "cv_edge", "mean_degree"]


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Identical logic to export_permutation_stats.py -- kept in sync
    deliberately rather than re-derived, since the p-value-floor behavior
    (2/C(n_a+n_b,n_a) for equal group sizes) is already validated there."""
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
    n_perm = len(diffs)
    p = np.mean(np.abs(diffs) >= np.abs(observed_diff) - 1e-12)
    return observed_diff, p, n_perm


def run_permutation_tests(summary_df):
    print("=" * 70)
    print("EXACT CELL-LEVEL PERMUTATION TESTS (per-cell summary stats)")
    print("floor for a 3-vs-3 comparison is p=0.10 (2/C(6,3)) -- landing there")
    print("means COMPLETE SEPARATION, the strongest signal this n can show,")
    print("not weak evidence. See project_stats_methodology_smalln memory.")
    print("=" * 70)
    cond_order = list(summary_df["condition"])
    for metric in SUMMARY_METRICS:
        vals = summary_df[metric].values
        print(f"\n=== {metric} ===")
        for a, b in [("Control", "BD"), ("Control", "BMP4"), ("BD", "BMP4")]:
            diff, p, n_perm = exact_permutation_test(vals, cond_order, a, b)
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            floor_note = " <- AT FLOOR (complete separation)" if abs(p - 0.10) < 1e-9 else ""
            print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f} {star}  "
                  f"(n_permutations={n_perm}){floor_note}")
    print(flush=True)


def _cell_indices(d, cells):
    cell_idx = d["cell"].map({c: i for i, c in enumerate(cells)}).values
    cell_condition = d.groupby("cell")["condition"].first().reindex(cells).values
    cond_idx_per_cell = np.array([CONDITIONS.index(c) for c in cell_condition])
    return cell_idx, cond_idx_per_cell


def fit_gamma_edge_length(edges_df, target_accept=0.9):
    d = edges_df.dropna(subset=["length_um"]).copy()
    d = d[d["length_um"] > 0]
    cells = sorted(d["cell"].unique())
    cell_idx, cond_idx_per_cell = _cell_indices(d, cells)
    y = d["length_um"].values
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
        sigma = pm.HalfNormal("sigma", sigma=y_scale)
        pm.Gamma("y_obs", mu=mu, sigma=sigma, observed=y)
        trace = pm.sample(2000, tune=2000, chains=4, target_accept=target_accept,
                          progressbar=False, random_seed=0)
    return trace


def summarize_bayesian(trace, label):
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
              f"r_hat={row['r_hat']:.3f}", flush=True)
    print(flush=True)


def _main():
    summary_df = pd.read_csv(SUMMARY_PATH, sep="\t")
    edges_df = pd.read_csv(EDGES_PATH, sep="\t")
    print(f"Loaded summary for {len(summary_df)} cells, {len(edges_df)} surviving edges total\n", flush=True)

    run_permutation_tests(summary_df)

    print("=" * 70, flush=True)
    print("BAYESIAN HIERARCHICAL GAMMA GLM (edge length, object-level)", flush=True)
    print("=" * 70, flush=True)
    trace = fit_gamma_edge_length(edges_df)
    summarize_bayesian(trace, "delaunay edge length (Gamma, log link)")

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    _main()
