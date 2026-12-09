"""
Linear mixed-effects model comparison across conditions -- proper alternative
to the simple "aggregate to per-cell mean, then Welch's t-test" approach used
in export_instance_stats_comparison.py. That approach only uses the between-
cell variance (3 numbers per condition) and discards the full within-cell
object distribution; a mixed model (condition as fixed effect, cell as a
random intercept nested in condition) uses every object while still
correctly avoiding pseudo-replication -- the random effect absorbs the
within-cell correlation instead of pretending every object is an
independent sample of the condition.

User's own framing for why this matters: "we should use a method that,
despite having 3 cells per condition, it considers this n but also the mito
distribution for each sample."

Runs in the DEDICATED `mito-stats` conda env (pandas/scipy/statsmodels), not
`mito-render` -- created specifically for this because mito-render's role is
image processing, not general statistics. `mito-stats` hit the EXACT SAME
broken-MKL native-crash issue as mito-render did earlier this session
(exit 127, no traceback) on a freshly conda-created env that defaulted to
`mkl` -- same fix applied: `conda install -n mito-stats -c conda-forge
"blas=*=openblas" -y`. If mito-stats is ever recreated, apply this again
before trusting any output from it.

skeleton_length_um and n_branches are heavily right-skewed (most objects
are simple, few are highly branched) -- fit on log1p(metric), not the raw
value, or the optimizer fails to converge (singular random-effects
covariance, absurd standard errors in the millions). elongation didn't need
this. Even log-transformed, the default optimizer (lbfgs) got stuck at a
degenerate zero-variance solution for skeleton_length_um specifically --
cg/powell/nm all agree on a real, non-degenerate solution, so "cg" is used
as the default here; if this ever needs rerunning on different data, check
that multiple optimizers agree before trusting a single fit.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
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
# whole-image, no per-cell crop, no naive-watershed split code path exists --
# always read from the ORIGINAL unsplit file. Confirmed GT ("all controls
# are gt"). Omitting this drops Control from n=3 to n=2 cells, which matters
# a lot for a permutation-style test (n=2 structurally can't reach p<0.05
# against anything) -- caught only after initially forgetting it here.
NMAT2_PATH = Path("outputs") / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"
# METRIC -> (formula column, log-transform, optimizer, use_reml)
# "lbfgs" (statsmodels' default) proved unreliable on this dataset -- it hit
# a degenerate zero-variance boundary solution (p=1.0, absurd CIs) for
# skeleton_length_um, n_branches, AND (non-deterministically, across
# otherwise-identical runs) elongation too. "cg" converged to a consistent,
# non-degenerate solution for all 3 across repeated runs -- used uniformly
# rather than trusting a flaky default.
METRICS = [
    ("skeleton_length_um", True, "cg", False),
    ("n_branches", True, "cg", False),
    ("elongation", False, "cg", False),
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
    raw = pd.concat(rows, ignore_index=True, sort=False)
    raw["condition"] = pd.Categorical(raw["condition"], categories=["Control", "BD", "BMP4"])
    return raw


def _main():
    raw = load_all()
    print(f"Loaded {len(raw)} objects across {raw['cell'].nunique()} cells\n")

    for metric, log_transform, method, use_reml in METRICS:
        col = f"log1p_{metric}" if log_transform else metric
        if log_transform:
            raw[col] = np.log1p(raw[metric])
        d = raw.dropna(subset=[col])

        model = smf.mixedlm(f"{col} ~ condition", d, groups=d["cell"])
        result = model.fit(method=method, reml=use_reml)

        label = f"{metric}" + (" (log1p-transformed)" if log_transform else "")
        print(f"=== {label} -- mixed model, method={method} ===")
        print(f"  converged={result.converged}  group_var={result.cov_re.iloc[0, 0]:.5f}")
        for term in ["condition[T.BD]", "condition[T.BMP4]"]:
            coef = result.params[term]
            p = result.pvalues[term]
            ci_lo, ci_hi = result.conf_int().loc[term]
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"  {term:22s} coef={coef:+.4f}  p={p:.5f} {star}  95%CI=[{ci_lo:.4f}, {ci_hi:.4f}]")
        print()


if __name__ == "__main__":
    _main()
