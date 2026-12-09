"""
Cell-level permutation test for the BD-vs-Control "shape-vs-distance-to-
nucleus coupling differs by condition" lead from
analyze_dist_to_nucleus_interaction.py.

That script's condition-interaction GLMs found sphericity, solidity, and
elongation_index all leaning the same way for BD vs Control (each close to,
but not quite, excluding its 94% HDI), and a naive Fisher's-method
combination across the three gave p=0.037 -- flagged at the time as an
OVERSTATEMENT, because Fisher's method assumes independent p-values and
these three are correlated shape descriptors of the same physical
mitochondria (compact/round objects score high on all three at once).

This is the rigorous follow-up the user asked for: a single test where the
unit of resampling is the CELL (n=9, the real independent replicate in this
project, same logic as exact_permutation_test everywhere else here), so
correlation between features within a cell is automatically respected --
no independence assumption needed, unlike Fisher's method.

Per-cell statistic: Spearman rho(feature, dist_to_nucleus_um) within each
cell (reusing analyze_dist_to_nucleus.percell_correlation, already computed
and trusted). Combined into one per-cell "compactness coupling" score:

    composite = mean(rho_sphericity, rho_solidity, -rho_elongation_index)

elongation_index's sign is flipped because it runs opposite sphericity/
solidity (more elongated = less spherical/solid), so this reflects the same
underlying direction the interaction script's three deltas converged on
("further from nucleus -> more compact"), not three independent axes.

Test: exact permutation test on composite (and each feature individually,
for transparency) -- BD vs Control (3 vs 3 cells), enumerating all
C(6,3)=20 ways to split those 6 cells into two groups of 3. Two-sided exact
p = fraction of the 20 permuted mean-diffs with |diff| >= |observed diff|.
Floor p at this n is 2/20=0.1 (can't do better with only 3 cells per group)
-- same permutation-floor limitation as this project's other cell-level
exact tests, reported honestly rather than hidden.

Run: python analyze_dist_to_nucleus_permutation.py   (mito-stats conda env)
"""
import numpy as np
import pandas as pd
from itertools import combinations
from pathlib import Path

from analyze_dist_to_nucleus import load_all, COMPARISON_DIR, percell_correlation

FEATURES_FOR_COMPOSITE = ["sphericity", "solidity", "elongation_index"]
SIGN = {"sphericity": 1.0, "solidity": 1.0, "elongation_index": -1.0}


def exact_permutation_test(values_by_cell, group_a_cells, group_b_cells):
    """Enumerate ALL ways to split the pooled cells into groups sized like
    (group_a, group_b), compute mean(A)-mean(B) for each split, and return
    the observed diff, exact two-sided p, and the full null distribution."""
    cells = list(group_a_cells) + list(group_b_cells)
    n_a = len(group_a_cells)
    obs_diff = (np.mean([values_by_cell[c] for c in group_a_cells])
                - np.mean([values_by_cell[c] for c in group_b_cells]))
    null_diffs = []
    for combo in combinations(cells, n_a):
        a = combo
        b = [c for c in cells if c not in combo]
        diff = np.mean([values_by_cell[c] for c in a]) - np.mean([values_by_cell[c] for c in b])
        null_diffs.append(diff)
    null_diffs = np.array(null_diffs)
    p = float((np.abs(null_diffs) >= np.abs(obs_diff) - 1e-12).mean())
    return float(obs_diff), p, null_diffs


def build_percell_table(raw):
    """One row per cell: condition + per-feature Spearman rho + composite."""
    per_feature = {}
    for metric in FEATURES_FOR_COMPOSITE:
        df, _ = percell_correlation(raw, metric)
        per_feature[metric] = df.set_index("cell")["spearman_rho"]

    cells = sorted(raw["cell"].unique())
    cond_by_cell = raw.drop_duplicates("cell").set_index("cell")["condition"]
    rows = []
    for cell in cells:
        row = {"cell": cell, "condition": cond_by_cell[cell]}
        signed = []
        for metric in FEATURES_FOR_COMPOSITE:
            rho = float(per_feature[metric].get(cell, np.nan))
            row[f"rho_{metric}"] = rho
            signed.append(SIGN[metric] * rho)
        row["composite"] = float(np.mean(signed))
        rows.append(row)
    return pd.DataFrame(rows)


def run_comparison(table, cond_a, cond_b):
    cells_a = table.loc[table["condition"] == cond_a, "cell"].tolist()
    cells_b = table.loc[table["condition"] == cond_b, "cell"].tolist()
    results = []
    for col in ["composite"] + [f"rho_{m}" for m in FEATURES_FOR_COMPOSITE]:
        values_by_cell = table.set_index("cell")[col].to_dict()
        obs_diff, p, null_diffs = exact_permutation_test(values_by_cell, cells_a, cells_b)
        results.append({
            "comparison": f"{cond_a} vs {cond_b}", "metric": col,
            "n_a": len(cells_a), "n_b": len(cells_b),
            "observed_diff": obs_diff, "p_exact": p, "n_permutations": len(null_diffs),
        })
    return pd.DataFrame(results)


def _main():
    raw = load_all()
    table = build_percell_table(raw)
    print("Per-cell Spearman rho (feature vs dist_to_nucleus_um) + composite:", flush=True)
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"), flush=True)

    all_results = []
    for cond_a, cond_b in [("BD", "Control"), ("BMP4", "Control")]:
        print(f"\n--- {cond_a} vs {cond_b} (exact permutation, cell-level) ---", flush=True)
        res = run_comparison(table, cond_a, cond_b)
        all_results.append(res)
        for _, r in res.iterrows():
            print(f"  {r['metric']:<22} observed diff={r['observed_diff']:+.4f}  "
                  f"exact p={r['p_exact']:.3f}  (n={r['n_permutations']} permutations, "
                  f"floor p={2/r['n_permutations']:.3f})", flush=True)

    out = pd.concat(all_results, ignore_index=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    out_path = COMPARISON_DIR / "dist_to_nucleus_permutation.tsv"
    out.to_csv(out_path, sep="\t", index=False)
    percell_path = COMPARISON_DIR / "dist_to_nucleus_permutation_percell.tsv"
    table.to_csv(percell_path, sep="\t", index=False)
    print(f"\nwrote {out_path}")
    print(f"wrote {percell_path}")
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    _main()
