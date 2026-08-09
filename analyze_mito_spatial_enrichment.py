"""
Spatial enrichment of morphotype labels on the Delaunay graph (deferred step
from project_spatial_morphology_analysis, now picked up 2026-08-01) -- "do
morphotype-3 (networked/branched, low solidity) objects spatially cluster
together more than chance, and does that clustering degree differ by
condition?"

Method: esda.Join_Counts (binary join-count statistics) on the same
label-identified Delaunay graph from analyze_mito_delaunay.py
(delaunay_edges.tsv), joined against analyze_mito_morphotypes.py's cluster
labels (morphotypes.tsv). For a binary "is this object morphotype X" label,
BB = count of graph edges connecting two morphotype-X objects; the observed
BB is compared against esda's permutation null (random relabeling of the
SAME category counts onto the SAME graph) to test whether same-morphotype
objects sit next to each other more (or less) than chance. Per-cell summary
statistic: z-score = (observed_bb - mean_bb) / std(permutation-null bb) --
standardizes across cells with different graph sizes/category proportions,
then compared across conditions via the project's standard exact cell-level
permutation test (same as every other stats script this session).

Tests TWO morphotypes -- re-verified 2026-08-10 against the freshly-refit
K=6 clustering on the corrected 9-cell dataset (2_nsc2_1_trial replacing the
mistakenly-included nmat2, see project_analysis_dataset memory); morphotype
IDs are NOT stable across reruns, re-check the portrait table every time:
- morphotype 4 (networked/branched, lowest solidity: skeleton_length_um=3.85,
  n_branches=6.2, solidity=0.47) -- the primary question, since this cluster
  differs sharply in PROPORTION by condition (project_spatial_morphology_analysis).
  Well-powered in every cell this run (8-46 objects/cell), unlike the sparse
  BD counts seen on an earlier dataset revision. MIN_CATEGORY_COUNT=2 (the
  mathematical floor for ANY same-category join to exist) still excludes any
  cell that falls below it rather than computing a meaningless statistic.
- morphotype 2 (simple/baseline, largest cluster: 657/1601 objects) --
  well-populated in every cell (14-191 objects), included as a properly-
  powered complementary check.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from esda.join_counts import Join_Counts
from libpysal.weights import W

from analyze_delaunay_features import build_cell_graph

DATA_DIR = Path(__file__).parent
COMPARISON_DIR = DATA_DIR / "outputs_final" / "comparison" / "spatial"
EDGES_PATH = COMPARISON_DIR / "delaunay_edges.tsv"
MORPHOTYPES_PATH = COMPARISON_DIR / "morphotypes.tsv"

CONDITIONS = ["Control", "BD", "BMP4"]
COND_COLOR = {"Control": "#2a78d6", "BMP4": "#eb6834", "BD": "#1baf7a"}
MORPHOTYPES_TO_TEST = [4, 2]
MIN_CATEGORY_COUNT = 2  # mathematical floor: need >=2 same-category nodes for any BB join to exist
LOW_POWER_THRESHOLD = 5  # cells included but flagged as low-power below this count


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Identical logic to every other stats script this session."""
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
    p = np.mean(np.abs(diffs) >= np.abs(observed_diff) - 1e-12)
    return observed_diff, p, len(diffs)


def cell_join_count_zscore(neighbors, labels_binary, log_prefix, n_perm=999):
    """One cell's morphotype-X join-count enrichment z-score, or None if
    below MIN_CATEGORY_COUNT."""
    n_category = int(labels_binary.sum())
    if n_category < MIN_CATEGORY_COUNT:
        print(f"  {log_prefix}: EXCLUDED -- only {n_category} objects of this morphotype "
              f"(need >={MIN_CATEGORY_COUNT} for any same-category join to be possible)")
        return None, n_category

    w = W(neighbors)
    jc = Join_Counts(labels_binary, w, permutations=n_perm)
    null_std = float(np.std(jc.sim_bb))
    z = (jc.bb - jc.mean_bb) / null_std if null_std > 0 else np.nan
    power_note = "  (LOW POWER)" if n_category < LOW_POWER_THRESHOLD else ""
    print(f"  {log_prefix}: n={n_category} objects, observed_bb={jc.bb}, expected_bb={jc.mean_bb:.2f}, "
          f"z={z:+.3f}, p_sim={jc.p_sim_bb:.4f}{power_note}")
    return z, n_category


def plot_enrichment(z_by_cell, cond_order, cell_order, n_excluded_by_cond, morphotype, fname):
    """Bar+SD+per-cell-dot, adapted directly from analyze_mito_morphotypes.py's
    plot_proportion -- but built ONLY from the cells that passed
    MIN_CATEGORY_COUNT (excluded cells are named in the footnote, not
    silently absent). Brackets only drawn for pairs with >=2 usable cells on
    both sides, matching the console output's SKIPPED logic exactly."""
    vals = {c: np.array([z_by_cell[i] for i in range(len(z_by_cell)) if cond_order[i] == c]) for c in CONDITIONS}
    means = {c: (vals[c].mean() if len(vals[c]) else np.nan) for c in CONDITIONS}
    sds = {c: (vals[c].std(ddof=1) if len(vals[c]) > 1 else 0.0) for c in CONDITIONS}

    pairs = list(itertools.combinations(CONDITIONS, 2))
    pvals = {}
    for a, b in pairs:
        if len(vals[a]) < 2 or len(vals[b]) < 2:
            continue
        diff, p, n_perm = exact_permutation_test(z_by_cell, cond_order, a, b)
        pvals[(a, b)] = p

    fig, ax = plt.subplots(figsize=(5.5, 5.8))
    x = np.arange(len(CONDITIONS))
    for ci, cond in enumerate(CONDITIONS):
        if len(vals[cond]) == 0:
            continue
        ax.bar(x[ci], means[cond], width=0.6, color=COND_COLOR[cond], zorder=2)
        ax.errorbar(x[ci], means[cond], yerr=sds[cond], fmt="none", ecolor="black",
                    elinewidth=1.2, capsize=4, capthick=1.2, zorder=3)
        ax.scatter(np.full(len(vals[cond]), x[ci]), vals[cond], s=26, facecolors="white",
                   edgecolors="black", linewidths=0.9, zorder=4, alpha=0.85)
    ax.axhline(0, color="#999999", linewidth=1, linestyle="--", zorder=1)

    finite_tops = [means[c] + sds[c] for c in CONDITIONS if len(vals[c])]
    bar_top = max(finite_tops) if finite_tops else 1.0
    step = max(abs(bar_top), 1.0) * 0.12
    level = 0
    for (a, b), p in pvals.items():
        at_floor = abs(p - 0.10) < 1e-9
        if p >= 0.05 and not at_floor:
            continue
        level += 1
        y = bar_top + level * step
        x1, x2 = x[CONDITIONS.index(a)], x[CONDITIONS.index(b)]
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.15, y + step * 0.15, y], color="black", linewidth=1.0, zorder=5)
        label = "† (floor)" if at_floor else ("***" if p < 0.001 else "**" if p < 0.01 else "*")
        ax.text((x1 + x2) / 2, y + step * 0.18, label, ha="center", va="bottom", fontsize=9, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={len(vals[c])}/3 cells)" for c in CONDITIONS])
    ax.set_ylabel("Join-count enrichment z-score")
    ax.set_title(f"Morphotype {morphotype} spatial clustering by condition\n(esda.Join_Counts, positive = same-type objects cluster together)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    exclusion_note = "; ".join(f"{c}: {n_excluded_by_cond[c]} cell(s) excluded (too few morphotype-{morphotype} objects)"
                                for c in CONDITIONS if n_excluded_by_cond.get(c, 0) > 0)
    footnote = ("Dashed line: z=0 (no spatial clustering). Exact cell-level permutation test where >=2 cells/side "
                f"usable; † (floor) = p=0.10. {exclusion_note}." if exclusion_note else
                "Dashed line: z=0 (no spatial clustering). Exact cell-level permutation test, † (floor) = p=0.10.")
    fig.text(0.02, -0.05, footnote, fontsize=7.5, color="#555555", ha="left", va="top", wrap=True)
    fig.savefig(COMPARISON_DIR / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {COMPARISON_DIR / fname}", flush=True)


def _main():
    edges = pd.read_csv(EDGES_PATH, sep="\t")
    morphotypes = pd.read_csv(MORPHOTYPES_PATH, sep="\t")
    cell_condition = edges[["cell", "condition"]].drop_duplicates().set_index("cell")["condition"].to_dict()
    print(f"Loaded {len(edges)} edges, {len(morphotypes)} labeled objects across {len(cell_condition)} cells\n", flush=True)

    for morphotype in MORPHOTYPES_TO_TEST:
        print("=" * 78, flush=True)
        print(f"MORPHOTYPE {morphotype} spatial enrichment (Join_Counts, per cell)", flush=True)
        print("=" * 78, flush=True)

        z_by_cell, cond_order, cell_order = [], [], []
        n_excluded_by_cond = {c: 0 for c in CONDITIONS}
        for cell, condition in cell_condition.items():
            log_prefix = f"{condition}/{cell}"
            edges_cell = edges[edges["cell"] == cell]
            neighbors = build_cell_graph(edges_cell)
            ordered_labels = sorted(neighbors.keys())

            morph_this_cell = morphotypes[morphotypes["cell"] == cell].set_index("label")["morphotype"]
            binary = np.array([1 if morph_this_cell.get(lbl, -1) == morphotype else 0 for lbl in ordered_labels])
            # rebuild W with the SAME id order as `binary` (W's own id_order may differ
            # from `neighbors`' dict insertion order -- Join_Counts requires y and w aligned)
            w_check = W(neighbors)
            assert list(w_check.id_order) == ordered_labels, "id order mismatch -- would misalign y and w"

            z, n_category = cell_join_count_zscore(neighbors, binary, log_prefix)
            if z is not None and not np.isnan(z):
                z_by_cell.append(z)
                cond_order.append(condition)
                cell_order.append(cell)
            else:
                n_excluded_by_cond[condition] += 1

        print(f"\n  {len(z_by_cell)}/{len(cell_condition)} cells usable for morphotype {morphotype}: "
              f"{list(zip(cond_order, cell_order))}\n", flush=True)

        print(f"--- condition-level exact permutation test on enrichment z-scores ---", flush=True)
        for a, b in [("Control", "BD"), ("Control", "BMP4"), ("BD", "BMP4")]:
            n_a = cond_order.count(a)
            n_b = cond_order.count(b)
            if n_a < 2 or n_b < 2:
                print(f"  {a:8s} vs {b:6s}  SKIPPED -- only {n_a} {a} / {n_b} {b} cell(s) usable, "
                      f"not enough for a meaningful comparison")
                continue
            diff, p, n_perm = exact_permutation_test(z_by_cell, cond_order, a, b)
            # Fixed 0.10 check, matching every other script's convention this
            # session -- the TRUE floor value depends on n_a/n_b (e.g. 0.20
            # for an unequal 2-vs-3 split, not 0.10), but this project has
            # consistently flagged p==0.10 specifically as the marker to
            # inspect rather than computing the exact per-n floor each time.
            at_floor = abs(p - 0.10) < 1e-9
            flag = " <- FLOOR" if at_floor else (" <- worth a look (low n)" if p <= 0.2 and (n_a < 3 or n_b < 3) else "")
            print(f"  {a:8s} vs {b:6s}  observed_diff={diff:+.4f}  exact_p={p:.4f}  (n_permutations={n_perm}){flag}")
        print(flush=True)

        plot_enrichment(z_by_cell, cond_order, cell_order, n_excluded_by_cond, morphotype,
                        f"spatial_enrichment_morphotype_{morphotype}.png")

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    _main()
