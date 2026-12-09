"""
Overnight sweep: does restricting Delaunay edges to a maximum length (and/or
restricting graph nodes to big+solid mitochondria only) reveal a spatial
condition-level difference the unrestricted graph doesn't show?

Requested by the user after noticing (via the story_3_clip.gif renders) that
BMP4 (and partially BD) mitochondria seem to leave an empty space at the
center of the soma -- the existing spatial-clustering analysis
(analyze_mito_spatial_enrichment.py) found no clear condition-level result on
the unrestricted graph, but long "bridge" edges crossing a genuinely sparse
region survive the existing hull/nucleus/membrane filters just because
nothing physically blocks the straight line between two distant objects.

Sweeps MAX_EDGE_DISTANCE_UM in {none, 2, 2.5, 3, 4} x NODE_FILTER in
{all, big_solid} = 10 configs. For each, rebuilds the Delaunay graph
(analyze_mito_delaunay.py, run as a subprocess per config so its module-level
threshold/env-var state can't leak between configs) into its own output
folder (outputs_final/comparison/spatial_sweep_<node_filter>_<max_edge>/),
then runs the project's standard exact cell-level permutation test
(Control/BD/BMP4, same logic as every other stats script here) on
mean_degree, mean_edge_um, isolated_fraction.

Also runs the separately-agreed Track A: per-cell median dist_to_membrane_um
restricted to big+solid mitochondria only (no graph needed -- mito_features.tsv
already has this per-object column from render.py's extract_features()).

"big_solid" = volume_um3 above the POOLED (all-9-cells, condition-blind) 67th
percentile AND solidity > 0.7 -- see analyze_mito_delaunay.py's own docstring
for why this is a fixed threshold, not per-cell-relative.

Run: python run_delaunay_edge_sweep.py   (mito-render conda env)
"""
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent
SPLIT_DIR = DATA_DIR / "outputs_final"
COMPARISON_DIR = SPLIT_DIR / "comparison"

# Reuses analyze_mito_delaunay.py's FILE_MAP directly -- single source of
# truth for the 9-cell dataset. Deliberately does NOT reuse its
# BIG_VOLUME_THRESHOLD_UM3/SOLID_THRESHOLD constants -- those are only
# correctly computed when MITO_DELAUNAY_NODE_FILTER=big_solid is set in the
# process's OWN environment before import; this parent process never sets
# that (only the per-config subprocess env copies do), so amd's own copy
# silently stays None here. Recomputed independently below instead.
import analyze_mito_delaunay as amd

_descriptors = pd.read_csv(COMPARISON_DIR / "morphology" / "all_cells_shape_descriptors.csv")
BIG_VOLUME_THRESHOLD_UM3 = float(np.percentile(_descriptors["volume_um3"], 67))
SOLID_THRESHOLD = 0.7

CONDITIONS = ["Control", "BD", "BMP4"]
MAX_EDGE_OPTIONS = [None, 2.0, 2.5, 3.0, 4.0]
NODE_FILTER_OPTIONS = ["all", "big_solid"]
METRICS = ["mean_degree", "mean_edge_um", "isolated_fraction"]


def exact_permutation_test(cell_values, true_labels, group_a, group_b):
    """Identical logic to every other stats script in this project."""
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


def run_config(max_edge_um, node_filter):
    suffix = f"_sweep_{node_filter}_{max_edge_um if max_edge_um is not None else 'none'}"
    env = os.environ.copy()
    env["MITO_DELAUNAY_OUTPUT_SUFFIX"] = suffix
    env["MITO_DELAUNAY_NODE_FILTER"] = node_filter
    env["MITO_DELAUNAY_MAX_EDGE_UM"] = str(max_edge_um) if max_edge_um is not None else ""
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "analyze_mito_delaunay.py"], cwd=str(DATA_DIR), env=env,
        capture_output=True, text=True,
    )
    elapsed = time.time() - t0
    print(f"config node_filter={node_filter} max_edge={max_edge_um}: exit={result.returncode} ({elapsed:.1f}s)", flush=True)
    if result.returncode != 0:
        print("--- stdout tail ---")
        print(result.stdout[-3000:])
        print("--- stderr tail ---")
        print(result.stderr[-3000:])
        return None
    out_dir = COMPARISON_DIR / f"spatial{suffix}"
    summary_path = out_dir / "delaunay_summary.tsv"
    if not summary_path.exists():
        print(f"  WARNING: no summary written at {summary_path}")
        return None
    return pd.read_csv(summary_path, sep="\t")


def test_metrics(df, node_filter, max_edge_um):
    rows = []
    for metric in METRICS:
        for group_a, group_b in itertools.combinations(CONDITIONS, 2):
            sub = df[df["condition"].isin([group_a, group_b])]
            if len(sub) < 4 or sub[metric].isna().any():
                continue
            cell_values = sub[metric].tolist()
            true_labels = sub["condition"].tolist()
            diff, p, n_perm = exact_permutation_test(cell_values, true_labels, group_a, group_b)
            rows.append({
                "node_filter": node_filter, "max_edge_um": max_edge_um if max_edge_um is not None else "none",
                "metric": metric, "comparison": f"{group_a} vs {group_b}",
                "n_cells": len(sub), "observed_diff": diff, "p": p, "n_perm": n_perm,
                "floor": p <= 0.1001,
            })
    return rows


def run_track_a():
    """Per-cell median dist_to_membrane_um restricted to big+solid mito only."""
    rows = []
    for (sample_name, cell_value), (condition, cell_label) in amd.FILE_MAP.items():
        features_path = SPLIT_DIR / sample_name / f"cell{cell_value}" / "mito_features.tsv"
        df = pd.read_csv(features_path, sep="\t")
        qualifying = df[(df["volume_um3"] >= BIG_VOLUME_THRESHOLD_UM3) & (df["solidity"] > SOLID_THRESHOLD)]
        rows.append({
            "condition": condition, "cell": cell_label, "n_qualifying": len(qualifying),
            "median_dist_to_membrane_um": float(qualifying["dist_to_membrane_um"].median()) if len(qualifying) else np.nan,
            "mean_dist_to_membrane_um": float(qualifying["dist_to_membrane_um"].mean()) if len(qualifying) else np.nan,
        })
    track_a_df = pd.DataFrame(rows)
    print("\nTrack A per-cell values:")
    print(track_a_df.to_string(index=False))

    test_rows = []
    for group_a, group_b in itertools.combinations(CONDITIONS, 2):
        sub = track_a_df[track_a_df["condition"].isin([group_a, group_b])]
        sub = sub.dropna(subset=["median_dist_to_membrane_um"])
        if len(sub) < 4:
            continue
        cell_values = sub["median_dist_to_membrane_um"].tolist()
        true_labels = sub["condition"].tolist()
        diff, p, n_perm = exact_permutation_test(cell_values, true_labels, group_a, group_b)
        test_rows.append({
            "metric": "median_dist_to_membrane_um (big+solid only)", "comparison": f"{group_a} vs {group_b}",
            "n_cells": len(sub), "observed_diff": diff, "p": p, "n_perm": n_perm, "floor": p <= 0.1001,
        })
    return track_a_df, pd.DataFrame(test_rows)


def write_report(results_df, track_a_df, track_a_test_df):
    lines = ["# Delaunay edge-distance sweep + big-solid mito depth -- overnight results\n"]
    lines.append(f"Big/solid threshold used: volume_um3 >= {BIG_VOLUME_THRESHOLD_UM3:.4f} um3 (pooled 67th percentile), solidity > {SOLID_THRESHOLD}\n")

    lines.append("## Track B: Delaunay graph-structure permutation tests, by sweep config\n")
    for node_filter in NODE_FILTER_OPTIONS:
        lines.append(f"### node_filter = {node_filter}\n")
        sub = results_df[results_df["node_filter"] == node_filter]
        if sub.empty:
            lines.append("(no results -- all configs failed or had too few cells)\n")
            continue
        floor_rows = sub[sub["floor"]]
        lines.append(f"Floor-level (p<=0.10) results: {len(floor_rows)} / {len(sub)} tests\n")
        if not floor_rows.empty:
            lines.append(floor_rows.to_string(index=False) + "\n")
        else:
            lines.append("None hit the permutation floor at any max_edge_um setting.\n")
        lines.append("\nFull table:\n")
        lines.append(sub.to_string(index=False) + "\n")

    lines.append("\n## Track A: big+solid mito median distance-to-membrane\n")
    lines.append(track_a_df.to_string(index=False) + "\n")
    if not track_a_test_df.empty:
        lines.append("\n" + track_a_test_df.to_string(index=False) + "\n")
    else:
        lines.append("\n(no valid comparisons)\n")

    report_path = COMPARISON_DIR / "spatial_sweep_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {report_path}")


def main():
    run_start = time.time()
    results_path = COMPARISON_DIR / "spatial_sweep_results.tsv"

    if os.environ.get("MITO_SWEEP_SKIP_CONFIGS") == "1":
        # Re-use the already-computed (and already-correct) Track B results
        # from a prior run -- only Track A / the report crashed last time
        # (BIG_VOLUME_THRESHOLD_UM3 scoping bug), no need to redo the
        # expensive 10x ~140s subprocess sweep.
        print(f"MITO_SWEEP_SKIP_CONFIGS=1 -- loading existing {results_path}")
        results_df = pd.read_csv(results_path, sep="\t")
    else:
        all_results = []
        for node_filter in NODE_FILTER_OPTIONS:
            for max_edge_um in MAX_EDGE_OPTIONS:
                df = run_config(max_edge_um, node_filter)
                if df is None or len(df) < 6:
                    print(f"  SKIP (insufficient cells): node_filter={node_filter} max_edge={max_edge_um}", flush=True)
                    continue
                all_results.extend(test_metrics(df, node_filter, max_edge_um))

        results_df = pd.DataFrame(all_results)
        COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(results_path, sep="\t", index=False)
        print(f"wrote {results_path}")

    track_a_df, track_a_test_df = run_track_a()
    track_a_df.to_csv(COMPARISON_DIR / "morphology" / "big_solid_depth_percell.tsv", sep="\t", index=False)
    track_a_test_df.to_csv(COMPARISON_DIR / "morphology" / "big_solid_depth_permutation.tsv", sep="\t", index=False)

    write_report(results_df, track_a_df, track_a_test_df)
    print(f"\n=== ALL DONE in {time.time() - run_start:.1f}s total ===")


if __name__ == "__main__":
    main()
