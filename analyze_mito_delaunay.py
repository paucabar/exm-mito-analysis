"""
3D Delaunay triangulation on mito centroids, across the full 9-cell dataset,
to test whether graph structure (not just raw spacing) can distinguish
conditions -- user's explicit framing after the spacing/distance-field quick
test didn't obviously match their visual "hollow" impression: "even if
distances may not represent exactly what i describe i want to explore if
using delaunay graphs we can distinguish conditions."

Method, per cell:
1. Centroids from the naive-watershed split labels (physical um).
2. 3D Delaunay tetrahedralization (scipy.spatial.Delaunay) on those
   centroids; unique edges extracted from all tetrahedra.
3. Convex-hull-facet edges removed (scipy.spatial.ConvexHull identifies
   which triangular facets are on the outer hull; only edges that are part
   of one of those facets are removed -- an interior edge that happens to
   connect two hull-vertex points is NOT removed by this, only genuine
   boundary edges are). These are geometric artifacts of triangulating a
   finite point set, not real neighbor relationships -- see the discussion
   with the user before this was built.
4. Nucleus/membrane-crossing edges removed via the same per-edge segment
   sampling already validated in analyze_mito_spacing.py (edge_is_blocked)
   -- a straight-line neighbor relationship through the nucleus or outside
   the cell isn't physically meaningful.
5. Per-cell summary (mean/median/CV of surviving edge length, mean node
   degree) + a long-format per-surviving-edge table (for the object-level
   Bayesian model in analyze_delaunay_stats.py) written out.

Unattended-safety: every cell wrapped in its own try/except so one failure
doesn't stop the batch; flush=True throughout for real-time log visibility
(v1 of the Bayesian work lost hours to NOT having this).
"""
from __future__ import annotations

import functools
import os
import time
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import Delaunay, ConvexHull, cKDTree
from skimage.measure import regionprops

print = functools.partial(print, flush=True)

from split_mito_skeleton import SEMANTIC_DIR, CELLS_DIR, EXPANSION_FACTOR, find_cell_export_prefix, get_cell_crops
from utils import load_semantic_sample, read_imagej_scale, stack_zslice_export, label_instances
from analyze_mito_spacing import edge_is_blocked, N_SEGMENT_SAMPLES  # reuse the already-validated pruning check

DATA_DIR = Path(__file__).parent
SPLIT_DIR = DATA_DIR / "outputs_final"

# MITO_DELAUNAY_MAX_EDGE_UM: drop any surviving edge longer than this (um) --
# exploratory pruning of long-range connections that survive the existing
# hull/nucleus/membrane filters just because nothing physically blocks the
# straight line, even across a genuinely sparse/hollow region. Unset (empty
# string) = no cap, the original unrestricted behavior.
_max_edge_env = os.environ.get("MITO_DELAUNAY_MAX_EDGE_UM", "").strip()
MAX_EDGE_UM = float(_max_edge_env) if _max_edge_env else None

# MITO_DELAUNAY_NODE_FILTER: "all" (default) or "big_solid" -- restricts
# which mitochondria become graph nodes at all (a different triangulation,
# not just edge pruning). "big_solid" = volume_um3 above the POOLED
# (all-9-cells, condition-blind) 67th percentile AND solidity > 0.7 -- a
# fixed, exploratory, not-calibrated threshold, deliberately not per-cell-
# relative (a per-cell cutoff would normalize away exactly the kind of
# between-condition difference this is meant to detect).
NODE_FILTER = os.environ.get("MITO_DELAUNAY_NODE_FILTER", "all").strip()
if NODE_FILTER not in ("all", "big_solid"):
    raise ValueError(f"MITO_DELAUNAY_NODE_FILTER must be 'all' or 'big_solid', got {NODE_FILTER!r}")
SOLID_THRESHOLD = 0.7
if NODE_FILTER == "big_solid":
    _descriptors = pd.read_csv(SPLIT_DIR / "comparison" / "morphology" / "all_cells_shape_descriptors.csv")
    BIG_VOLUME_THRESHOLD_UM3 = float(np.percentile(_descriptors["volume_um3"], 67))
else:
    BIG_VOLUME_THRESHOLD_UM3 = None

# MITO_DELAUNAY_OUTPUT_SUFFIX: appended to the "spatial" output dirname, so a
# sweep run's outputs land in their own folder instead of overwriting the
# canonical comparison/spatial/ outputs every other Delaunay-based script
# (analyze_delaunay_features.py, analyze_mito_spatial_enrichment.py,
# render_story3_clip.py) reads from by default.
_out_suffix = os.environ.get("MITO_DELAUNAY_OUTPUT_SUFFIX", "").strip()
OUT_DIR = SPLIT_DIR / "comparison" / (f"spatial{_out_suffix}" if _out_suffix else "spatial")

# Same (sample, cell_value) -> (condition, cell_label) mapping used throughout
# this session's stats scripts (export_permutation_stats.py etc.) -- kept
# identical for direct comparability.
FILE_MAP = {
    ("nmat_nhs_tom20_airyscanprocessing", 1): ("Control", "nmat_cell1"),
    ("nmat_nhs_tom20_airyscanprocessing", 2): ("Control", "nmat_cell2"),
    ("nmat_nhs_tom20_2_airyscanprocessing", 1): ("Control", "nmat2"),
    ("bn_nhsesterstarred_tom20488_1_airyscan_processing", 1): ("BD", "bn_1"),
    ("bn_nhsesterstarred_tom20488_2_airyscan_processing", 1): ("BD", "bn_2"),
    ("bn_nhsesterstarred_tom20488_3_airyscan_processing", 1): ("BD", "bn_3"),
    ("nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", 1): ("BMP4", "nbmp_cx43_1"),
    ("nbmp_tom20_2_airyscan_processing", 1): ("BMP4", "nbmp_tom20_2"),
    ("nbmp_tom20_3_airyscan_processing", 1): ("BMP4", "nbmp_tom20_3"),
}


def unique_edges_from_delaunay(tri):
    """All unique (i, j) vertex-index pairs appearing as an edge of any
    tetrahedron, i < j."""
    edges = set()
    for simplex in tri.simplices:  # each simplex = 4 vertex indices (a tetrahedron)
        for a, b in combinations(simplex, 2):
            edges.add((min(a, b), max(a, b)))
    return edges


def hull_facet_edges(points):
    """Edges that lie on a facet of the convex hull -- genuine boundary
    artifacts of triangulating a finite point set, not real "neighbor"
    relationships. scipy's ConvexHull in 3D returns triangular facets
    directly (simplices), so this is the same combinations-of-2 extraction
    as the tetrahedra, just restricted to hull facets."""
    hull = ConvexHull(points)
    edges = set()
    for simplex in hull.simplices:  # each simplex = 3 vertex indices (a triangular hull facet)
        for a, b in combinations(simplex, 2):
            edges.add((min(a, b), max(a, b)))
    return edges


def compute_delaunay_summary(centroids_vox, centroids_um, nuc_crop, cell_region_crop, log_prefix):
    if len(centroids_um) < 5:
        raise ValueError(f"only {len(centroids_um)} objects -- too few for a meaningful 3D Delaunay triangulation")

    tri = Delaunay(centroids_um)
    all_edges = unique_edges_from_delaunay(tri)
    hull_edges = hull_facet_edges(centroids_um)
    interior_edges = all_edges - hull_edges
    print(f"  {log_prefix}: {len(centroids_um)} nodes, {len(all_edges)} Delaunay edges, "
          f"{len(hull_edges)} hull-facet edges removed, {len(interior_edges)} interior edges remain")

    surviving = []
    n_blocked = 0
    n_maxdist_removed = 0
    degree = np.zeros(len(centroids_um), dtype=int)
    for i, j in interior_edges:
        if edge_is_blocked(centroids_vox[i], centroids_vox[j], nuc_crop, cell_region_crop):
            n_blocked += 1
            continue
        length_um = float(np.linalg.norm(centroids_um[i] - centroids_um[j]))
        if MAX_EDGE_UM is not None and length_um > MAX_EDGE_UM:
            n_maxdist_removed += 1
            continue
        surviving.append((i, j, length_um))
        degree[i] += 1
        degree[j] += 1

    print(f"  {log_prefix}: {n_blocked} interior edges blocked (nucleus/membrane-crossing), "
          f"{n_maxdist_removed} removed by MAX_EDGE_UM={MAX_EDGE_UM}, {len(surviving)} edges survive")

    lengths = np.array([e[2] for e in surviving])
    n_isolated = int((degree == 0).sum())
    summary = {
        "n_objects": len(centroids_um),
        "n_delaunay_edges": len(all_edges),
        "n_hull_edges_removed": len(hull_edges),
        "n_blocked_removed": n_blocked,
        "n_maxdist_removed": n_maxdist_removed,
        "n_surviving_edges": len(surviving),
        "n_isolated_objects": n_isolated,
        "isolated_fraction": float(n_isolated / len(centroids_um)) if len(centroids_um) else np.nan,
        "mean_edge_um": float(lengths.mean()) if len(lengths) else np.nan,
        "median_edge_um": float(np.median(lengths)) if len(lengths) else np.nan,
        "cv_edge": float(lengths.std() / lengths.mean()) if len(lengths) > 1 and lengths.mean() > 0 else np.nan,
        "mean_degree": float(degree.mean()),
    }
    return summary, surviving


def process_cell(sample_name, cell_value, condition, cell_label):
    log_prefix = f"{sample_name}/cell{cell_value}"
    cell_region_source = "annotated"

    split_path = SPLIT_DIR / sample_name / f"cell{cell_value}" / "mito_instances_split.tif"
    if not split_path.exists():
        raise FileNotFoundError(f"no split labels at {split_path}")
    lbl_crop = tifffile.imread(split_path)

    sample_dir = SEMANTIC_DIR / sample_name
    image, mito_mask, nucleus = load_semantic_sample(sample_dir)
    labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
    prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
    cell_mask = stack_zslice_export(CELLS_DIR, prefix)

    nuc_crop = cell_region_crop = None
    for cv, _img_crop, _lbl_crop, nuc_c, cell_region_c in get_cell_crops(image, labels, nucleus, cell_mask):
        if cv == cell_value:
            nuc_crop, cell_region_crop = nuc_c, cell_region_c
            break
    if nuc_crop is None:
        raise RuntimeError(f"cell{cell_value} not found via get_cell_crops for {sample_name}")
    if lbl_crop.shape != nuc_crop.shape:
        raise RuntimeError(f"shape mismatch: split labels {lbl_crop.shape} vs masks {nuc_crop.shape}")

    xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
    scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)

    props = regionprops(lbl_crop)
    lbls = np.array([p.label for p in props])
    centroids_vox = np.array([p.centroid for p in props])
    centroids_um = centroids_vox * np.array(scale_zyx)
    n_before_filter = len(lbls)

    # mito_instances_split.tif holds the PRE-volume-filter label set (includes
    # small debris fragments the rest of the project's analyses -- permutation
    # test, instance stats, networkness -- all exclude via mito_features.tsv's
    # own MIN_VOLUME_UM3 filter). Restrict to the same final label set here too,
    # for apples-to-apples comparison -- this was a real, previously-unnoticed
    # inconsistency (found 2026-07-31 while checking the reannotated
    # nbmp_tom20_2: 287 raw labels vs 83 in its features TSV), not specific to
    # any one cell -- confirmed present for nbmp_cx43_1 (144 vs 124) too.
    features_df = pd.read_csv(features_tsv_path := (SPLIT_DIR / sample_name / f"cell{cell_value}" / "mito_features.tsv"), sep="\t")
    keep_labels = set(features_df["label"].astype(int))
    keep_mask = np.array([int(l) in keep_labels for l in lbls])
    lbls, centroids_vox, centroids_um = lbls[keep_mask], centroids_vox[keep_mask], centroids_um[keep_mask]
    print(f"  {log_prefix}: {n_before_filter} raw labels -> {len(lbls)} after matching mito_features.tsv's "
          f"volume filter, scale_zyx={scale_zyx}")

    if NODE_FILTER == "big_solid":
        big_solid_labels = set(
            features_df.loc[
                (features_df["volume_um3"] >= BIG_VOLUME_THRESHOLD_UM3) & (features_df["solidity"] > SOLID_THRESHOLD),
                "label",
            ].astype(int)
        )
        node_mask = np.array([int(l) in big_solid_labels for l in lbls])
        n_before_node_filter = len(lbls)
        lbls, centroids_vox, centroids_um = lbls[node_mask], centroids_vox[node_mask], centroids_um[node_mask]
        print(f"  {log_prefix}: {n_before_node_filter} -> {len(lbls)} after big_solid node filter "
              f"(volume_um3>={BIG_VOLUME_THRESHOLD_UM3:.3f}, solidity>{SOLID_THRESHOLD})")

    summary, surviving = compute_delaunay_summary(centroids_vox, centroids_um, nuc_crop, cell_region_crop, log_prefix)
    summary.update({"condition": condition, "cell": cell_label, "sample": sample_name, "cell_value": cell_value,
                     "cell_region_source": cell_region_source})

    # label_i/label_j/sample preserve which actual objects each edge connects
    # -- needed to join this table against mito_features.tsv for any
    # feature-augmented spatial analysis (analyze_delaunay_features.py).
    # Not needed by the plain graph-structure stats (analyze_delaunay_stats.py),
    # which only use length_um -- added here, not there, since this is the
    # one place lbls/sample_name are both already in scope.
    edge_rows = [{"condition": condition, "cell": cell_label, "sample": sample_name,
                  "label_i": int(lbls[i]), "label_j": int(lbls[j]), "length_um": length_um}
                 for i, j, length_um in surviving]
    return summary, edge_rows


def _main():
    run_start = time.time()
    all_targets = [(s, c, cond, cl) for (s, c), (cond, cl) in FILE_MAP.items()]
    print(f"Delaunay analysis -- {len(all_targets)} cells targeted (9 total, 3/condition)\n")

    summaries = []
    all_edge_rows = []
    for sample_name, cell_value, condition, cell_label in all_targets:
        t0 = time.time()
        print(f"=== {condition} / {cell_label} ({sample_name} cell{cell_value}) ===")
        try:
            summary, edge_rows = process_cell(sample_name, cell_value, condition, cell_label)
            summaries.append(summary)
            all_edge_rows.extend(edge_rows)
            print(f"  mean_edge_um={summary['mean_edge_um']:.3f} median={summary['median_edge_um']:.3f} "
                  f"cv={summary['cv_edge']:.3f} mean_degree={summary['mean_degree']:.2f} "
                  f"isolated={summary['n_isolated_objects']}/{summary['n_objects']}")
        except Exception:
            print(f"  ERROR processing {condition}/{cell_label} -- skipping, continuing batch.")
            traceback.print_exc()
        finally:
            print(f"  done in {time.time() - t0:.1f}s\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(summaries)
    summary_path = OUT_DIR / "delaunay_summary.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    print(f"wrote {summary_path} ({len(summary_df)} cells)")

    edges_df = pd.DataFrame(all_edge_rows)
    edges_path = OUT_DIR / "delaunay_edges.tsv"
    edges_df.to_csv(edges_path, sep="\t", index=False)
    print(f"wrote {edges_path} ({len(edges_df)} surviving edges total)")

    print(f"\n=== ALL DONE in {time.time() - run_start:.1f}s total, "
          f"{len(summaries)}/{len(all_targets)} cells succeeded ===")


if __name__ == "__main__":
    _main()
