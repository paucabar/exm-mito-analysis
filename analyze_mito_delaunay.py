"""
3D Delaunay triangulation on mito centroids, across the full 9-cell dataset,
to test whether graph structure (not just raw spacing) can distinguish
conditions -- user's explicit framing after the spacing/distance-field quick
test didn't obviously match their visual "hollow" impression: "even if
distances may not represent exactly what i describe i want to explore if
using delaunay graphs we can distinguish conditions."

Method, per cell:
1. Centroids from the naive-watershed split labels (physical um), except
   nmat2 (see below).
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

nmat2 (the 3rd Control replicate, giving the standard 9-cell/3-per-condition
dataset used throughout this project) has no drawn QuPath Cell annotation
anywhere in the repo (confirmed: neither export_semantic_cells/labels
location, including the legacy folder, nor anywhere under
data_tom20/predictions has a matching entry for the raw "Nmat_NHS_TOM20_2"
image). It IS a genuine "whole image = one cell, no separate cropping
needed" acquisition though (established elsewhere in project memory), so
unlike a truly unconstrained region, its real tissue extent is approximated
here as the union of its own mito + nucleus segmentation dilated by a few
physical um (organelles only exist inside real cytoplasm, so this recovers
a non-trivial, data-driven footprint even without a hand-drawn outline) --
NOT literally "the whole array." Flagged explicitly in the per-cell summary
output (cell_region_source column) so this approximation is never silently
mistaken for a real annotation; trivial to swap for a real file later if
one turns out to exist.

Unattended-safety: every cell wrapped in its own try/except so one failure
doesn't stop the batch; flush=True throughout for real-time log visibility
(v1 of the Bayesian work lost hours to NOT having this).
"""
from __future__ import annotations

import functools
import time
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, ConvexHull, cKDTree
from skimage.measure import regionprops

print = functools.partial(print, flush=True)

from split_mito_skeleton import SEMANTIC_DIR, CELLS_DIR, EXPANSION_FACTOR, find_cell_export_prefix, get_cell_crops
from utils import load_semantic_sample, read_imagej_scale, stack_zslice_export, label_instances
from analyze_mito_spacing import edge_is_blocked, N_SEGMENT_SAMPLES  # reuse the already-validated pruning check

DATA_DIR = Path(__file__).parent
SPLIT_DIR = DATA_DIR / "outputs_skeleton_split_naivews"
OUT_DIR = SPLIT_DIR / "comparison"
NMAT2_SAMPLE_DIR = SEMANTIC_DIR / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d"
NMAT2_CELL_REGION_MARGIN_UM = 3.0  # dilation margin around mito+nucleus footprint, approximating tissue extent

# Same (sample, cell_value) -> (condition, cell_label) mapping used throughout
# this session's stats scripts (export_permutation_stats.py etc.) -- kept
# identical for direct comparability. nmat2 handled separately below (no
# cell_value / QuPath Cell annotation -- see module docstring).
FILE_MAP = {
    ("nmat_nhs_tom20_airyscanprocessing", 1): ("Control", "nmat_cell1"),
    ("nmat_nhs_tom20_airyscanprocessing", 2): ("Control", "nmat_cell2"),
    ("bn_nhsesterstarred_tom20488_1_airyscan_processing", 1): ("BD", "bn_1"),
    ("bn_nhsesterstarred_tom20488_2_airyscan_processing", 1): ("BD", "bn_2"),
    ("bn_nhsesterstarred_tom20488_3_airyscan_processing", 1): ("BD", "bn_3"),
    ("nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", 1): ("BMP4", "nbmp_cx43_1"),
    ("nbmp_tom20_2_airyscan_processing", 1): ("BMP4", "nbmp_tom20_2"),
    ("nbmp_tom20_3_airyscan_processing", 1): ("BMP4", "nbmp_tom20_3"),
}
NMAT2_ENTRY = ("Control", "nmat2")
NMAT2_FEATURES_PATH = DATA_DIR / "outputs" / "nmat_nhs_tom20_2_airyscanprocessing_1_predicted_mito2d" / "mito_features.tsv"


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
    degree = np.zeros(len(centroids_um), dtype=int)
    for i, j in interior_edges:
        if edge_is_blocked(centroids_vox[i], centroids_vox[j], nuc_crop, cell_region_crop):
            n_blocked += 1
            continue
        length_um = float(np.linalg.norm(centroids_um[i] - centroids_um[j]))
        surviving.append((i, j, length_um))
        degree[i] += 1
        degree[j] += 1

    print(f"  {log_prefix}: {n_blocked} interior edges blocked (nucleus/membrane-crossing), "
          f"{len(surviving)} edges survive")

    lengths = np.array([e[2] for e in surviving])
    n_isolated = int((degree == 0).sum())
    summary = {
        "n_objects": len(centroids_um),
        "n_delaunay_edges": len(all_edges),
        "n_hull_edges_removed": len(hull_edges),
        "n_blocked_removed": n_blocked,
        "n_surviving_edges": len(surviving),
        "n_isolated_objects": n_isolated,
        "mean_edge_um": float(lengths.mean()) if len(lengths) else np.nan,
        "median_edge_um": float(np.median(lengths)) if len(lengths) else np.nan,
        "cv_edge": float(lengths.std() / lengths.mean()) if len(lengths) > 1 and lengths.mean() > 0 else np.nan,
        "mean_degree": float(degree.mean()),
    }
    return summary, surviving


def process_cell(sample_name, cell_value, condition, cell_label):
    log_prefix = f"{sample_name}/cell{cell_value}"
    cell_region_source = "annotated"

    if cell_value is None:  # nmat2: no QuPath Cell annotation exists -- see module docstring
        sample_dir = NMAT2_SAMPLE_DIR
        image, mito_mask, nucleus = load_semantic_sample(sample_dir)
        labels_path = sample_dir / "labels" / "mito_instances.tif"
        lbl_crop = tifffile.imread(labels_path) if labels_path.exists() else label_instances(
            mito_mask, has_border=bool(mito_mask.max() > 1))
        nuc_crop = nucleus.astype(bool)

        xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
        scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)
        organelle_footprint = (lbl_crop > 0) | nuc_crop
        dist_to_organelle = ndi.distance_transform_edt(~organelle_footprint, sampling=scale_zyx)
        cell_region_crop = dist_to_organelle <= NMAT2_CELL_REGION_MARGIN_UM
        cell_region_source = f"approximated_dilated_organelles_{NMAT2_CELL_REGION_MARGIN_UM}um"
        print(f"  {log_prefix}: NO annotated cell boundary -- approximating tissue extent as mito+nucleus "
              f"footprint dilated {NMAT2_CELL_REGION_MARGIN_UM}um ({cell_region_crop.mean()*100:.1f}% of crop)")
    else:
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
    features_tsv_path = NMAT2_FEATURES_PATH if cell_value is None else (
        SPLIT_DIR / sample_name / f"cell{cell_value}" / "mito_features.tsv")
    keep_labels = set(pd.read_csv(features_tsv_path, sep="\t")["label"].astype(int))
    keep_mask = np.array([int(l) in keep_labels for l in lbls])
    lbls, centroids_vox, centroids_um = lbls[keep_mask], centroids_vox[keep_mask], centroids_um[keep_mask]
    print(f"  {log_prefix}: {n_before_filter} raw labels -> {len(lbls)} after matching mito_features.tsv's "
          f"volume filter, scale_zyx={scale_zyx}")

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
    all_targets.append((NMAT2_SAMPLE_DIR.name, None, *NMAT2_ENTRY))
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
