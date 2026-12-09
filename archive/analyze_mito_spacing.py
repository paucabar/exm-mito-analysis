"""
Quick test: k-nearest-neighbor local spacing between mito centroids, as an
exploratory alternative to the abandoned hollow-cavity detector (see
project memory) and to the distance-to-nucleus/membrane features currently
in mito_features.tsv.

Idea (user's own framing): rather than trying to explicitly threshold/find
the boundary of a sparse "hole" region (already tried and abandoned -- v3/v4
percentile/density detectors found zero hollows matching the Fiji-marked
ground truth), just measure a per-object LOCAL SPACING statistic and let a
sparse region show up as a cluster of large values, no boundary-fitting
required. Local spacing here = mean physical (um) distance from each mito
centroid to its k nearest OTHER mito centroids.

Centroids come from the naive-watershed split labels (the settled instance-
splitting choice, see project_skeleton_split_overnight memory) -- makes
centroids meaningful even for what used to be one giant merged "network"
object.

Neighbor edges that pass through the nucleus or exit the cell's own
footprint are dropped before averaging -- a straight-line neighbor distance
through an organelle a mitochondrion cannot physically occupy shouldn't
count as "close". This is NOT a true constrained triangulation (out of
scope for a quick test) -- just per-edge segment sampling against the
already-available nuc_crop/cell_region_crop masks, in the same voxel frame
those masks are already in via get_cell_crops. A mito that loses ALL of its
kNN edges this way (e.g. the few-mito side of a bipolar nucleus-flanking
distribution) is left with no spacing value -- expected and accepted
up front, not a bug to chase.

Test cell: nbmp_nhsesterstarred_cx43_488_1_airyscan_processing / cell1
(BMP4) -- also one of the two cells with a Fiji-marked hollow-region point
from the abandoned detector work, so the output PNG can be eyeballed for
plausibility against that even without exact coordinate re-derivation.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
from skimage.measure import regionprops

print = functools.partial(print, flush=True)

from split_mito_skeleton import (
    SEMANTIC_DIR, CELLS_DIR, EXPANSION_FACTOR, CELL_CROP_MARGIN_PX,
    find_cell_export_prefix, get_cell_crops,
)
from utils import (
    load_semantic_sample, read_imagej_scale, stack_zslice_export, label_instances,
    assign_instances_to_cells, connected_components,
)

# Fiji-marked hollow-region ground-truth points from the abandoned hollow-cavity
# detector work (project memory) -- full-image (z, y, x) voxel coords, keyed by
# the sample they belong to. Used here only as an optional plausibility check
# for the NEW spacing/distance-field analysis, not re-validating the old detector.
GT_HOLLOW_POINTS = {
    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing": (27, 789, 885),
    "bn_nhsesterstarred_tom20488_2_airyscan_processing": (16, 564, 872),
}


def get_crop_offset(image, labels, nucleus, cell_mask, cell_value, margin=CELL_CROP_MARGIN_PX):
    """Replicates get_cell_crops' internal bbox derivation just far enough to
    recover the crop's (z, y, x) offset -- get_cell_crops itself only yields
    the cropped arrays, not the offset, and it's needed here to map the
    full-image GT hollow point into this cell's local crop coordinates."""
    filtered_labels, mito_cell_of = assign_instances_to_cells(labels, cell_mask)
    nucleus_instances = connected_components(nucleus)
    _, nuc_cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)

    mito_keep_lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for iid, cv in mito_cell_of.items():
        mito_keep_lut[iid] = cv
    nuc_keep_lut = np.zeros(int(nucleus_instances.max()) + 1, dtype=np.int32)
    for iid, cv in nuc_cell_of.items():
        nuc_keep_lut[iid] = cv

    cell_region = cell_mask == cell_value
    mito_region = mito_keep_lut[labels] == cell_value
    nuc_region = nuc_keep_lut[nucleus_instances] == cell_value
    combined_region = cell_region | mito_region | nuc_region

    coords = np.argwhere(combined_region)
    lo = np.maximum(coords.min(axis=0) - margin, 0)
    return lo

DATA_DIR = Path(__file__).parent
SPLIT_DIR = DATA_DIR / "outputs_skeleton_split_naivews"
OUT_DIR = DATA_DIR / "outputs_skeleton_split_naivews" / "spacing_test"

K_NEIGHBORS = 5
N_SEGMENT_SAMPLES = 25  # points sampled along each candidate edge for the crossing check
EXCLUSION_PERCENTILE = 75  # candidate "sparse" contour = interpolated spacing >= this percentile of observed values
GRID_STEP_VOX = 8  # interpolation grid resolution, in voxels of the 2D projection


def compute_centroids_um(lbl_crop, scale_zyx):
    """Physical-space (um) centroids + their voxel-space counterparts, keyed
    by label id, via regionprops on the split label crop."""
    props = regionprops(lbl_crop)
    labels = np.array([p.label for p in props])
    centroids_vox = np.array([p.centroid for p in props])  # (N,3) z,y,x voxel coords
    centroids_um = centroids_vox * np.array(scale_zyx)
    return labels, centroids_vox, centroids_um


def edge_is_blocked(p0_vox, p1_vox, nuc_crop, cell_region_crop):
    """Sample points along the voxel-space segment p0->p1; blocked if any
    sample lands inside the nucleus or outside the cell's own footprint."""
    t = np.linspace(0.0, 1.0, N_SEGMENT_SAMPLES)[:, None]
    pts = p0_vox[None, :] * (1 - t) + p1_vox[None, :] * t
    idx = np.round(pts).astype(int)
    shape = np.array(nuc_crop.shape)
    idx = np.clip(idx, 0, shape - 1)
    in_nucleus = nuc_crop[idx[:, 0], idx[:, 1], idx[:, 2]]
    outside_cell = ~cell_region_crop[idx[:, 0], idx[:, 1], idx[:, 2]]
    return bool(np.any(in_nucleus) or np.any(outside_cell))


def compute_spacing(labels, centroids_vox, centroids_um, nuc_crop, cell_region_crop, k=K_NEIGHBORS):
    tree = cKDTree(centroids_um)
    # k+1 because the nearest "neighbor" of any point is itself (distance 0)
    dists, idxs = tree.query(centroids_um, k=min(k + 1, len(centroids_um)))

    mean_spacing = np.full(len(labels), np.nan)
    n_kept = np.zeros(len(labels), dtype=int)
    for i in range(len(labels)):
        kept = []
        for j, d in zip(idxs[i][1:], dists[i][1:]):  # skip self at position 0
            if not edge_is_blocked(centroids_vox[i], centroids_vox[j], nuc_crop, cell_region_crop):
                kept.append(d)
        n_kept[i] = len(kept)
        if kept:
            mean_spacing[i] = float(np.mean(kept))
    return mean_spacing, n_kept


def plot_result(centroids_vox, mean_spacing, n_kept, nuc_crop, cell_region_crop, out_path, title):
    """Max-intensity Z-projection scatter, colored by local spacing, with
    nucleus + cell outline for context. Isolated (n_kept==0) mito marked
    with an 'x' instead of a color, since they have no spacing value."""
    fig, ax = plt.subplots(figsize=(7, 7))

    cell_outline = cell_region_crop.max(axis=0)
    nuc_outline = nuc_crop.max(axis=0)
    ax.imshow(cell_outline, cmap="Greys", alpha=0.15, origin="upper")
    ax.contour(nuc_outline, levels=[0.5], colors="tab:blue", linewidths=1.2)

    isolated = n_kept == 0
    valid = ~isolated
    sc = ax.scatter(centroids_vox[valid, 2], centroids_vox[valid, 1],
                     c=mean_spacing[valid], cmap="magma", s=22, zorder=3)
    ax.scatter(centroids_vox[isolated, 2], centroids_vox[isolated, 1],
               marker="x", color="red", s=35, zorder=3,
               label=f"isolated (all edges blocked), n={isolated.sum()}")

    fig.colorbar(sc, ax=ax, label="mean kNN spacing (um), unblocked edges only")
    ax.set_title(title)
    ax.set_xlabel("x (voxels)")
    ax.set_ylabel("y (voxels)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_exclusion_overlay(centroids_vox, mean_spacing, n_kept, nuc_crop, cell_region_crop, out_path, title):
    """Illustrative only, NOT a validated detector -- same caution as the
    abandoned hollow-cavity work applies here (see project memory: v3/v4
    percentile/density thresholds on raw image intensity found zero hollows
    matching ground truth). This interpolates the per-object spacing metric
    (not raw intensity) onto a grid and contours it at a fixed percentile of
    the OBSERVED spacing values, purely so the user has something concrete
    to react to -- it is one arbitrary threshold choice, not a fitted or
    cross-validated boundary. Isolated objects (n_kept==0, no spacing value)
    are excluded from both the interpolation and the percentile calculation.
    """
    valid = (~np.isnan(mean_spacing)) & (n_kept > 0)
    xy = centroids_vox[valid][:, [2, 1]]  # (x, y) for the 2D projection
    vals = mean_spacing[valid]
    threshold = float(np.percentile(vals, EXCLUSION_PERCENTILE))

    cell_outline = cell_region_crop.max(axis=0)
    ny, nx = cell_outline.shape
    gx, gy = np.meshgrid(np.arange(0, nx, GRID_STEP_VOX), np.arange(0, ny, GRID_STEP_VOX))
    grid_vals = griddata(xy, vals, (gx, gy), method="linear")
    inside = cell_outline[np.clip(gy, 0, ny - 1), np.clip(gx, 0, nx - 1)]
    grid_vals = np.where(inside, grid_vals, np.nan)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cell_outline, cmap="Greys", alpha=0.15, origin="upper")
    nuc_outline = nuc_crop.max(axis=0)
    ax.contour(nuc_outline, levels=[0.5], colors="tab:blue", linewidths=1.2)

    if np.any(~np.isnan(grid_vals)) and np.nanmax(grid_vals) >= threshold:
        ax.contourf(gx, gy, grid_vals, levels=[threshold, np.nanmax(grid_vals) + 1e-6],
                    colors=["tab:red"], alpha=0.25, zorder=2)
        ax.contour(gx, gy, grid_vals, levels=[threshold], colors="tab:red", linewidths=1.8, zorder=2)

    sc = ax.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="magma", s=22, zorder=3)
    isolated = n_kept == 0
    if isolated.any():
        ax.scatter(centroids_vox[isolated, 2], centroids_vox[isolated, 1],
                   marker="x", color="red", s=35, zorder=3, label=f"isolated, n={isolated.sum()}")

    fig.colorbar(sc, ax=ax, label="mean kNN spacing (um)")
    ax.set_title(f"{title}\ncandidate exclusion contour: interpolated spacing >= p{EXCLUSION_PERCENTILE} "
                 f"({threshold:.2f} um) -- illustrative, not validated")
    ax.set_xlabel("x (voxels)")
    ax.set_ylabel("y (voxels)")
    if isolated.any():
        ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  exclusion-contour threshold (p{EXCLUSION_PERCENTILE}): {threshold:.3f} um")


def plot_distance_field(centroids_vox, cell_region_crop, nuc_crop, scale_zyx, out_path, title,
                         percentile=EXCLUSION_PERCENTILE, gt_point_local=None):
    """Distance-to-nearest-mito-centroid field over the WHOLE cell footprint
    -- unlike plot_exclusion_overlay above (which interpolates the kNN
    spacing metric and is blind to areas with NO mitochondria at all, since
    griddata can't interpolate where there's nothing to interpolate from),
    this queries every grid point's distance to its nearest centroid
    directly, so a genuinely empty patch shows up as a large, real distance
    value rather than an uncovered gap in the plot. 2D projection (Y,X only,
    Z collapsed) for consistency with the scatter plots above -- a
    simplification, not a full 3D distance transform. Still illustrative
    only, same caution as the abandoned hollow-cavity detector applies.
    """
    xy_um = centroids_vox[:, [2, 1]] * np.array([scale_zyx[2], scale_zyx[1]])
    tree = cKDTree(xy_um)

    cell_outline = cell_region_crop.max(axis=0)
    nuc_outline = nuc_crop.max(axis=0)
    ny, nx = cell_outline.shape
    gx, gy = np.meshgrid(np.arange(0, nx, GRID_STEP_VOX), np.arange(0, ny, GRID_STEP_VOX))
    grid_xy_um = np.stack([gx.ravel() * scale_zyx[2], gy.ravel() * scale_zyx[1]], axis=1)
    dist, _ = tree.query(grid_xy_um, k=1)
    dist_field = dist.reshape(gx.shape)

    gy_c = np.clip(gy, 0, ny - 1)
    gx_c = np.clip(gx, 0, nx - 1)
    valid_mask = cell_outline[gy_c, gx_c] & ~nuc_outline[gy_c, gx_c]
    dist_field = np.where(valid_mask, dist_field, np.nan)
    threshold = float(np.nanpercentile(dist_field, percentile))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cell_outline, cmap="Greys", alpha=0.15, origin="upper")
    im = ax.contourf(gx, gy, dist_field, levels=20, cmap="viridis", zorder=2)
    ax.contour(gx, gy, dist_field, levels=[threshold], colors="tab:red", linewidths=2, zorder=3)
    ax.contour(nuc_outline, levels=[0.5], colors="white", linewidths=1.5, zorder=3)
    ax.scatter(centroids_vox[:, 2], centroids_vox[:, 1], color="white", edgecolor="black",
               linewidths=0.5, s=14, zorder=4)

    if gt_point_local is not None:
        gz, gy_pt, gx_pt = gt_point_local
        ax.scatter([gx_pt], [gy_pt], marker="*", color="cyan", edgecolor="black",
                   s=260, zorder=5, label=f"Fiji-marked hollow GT point (z={gz})")
        ax.legend(loc="upper right", fontsize=8)

    fig.colorbar(im, ax=ax, label="distance to nearest mito centroid (um), 2D projection")
    ax.set_title(f"{title}\ndistance-to-nearest-mito field -- red contour = p{percentile} "
                 f"({threshold:.2f} um) -- illustrative, not validated")
    ax.set_xlabel("x (voxels)")
    ax.set_ylabel("y (voxels)")
    ax.set_aspect("equal")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  distance-field threshold (p{percentile}): {threshold:.3f} um")


def plot_volume_scatter(lbls, centroids_vox, features_df, cell_region_crop, nuc_crop, out_path, title,
                         gt_point_local=None, z_window=None):
    """z_window: optional (z_lo, z_hi) to restrict both the object scatter
    AND the cell/nucleus outline projection to a narrow Z range around a
    specific slice -- a full-stack max projection mixes objects from very
    different depths that only appear to overlap in XY, which can hide or
    fake a local pattern that's real (or not) on a single physical slice."""
    """Direct per-object volume_um3, not a derived spacing/distance metric --
    user's own reframing after seeing the spacing/distance-field result miss
    the Fiji-marked point: the "hollow" isn't an absence of mitochondria, it's
    a LOCAL SIZE pattern -- small/fragmented mito in the middle, surrounded by
    visibly larger ones. Log color scale since volume_um3 is heavily
    right-skewed (many small objects, few large ones) -- a linear scale would
    wash out exactly the small-vs-large contrast this is meant to show.
    magma colormap per established project preference (see feedback_colormaps
    memory) -- diverging colormaps (e.g. RdBu) are disliked here.
    """
    if z_window is not None:
        z_lo, z_hi = z_window
        cell_outline = cell_region_crop[z_lo:z_hi].max(axis=0)
        nuc_outline = nuc_crop[z_lo:z_hi].max(axis=0)
    else:
        cell_outline = cell_region_crop.max(axis=0)
        nuc_outline = nuc_crop.max(axis=0)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cell_outline, cmap="Greys", alpha=0.15, origin="upper")
    ax.contour(nuc_outline, levels=[0.5], colors="tab:blue", linewidths=1.2)

    # features_df's own centroid-0/1/2 columns are in PHYSICAL (um) units --
    # regionprops_table was called with spacing=scale_zyx upstream. Join by
    # label onto the voxel-space centroids computed earlier instead of
    # trusting those columns directly for a voxel-axis plot.
    vol_by_label = dict(zip(features_df["label"], features_df["volume_um3"]))
    vol = np.array([vol_by_label.get(int(l), np.nan) for l in lbls])
    keep = ~np.isnan(vol)
    if z_window is not None:
        z_lo, z_hi = z_window
        keep = keep & (centroids_vox[:, 0] >= z_lo) & (centroids_vox[:, 0] < z_hi)
    sc = ax.scatter(centroids_vox[keep, 2], centroids_vox[keep, 1],
                     c=vol[keep], cmap="magma", norm=LogNorm(vmin=vol[keep].min(), vmax=vol[keep].max()),
                     s=28, zorder=3)

    if gt_point_local is not None:
        gz, gy_pt, gx_pt = gt_point_local
        ax.scatter([gx_pt], [gy_pt], marker="*", color="cyan", edgecolor="black",
                   s=260, zorder=5, label=f"Fiji-marked hollow point (z={gz})")
        ax.legend(loc="upper right", fontsize=8)

    fig.colorbar(sc, ax=ax, label="volume_um3 (log scale)")
    ax.set_title(f"{title}\nper-object volume -- small/fragmented vs. large mito")
    ax.set_xlabel("x (voxels)")
    ax.set_ylabel("y (voxels)")
    ax.set_aspect("equal")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_one(sample_name, cell_value):
    split_path = SPLIT_DIR / sample_name / f"cell{cell_value}" / "mito_instances_split.tif"
    if not split_path.exists():
        raise FileNotFoundError(f"no split labels at {split_path}")
    split_lbl_full_crop = tifffile.imread(split_path)

    sample_dir = SEMANTIC_DIR / sample_name
    image, mito_mask, nucleus = load_semantic_sample(sample_dir)
    xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
    scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)
    prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
    cell_mask = stack_zslice_export(CELLS_DIR, prefix)
    labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))

    nuc_crop = cell_region_crop = None
    for cv, _img_crop, lbl_crop, nuc_c, cell_region_c in get_cell_crops(image, labels, nucleus, cell_mask):
        if cv == cell_value:
            nuc_crop, cell_region_crop = nuc_c, cell_region_c
            break
    if nuc_crop is None:
        raise RuntimeError(f"cell{cell_value} not found via get_cell_crops for {sample_name}")

    gt_point_local = None
    if sample_name in GT_HOLLOW_POINTS:
        offset = get_crop_offset(image, labels, nucleus, cell_mask, cell_value)
        gt_local = np.array(GT_HOLLOW_POINTS[sample_name]) - offset
        if np.all(gt_local >= 0) and np.all(gt_local < np.array(nuc_crop.shape)):
            gt_point_local = tuple(gt_local)
            print(f"  GT hollow point maps to local crop coords {gt_point_local} -- inside this cell's crop")
        else:
            print(f"  GT hollow point maps to local crop coords {tuple(gt_local)} -- OUTSIDE this cell's crop, skipping overlay")

    if split_lbl_full_crop.shape != nuc_crop.shape:
        raise RuntimeError(
            f"shape mismatch: split labels {split_lbl_full_crop.shape} vs "
            f"freshly-cropped masks {nuc_crop.shape} -- crop margin/logic must have "
            f"changed since the split was generated, re-derive nuc_crop/cell_region_crop "
            f"consistently before trusting this."
        )

    print(f"{sample_name}/cell{cell_value}: {split_lbl_full_crop.max()} labels in crop {split_lbl_full_crop.shape}")

    lbls, centroids_vox, centroids_um = compute_centroids_um(split_lbl_full_crop, scale_zyx)
    print(f"  {len(lbls)} objects, computing k={K_NEIGHBORS} spacing with nucleus/membrane-crossing edges pruned...")

    mean_spacing, n_kept = compute_spacing(lbls, centroids_vox, centroids_um, nuc_crop, cell_region_crop)

    n_isolated = int((n_kept == 0).sum())
    valid_spacing = mean_spacing[~np.isnan(mean_spacing)]
    print(f"  isolated (all {K_NEIGHBORS} edges blocked): {n_isolated}/{len(lbls)}")
    print(f"  spacing (um) over {len(valid_spacing)} valid objects: "
          f"min={valid_spacing.min():.3f} median={np.median(valid_spacing):.3f} "
          f"mean={valid_spacing.mean():.3f} max={valid_spacing.max():.3f} p95={np.percentile(valid_spacing, 95):.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{sample_name}_cell{cell_value}_spacing.png"
    plot_result(centroids_vox, mean_spacing, n_kept, nuc_crop, cell_region_crop, out_path,
                title=f"{sample_name} / cell{cell_value} -- kNN(k={K_NEIGHBORS}) mito spacing")
    print(f"  wrote {out_path}")

    excl_path = OUT_DIR / f"{sample_name}_cell{cell_value}_spacing_exclusion.png"
    plot_exclusion_overlay(centroids_vox, mean_spacing, n_kept, nuc_crop, cell_region_crop, excl_path,
                            title=f"{sample_name} / cell{cell_value}")
    print(f"  wrote {excl_path}")

    dist_path = OUT_DIR / f"{sample_name}_cell{cell_value}_distance_field.png"
    plot_distance_field(centroids_vox, cell_region_crop, nuc_crop, scale_zyx, dist_path,
                         title=f"{sample_name} / cell{cell_value}", gt_point_local=gt_point_local)
    print(f"  wrote {dist_path}")

    features_path = SPLIT_DIR / sample_name / f"cell{cell_value}" / "mito_features.tsv"
    features_df = pd.read_csv(features_path, sep="\t")
    vol_path = OUT_DIR / f"{sample_name}_cell{cell_value}_volume.png"
    plot_volume_scatter(lbls, centroids_vox, features_df, cell_region_crop, nuc_crop, vol_path,
                         title=f"{sample_name} / cell{cell_value}", gt_point_local=gt_point_local)
    print(f"  wrote {vol_path}")

    if gt_point_local is not None:
        gz = gt_point_local[0]
        z_win = (max(0, gz - 5), min(nuc_crop.shape[0], gz + 6))
        volz_path = OUT_DIR / f"{sample_name}_cell{cell_value}_volume_zwindow.png"
        plot_volume_scatter(lbls, centroids_vox, features_df, cell_region_crop, nuc_crop, volz_path,
                             title=f"{sample_name} / cell{cell_value} (z={z_win[0]}-{z_win[1]}, around marked z={gz})",
                             gt_point_local=gt_point_local, z_window=z_win)
        print(f"  wrote {volz_path}")


if __name__ == "__main__":
    run_one("nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", 1)
