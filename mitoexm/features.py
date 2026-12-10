"""Per-object morphometric features and the per-cell summary.

Numerical code copied unchanged from the original utils.py and
split_mito_skeleton.recompute_features (snapshot commit c97da69). All measurements use
the physical (pre-expansion) voxel size ``scale_zyx`` = image voxel size / expansion factor;
volumes are not resampled to isotropic voxels.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from skimage.measure import marching_cubes, mesh_surface_area, regionprops_table
from skimage.morphology import skeletonize

from .segmentation import filter_nucleus_by_volume


_DEFAULT_PROPS = (
    "label",
    "area",                    # volume in µm³ when spacing is supplied
    "axis_major_length",       # µm
    "axis_minor_length",       # µm
    "inertia_tensor_eigvals",  # 3 eigenvalues, descending -- used to recover the MIDDLE axis (see below)
    "solidity",                # volume / convex-hull volume
    "euler_number",            # topology/branching (holes+loops), also a skeleton-free fallback signal
    "centroid",
    "bbox",
)


def extract_features(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    extra_props: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Compute per-label morphometric features.

    Passing `spacing` to regionprops_table causes `area` to be returned
    as physical volume (µm³) and all lengths in µm.
    """
    props_to_compute = list(_DEFAULT_PROPS) + list(extra_props or [])
    raw = regionprops_table(labels, spacing=scale_zyx, properties=props_to_compute)
    df = pd.DataFrame(raw)
    df.rename(columns={"area": "volume_um3"}, inplace=True)
    # `elongation` (major/minor only) conflates two very different 3D shapes:
    # a rod (prolate: major >> middle ~ minor) and a flattened disc (oblate:
    # major ~ middle >> minor) can have the SAME major/minor ratio. Verified
    # on real split mito data (2026-08-01): these objects are overwhelmingly
    # disc-like, not rod-like (median major/middle ~1.1, i.e. major~middle),
    # so `elongation` here is really tracking flatness, not tubular length --
    # kept only for backward comparison, not trusted as "how rod-shaped".
    df["elongation"] = (
        df["axis_major_length"] / df["axis_minor_length"].clip(lower=1e-9)
    )
    # Proper 3-axis (Zingg-style) shape decomposition: recover the MIDDLE
    # axis length from the same 3 inertia-tensor eigenvalues skimage itself
    # uses for axis_major_length/axis_minor_length (s1>=s2>=s3 eigenvalues,
    # semi-axes a>=b>=c: a=sqrt(10*(s1+s2-s3)), b=sqrt(10*(s1-s2+s3)),
    # c=sqrt(10*(-s1+s2+s3)) -- see skimage.measure._regionprops.
    # _inertia_eigvals_to_axes_lengths_3D). skimage exposes a and c by name
    # but not b -- computed here the identical way for unit/scale consistency.
    s1, s2, s3 = df["inertia_tensor_eigvals-0"], df["inertia_tensor_eigvals-1"], df["inertia_tensor_eigvals-2"]
    df["axis_middle_length"] = np.sqrt((10 * (s1 - s2 + s3)).clip(lower=0))
    # elongation_index: major/middle -- how rod-like (prolate) the object
    # actually is, independent of flatness. High only when the object has
    # ONE genuinely long axis, not two.
    df["elongation_index"] = df["axis_major_length"] / df["axis_middle_length"].clip(lower=1e-9)
    # flatness_index: middle/minor -- how disc-like (oblate) the object is.
    # High when two axes are similar and long relative to the third.
    df["flatness_index"] = df["axis_middle_length"] / df["axis_minor_length"].clip(lower=1e-9)
    df.drop(columns=["inertia_tensor_eigvals-0", "inertia_tensor_eigvals-1", "inertia_tensor_eigvals-2"], inplace=True)
    # Solidity (volume/convex-hull-volume) can mathematically never exceed 1 --
    # a degenerate convex hull (e.g. a genuinely single-Z-slice-thick object,
    # whose points are coplanar so the 3D hull has ~zero volume) can make
    # skimage's regionprops return inf. Clip rather than let that propagate
    # into feature volumes/plots (np.clip correctly caps inf to the bound).
    df["solidity"] = df["solidity"].clip(upper=1.0)
    return df


def compute_sphericity(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_volume_um3: float = 0.0,
) -> pd.DataFrame:
    """
    3D equivalent of circularity (Wadell's sphericity):
    pi^(1/3) * (6V)^(2/3) / A, where V is volume and A is surface area
    (computed via marching_cubes + mesh_surface_area on each object's own
    crop, since surface area isn't a built-in regionprops property in 3D).

    Verified on synthetic shapes: a voxelized sphere scores ~0.92 (close to
    the ideal 1.0 -- the gap is expected discretization error, not a bug),
    an elongated rod scores ~0.54 (correctly much lower).

    Objects at/below `min_volume_um3` are skipped -- too few voxels for a
    meaningful surface mesh -- and returned with sphericity=0,
    has_sphericity=False rather than NaN, so they aren't silently dropped
    from downstream multi-column analyses (same policy as
    extract_skeleton_features's has_skeleton).

    Returns a DataFrame with columns: label, sphericity, has_sphericity.
    """
    voxel_volume_um3 = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]
    records = []
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    for lid in label_ids:
        mask = labels == lid
        volume_um3 = int(mask.sum()) * voxel_volume_um3
        if volume_um3 <= min_volume_um3:
            records.append({"label": lid, "sphericity": 0.0, "has_sphericity": False})
            continue

        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(mask.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        crop = mask[slices]

        try:
            verts, faces, _, _ = marching_cubes(crop.astype(np.uint8), level=0.5, spacing=scale_zyx)
            area = mesh_surface_area(verts, faces)
            if area <= 0:
                raise ValueError("degenerate mesh")
            sph = (np.pi ** (1 / 3)) * ((6 * volume_um3) ** (2 / 3)) / area
            records.append({"label": lid, "sphericity": float(sph), "has_sphericity": True})
        except Exception:
            records.append({"label": lid, "sphericity": 0.0, "has_sphericity": False})

    return pd.DataFrame(records)


def _skeletonize_and_summarize(crop: np.ndarray, scale: tuple, min_branch_um: float):
    """Skeletonize one object's crop and return skan's branch summary, or None
    if skeletonization/summarization didn't produce anything usable."""
    skel = skeletonize(crop)
    if not skel.any():
        return None
    try:
        import skan
        skel_obj = skan.Skeleton(skel, spacing=scale)
        summary = skan.summarize(skel_obj)
    except Exception:
        return None
    if len(summary) == 0:
        return None
    if min_branch_um > 0:
        is_endpoint = summary["branch-type"].isin([1, 2])
        summary = summary[~is_endpoint | (summary["branch-distance"] >= min_branch_um)]
    return summary if len(summary) > 0 else None


def extract_skeleton_features(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    min_branch_um: float = 0.0,
    xy_downsample: int = 1,
) -> pd.DataFrame:
    """
    Compute per-label skeleton morphometrics using Lee skeletonization + skan.

    If *xy_downsample* > 1, each per-label crop is first tried downsampled in
    XY by that factor (reduces overbranching noise on large objects' irregular
    surfaces). If that produces no usable skeleton -- which happens for objects
    whose native size is already close to the downsample factor (verified: a
    mito with a ~20-22px native minor axis can collapse to a 1-6 voxel skeleton
    at 4x downsample, too few for skan to report any branches) -- falls back to
    skeletonizing that SAME object at native resolution instead of losing it.

    Short endpoint branches (types 1 and 2) shorter than *min_branch_um* are
    pruned before computing statistics.

    Returns a DataFrame with columns:
        label, skeleton_length_um, n_branches, mean_branch_length_um,
        max_branch_length_um, has_skeleton
    Labels where no skeleton could be extracted even at native resolution get
    0 (not NaN) for the length/branch columns -- so they aren't silently
    dropped by downstream code that might dropna() -- with has_skeleton=False
    marking them as genuinely absent rather than zero-length.
    """
    scale_ds = (
        scale_zyx[0],
        scale_zyx[1] * xy_downsample,
        scale_zyx[2] * xy_downsample,
    ) if xy_downsample > 1 else scale_zyx

    records = []
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    for lid in label_ids:
        mask = labels == lid

        # Crop to bounding box + 1-voxel padding (avoids border skeletonisation artefacts)
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(mask.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        crop = mask[slices]

        summary = None
        if xy_downsample > 1:
            summary = _skeletonize_and_summarize(crop[:, ::xy_downsample, ::xy_downsample], scale_ds, min_branch_um)
        if summary is None:
            summary = _skeletonize_and_summarize(crop, scale_zyx, min_branch_um)

        if summary is None:
            records.append(_empty_skel_record(lid))
            continue

        dist = summary["branch-distance"]
        records.append({
            "label":                  lid,
            "skeleton_length_um":     float(dist.sum()),
            "n_branches":             int(len(dist)),
            "mean_branch_length_um":  float(dist.mean()),
            "max_branch_length_um":   float(dist.max()),
            "has_skeleton":           True,
        })

    return pd.DataFrame(records)


def _empty_skel_record(lid: int) -> dict:
    return {
        "label":                  lid,
        "skeleton_length_um":     0.0,
        "n_branches":             0,
        "mean_branch_length_um":  0.0,
        "max_branch_length_um":   0.0,
        "has_skeleton":           False,
    }


def compute_nucleus_distances(
    labels: np.ndarray,
    nucleus_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
) -> pd.DataFrame:
    """
    Compute the minimum surface distance from each label to the nucleus.

    Uses EDT on the inverted nucleus mask so every voxel outside the nucleus
    holds its distance to the nearest nucleus surface voxel. Per-label minimum
    is the closest point of that mitochondrion to the nucleus surface.

    Returns a DataFrame with columns: label, dist_to_nucleus_um.
    """
    from scipy.ndimage import distance_transform_edt

    dist_map = distance_transform_edt(
        ~nucleus_mask.astype(bool), sampling=scale_zyx
    )

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    records = [
        {"label": int(lid), "dist_to_nucleus_um": float(dist_map[labels == lid].min())}
        for lid in label_ids
    ]
    return pd.DataFrame(records)


def compute_membrane_distances(
    labels: np.ndarray,
    cell_mask: np.ndarray,
    scale_zyx: tuple[float, float, float],
) -> pd.DataFrame:
    """
    Compute the minimum distance from each label (mito instance) to the
    nearest edge of its own cell.

    Unlike compute_nucleus_distances (mito sits OUTSIDE the nucleus, looking
    in -- EDT on the inverted mask), mito sits INSIDE the cell, looking out --
    so this uses distance_transform_edt directly on `cell_mask` (NOT
    inverted): for every voxel inside the cell, this gives its distance to
    the nearest voxel outside it (the membrane/edge). Per-label minimum is
    the closest point of that mitochondrion to the cell edge -- same
    "closest point" convention as dist_to_nucleus_um.

    Returns a DataFrame with columns: label, dist_to_membrane_um.
    """
    from scipy.ndimage import distance_transform_edt

    dist_map = distance_transform_edt(cell_mask.astype(bool), sampling=scale_zyx)

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    records = [
        {"label": int(lid), "dist_to_membrane_um": float(dist_map[labels == lid].min())}
        for lid in label_ids
    ]
    return pd.DataFrame(records)


def compute_neighbor_stats(
    labels: np.ndarray,
    scale_zyx: tuple[float, float, float],
    radii_um: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> pd.DataFrame:
    """
    Per-object nearest-neighbor distance and neighbor counts at fixed radii,
    computed over each object's SURFACE voxels only (mask minus its own
    binary erosion) rather than the full volume -- far fewer points to feed
    a KD-tree while still giving the correct closest-point-to-closest-point
    distance between objects.

    nearest_neighbor_dist_um: minimum surface-to-surface distance from this
    object to any OTHER object in `labels` (same volume/cell scope).

    n_neighbors_<r>um: number of DISTINCT other objects with at least one
    surface voxel within `r` microns of this object's surface -- the
    CellProfiler MeasureObjectNeighbors convention (fixed-radius distinct
    neighbor count), run at multiple radii rather than a single cutoff.
    Ripley's K-function is the classical full radius-response-curve
    alternative if a whole curve turns out more informative than a few
    fixed points.

    Returns a DataFrame with columns: label, nearest_neighbor_dist_um,
    n_neighbors_<r>um (one per entry in radii_um).
    """
    from scipy.spatial import cKDTree
    from scipy.ndimage import binary_erosion, find_objects

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]

    if len(label_ids) < 2:
        # nothing to compare against for a nearest-neighbor computation
        records = []
        for lid in label_ids:
            rec = {"label": int(lid), "nearest_neighbor_dist_um": float("nan")}
            for r in radii_um:
                rec[f"n_neighbors_{r:g}um"] = 0
            records.append(rec)
        return pd.DataFrame(records)

    scale = np.array(scale_zyx)
    surface_points_by_label = {}

    # One find_objects pass instead of a full-volume comparison per label.
    _bboxes = find_objects(labels)
    for lid in label_ids:
        obj_slices = _bboxes[lid - 1]
        if obj_slices is None:
            continue
        lo = np.maximum(np.array([s.start for s in obj_slices]) - 1, 0)
        hi = np.minimum(np.array([s.stop for s in obj_slices]) + 1, np.array(labels.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        mask = labels[slices] == lid
        surface = mask & ~binary_erosion(mask)
        surf_coords = np.argwhere(surface) + lo  # back to full-volume coords
        pts_um = surf_coords * scale
        surface_points_by_label[lid] = pts_um

    # Minimum surface-to-surface distance between every pair of objects, using one small
    # KD-tree per object and k=1 queries (memory bounded by the object sizes, unlike a
    # single tree over all points queried by radius, which ran out of memory on dense cells).
    label_trees = {lid: cKDTree(pts) for lid, pts in surface_points_by_label.items()}
    label_ids_list = list(surface_points_by_label.keys())

    records = []
    for lid in label_ids_list:
        own_pts = surface_points_by_label[lid]
        rec = {"label": int(lid)}

        other_dists = []
        for other_lid in label_ids_list:
            if other_lid == lid:
                continue
            other_pts = surface_points_by_label[other_lid]
            # Query whichever side is smaller against the other's tree --
            # keeps both the query batch and the tree itself as small as
            # possible either way.
            if len(own_pts) <= len(other_pts):
                d, _ = label_trees[other_lid].query(own_pts, k=1)
            else:
                d, _ = label_trees[lid].query(other_pts, k=1)
            other_dists.append(float(d.min()))

        dists_arr = np.array(other_dists) if other_dists else np.array([])
        for r in radii_um:
            rec[f"n_neighbors_{r:g}um"] = int(np.count_nonzero(dists_arr <= r)) if dists_arr.size else 0
        rec["nearest_neighbor_dist_um"] = float(dists_arr.min()) if dists_arr.size else float("nan")
        records.append(rec)

    return pd.DataFrame(records)


def compute_network_summary(features: pd.DataFrame) -> dict:
    """
    Per-cell mitochondrial network complexity/fragmentation summary -- same
    style as Fiji's MiNA (Mitochondrial Network Analysis) toolkit, built
    entirely from columns already computed by extract_features /
    extract_skeleton_features rather than a new low-level algorithm.

    Expects `features` to be one cell's full per-object feature table (after
    all merges). Returns a flat dict suitable for one row of a
    cell_summary.tsv (one row per cell).

    fragmentation_index = n_objects / total_mito_volume: MiNA-style ratio --
    higher means more, smaller fragments (fissioned); lower means fewer,
    larger connected components (fused/networked) at similar total mass.
    branch_density_per_um3 follows the same logic using skeleton junctions
    instead of raw object count.

    top1_volume_fraction = largest single object's volume / total_mito_volume:
    fragmentation_index is purely count-based, so it can't tell "one huge
    networked object + many small fragments" apart from "many similarly-sized
    objects" at the same n_objects/total_volume -- confirmed on real data
    (Nmat Cell1): 87 objects, fragmentation_index looks like a fragmented
    population, but the single largest object alone holds 39% of all mito
    volume, and the top 10 hold 79% -- the cell is actually network-dominated
    by mass even though most objects BY COUNT are small fragments.
    top1_volume_fraction makes that dominance visible directly.
    """
    n_objects = len(features)
    total_volume = float(features["volume_um3"].sum())
    total_branches = int(features["n_branches"].sum())
    return {
        "n_objects": n_objects,
        "total_mito_volume_um3": total_volume,
        "mean_volume_per_object_um3": total_volume / n_objects if n_objects else 0.0,
        "fragmentation_index": n_objects / total_volume if total_volume > 0 else float("nan"),
        "total_branches": total_branches,
        "branch_density_per_um3": total_branches / total_volume if total_volume > 0 else float("nan"),
        "mean_euler_number": float(features["euler_number"].mean()) if n_objects else float("nan"),
        "top1_volume_fraction": (
            float(features["volume_um3"].max()) / total_volume if total_volume > 0 else float("nan")
        ),
    }


def measure_cell(labels, nucleus_crop, cell_region_crop, scale_zyx, params, log=print):
    """Per-object feature table and per-cell summary for one cell's (split) label crop.

    Same functions, order and thresholds as the original ``recompute_features``:
    nucleus noise filter -> regionprops features (objects < min_volume_um3 dropped,
    axis ratios clipped) -> sphericity -> skeleton -> distance to nucleus / membrane ->
    neighbour statistics -> cell summary. Sphericity, skeleton, distance and neighbour
    functions run on the full label crop, so sub-threshold objects still count as
    neighbours (see README, known quirks); their rows are dropped by the left merge.
    """
    p = params
    nucleus = filter_nucleus_by_volume(nucleus_crop, scale_zyx, p["min_nucleus_volume_um3"], p["min_nucleus_solidity"])
    log("  measure: nucleus filtered")

    features = extract_features(labels, scale_zyx)
    features = features[features["volume_um3"] >= p["min_volume_um3"]].copy()
    features["elongation"] = features["elongation"].clip(upper=p["max_elongation"])
    features["elongation_index"] = features["elongation_index"].clip(upper=p["max_elongation_index"])
    features["flatness_index"] = features["flatness_index"].clip(upper=p["max_flatness_index"])
    log(f"  measure: regionprops features ({len(features)} objects >= {p['min_volume_um3']} um3)")

    sphericity = compute_sphericity(labels, scale_zyx, min_volume_um3=p["min_volume_um3"])
    features = features.merge(sphericity, on="label", how="left")
    log("  measure: sphericity")

    skel_features = extract_skeleton_features(
        labels, scale_zyx, min_branch_um=p["min_branch_um"], xy_downsample=p["skeleton_xy_downsample"]
    )
    features = features.merge(skel_features, on="label", how="left")
    log("  measure: skeletons")

    features = features.merge(compute_nucleus_distances(labels, nucleus, scale_zyx), on="label", how="left")
    features = features.merge(compute_membrane_distances(labels, cell_region_crop, scale_zyx), on="label", how="left")
    log("  measure: distances to nucleus / membrane")

    neighbor_stats = compute_neighbor_stats(labels, scale_zyx, radii_um=tuple(p["neighbor_radii_um"]))
    features = features.merge(neighbor_stats, on="label", how="left")
    log("  measure: neighbour statistics")

    return features, compute_network_summary(features)
