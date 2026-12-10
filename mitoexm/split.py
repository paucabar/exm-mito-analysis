"""Naive watershed splitting of merged mitochondria.

Each instance is split independently: Euclidean distance transform (physical units) ->
local maxima at least ``min_dist_um`` apart (rectangular window) -> seeded watershed on
-EDT inside the object. Numerical code copied unchanged from the original
split_mito_naive_watershed.py (snapshot commit c97da69).
"""
from __future__ import annotations

import traceback

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as cc_label
from skimage.segmentation import watershed

from .segmentation import check_memory_safety


def local_maxima_coords(dist_map, mask_crop, min_dist_um, scale_zyx, threshold_abs=0.05):
    """Coordinates of EDT local maxima inside ``mask_crop``.

    A voxel is a peak if it equals the maximum of a rectangular window of
    ``2 * min_dist_um`` (+1 voxel) per axis and its EDT value is >= ``threshold_abs`` (um).
    The rectangular window is separable (fast, low memory); it approximates a
    Chebyshev rather than Euclidean exclusion radius."""
    size = tuple(max(1, int(round(2 * min_dist_um / s)) + 1) for s in scale_zyx)
    local_max = ndi.maximum_filter(dist_map, size=size, mode="nearest")
    is_peak = (dist_map == local_max) & mask_crop & (dist_map >= threshold_abs)
    return np.argwhere(is_peak)


def naive_watershed_split(mask_crop, scale_zyx, min_dist_um, threshold_abs=0.05, min_fragment_um3=0.02):
    """Split one binary object. Returns None (leave unsplit) or (labels_out, {piece_id: volume_um3}).

    Adjacent peak voxels are merged into one marker (26-connectivity). Pieces smaller than
    ``min_fragment_um3`` are not returned; the caller erases their voxels. The object is left
    unsplit if fewer than 2 markers or fewer than 2 pieces >= ``min_fragment_um3`` remain."""
    dist_map = ndi.distance_transform_edt(mask_crop, sampling=scale_zyx)
    coords = local_maxima_coords(dist_map, mask_crop, min_dist_um, scale_zyx, threshold_abs)
    if len(coords) < 2:
        return None

    markers_bool = np.zeros(mask_crop.shape, dtype=bool)
    markers_bool[tuple(coords.T)] = True
    markers = cc_label(markers_bool, connectivity=3)
    if markers.max() < 2:
        return None

    labels_out = watershed(-dist_map, markers=markers, mask=mask_crop)
    voxel_vol = scale_zyx[0] * scale_zyx[1] * scale_zyx[2]
    piece_ids, counts = np.unique(labels_out[labels_out > 0], return_counts=True)
    keep = counts * voxel_vol >= min_fragment_um3
    if keep.sum() < 2:
        return None
    piece_volumes = {int(pid): float(cnt * voxel_vol) for pid, cnt, k in zip(piece_ids, counts, keep) if k}
    return labels_out, piece_volumes


def split_cell_objects(lbl_crop, scale_zyx, params, log_prefix="", log=print):
    """Apply :func:`naive_watershed_split` to every instance of one cell's label crop.

    The largest piece keeps the original label id; other pieces get new ids starting at
    ``lbl_crop.max() + 1`` in processing order (objects by increasing id, pieces by
    decreasing volume). Returns (new_lbl_crop, split_event_rows, failures) where
    ``failures`` lists (label, error message) of objects left unsplit because of an error.
    """
    p = params
    new_lbl_crop = lbl_crop.copy()
    next_free_label = int(lbl_crop.max()) + 1
    report_rows, failures = [], []

    label_ids = np.unique(lbl_crop)
    label_ids = label_ids[label_ids > 0]
    log(f"  {log_prefix}: scanning {len(label_ids)} object(s) (min_dist_um={p['min_dist_um']})...")

    for obj_i, lid in enumerate(label_ids):
        check_memory_safety(p["max_memory_gb"])
        if obj_i % 10 == 0:
            import psutil
            log(f"  {log_prefix}: object {obj_i}/{len(label_ids)} (mem {psutil.Process().memory_info().rss / 1e9:.2f} GB)")

        mask = lbl_crop == lid
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(lbl_crop.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        mask_crop = mask[slices]
        if mask_crop.sum() < p["min_split_voxels"]:
            continue

        try:
            result = naive_watershed_split(mask_crop, scale_zyx, p["min_dist_um"],
                                           p["peak_threshold_um"], p["min_split_fragment_um3"])
        except Exception as e:  # kept from the original: one failing object is left unsplit
            log(f"  {log_prefix} label {lid}: FAILED ({type(e).__name__}: {e}) -- left unsplit")
            traceback.print_exc()
            failures.append((int(lid), f"{type(e).__name__}: {e}"))
            continue
        if result is None:
            continue
        new_labels_local, piece_volumes = result

        piece_ids_sorted = sorted(piece_volumes, key=piece_volumes.get, reverse=True)
        id_map = {piece_ids_sorted[0]: int(lid)}
        for pid in piece_ids_sorted[1:]:
            id_map[pid] = next_free_label
            next_free_label += 1

        # Objects are disjoint, so writing only into this object's own footprint is safe.
        new_lbl_crop[slices][mask_crop] = 0
        for local_pid, global_id in id_map.items():
            new_lbl_crop[slices][new_labels_local == local_pid] = global_id

        for local_pid, global_id in id_map.items():
            report_rows.append({
                "original_label": int(lid), "new_label": global_id,
                "n_pieces": len(piece_volumes), "piece_volume_um3": piece_volumes[local_pid],
            })
        log(f"  {log_prefix} label {lid}: SPLIT into {len(piece_volumes)} piece(s) (new ids {list(id_map.values())})")

    return new_lbl_crop, report_rows, failures
