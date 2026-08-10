"""
Naive watershed baseline (EDT local maxima -> markers -> watershed(-EDT)),
applied for real to produce instance labels + recomputed features, so the
result can be visually judged via story2 -- not just counted.

Scope: just the 2 nmat cells (the ones with the giant 342/334-branch
network object -- the actual case in question), at a single loose
min_dist_um (0.8, the loosest of the 3 values tested in
scratchpad_naive_watershed.py; 0.3 already confirmed to shatter the giant
object into 96 pieces, so starting from the setting most likely to look
reasonable rather than repeating that).

Writes to outputs_final/<sample>/cellN/ -- same schema as
split_mito_skeleton.py's output (mito_instances_split.tif + mito_features.tsv
with n_branches) so render_story2_split.py can be reused unmodified.
"""
from __future__ import annotations

import functools
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage.measure import label as cc_label
from skimage.segmentation import watershed

print = functools.partial(print, flush=True)

from split_mito_skeleton import (
    SEMANTIC_DIR, CELLS_DIR, EXPANSION_FACTOR, MIN_NUCLEUS_VOLUME_UM3, MIN_NUCLEUS_SOLIDITY,
    MIN_VOLUME_UM3, MAX_ELONGATION, MIN_BRANCH_UM, SKEL_DOWNSAMPLE, NEIGHBOR_RADII_UM,
    MAX_MEMORY_GB, find_cell_export_prefix, get_cell_crops, recompute_features,
)
from utils import check_memory_safety, label_instances, load_semantic_sample, read_imagej_scale, stack_zslice_export

DATA_DIR = Path(__file__).parent
# MITO_SPLIT_OUTPUT_DIR: override for parameter-sweep runs that shouldn't
# overwrite the canonical outputs_final/ tree -- default unchanged.
SPLIT_OUTPUT_DIR = DATA_DIR / os.environ.get("MITO_SPLIT_OUTPUT_DIR", "outputs_final")

MIN_DIST_UM = float(os.environ.get("MITO_NAIVEWS_MIN_DIST_UM", "0.8"))
MIN_SPLIT_FRAGMENT_UM3 = 0.02

# MITO_NAIVEWS_TARGETS: "sample:cell,sample:cell,..." overrides the default
# (both nmat cells) -- e.g. "nbmp_tom20_3_airyscan_processing:1,bn_nhsesterstarred_tom20488_3_airyscan_processing:1"
# for the 2 disconnected/compact specificity-check cells used elsewhere this session.
_targets_env = os.environ.get("MITO_NAIVEWS_TARGETS")
if _targets_env:
    TARGETS = [(s, int(c)) for s, c in (pair.split(":") for pair in _targets_env.split(","))]
else:
    TARGETS = [
        ("nmat_nhs_tom20_airyscanprocessing", 1),
        ("nmat_nhs_tom20_airyscanprocessing", 2),
    ]


def local_maxima_coords(dist_map, mask_crop, min_dist_um, scale_zyx, threshold_abs=0.05):
    """Same intent as skimage.feature.peak_local_max(footprint=<ellipsoid>),
    but with a rectangular per-axis window (`size=` tuple) instead of an
    arbitrary boolean footprint array -- scipy's maximum_filter can
    decompose a rectangular window into 3 sequential 1D passes (separable),
    which is why this is dramatically cheaper than the ellipsoid footprint
    path: that one forced scipy's slow, memory-hungry arbitrary-footprint
    code, which is what caused the widespread MemoryErrors at min_dist=0.8
    (not something specific to the giant object -- confirmed 37/37 attempted
    objects failed the same way). A rectangular window is a slightly
    coarser approximation of "distance" (closer to Chebyshev than
    Euclidean) but that distinction doesn't matter here -- it's already an
    approximate exclusion radius, not a precision-critical measurement."""
    size = tuple(max(1, int(round(2 * min_dist_um / s)) + 1) for s in scale_zyx)
    local_max = ndi.maximum_filter(dist_map, size=size, mode="nearest")
    is_peak = (dist_map == local_max) & mask_crop & (dist_map >= threshold_abs)
    return np.argwhere(is_peak)


def naive_watershed_split(mask_crop, scale_zyx, min_dist_um):
    dist_map = ndi.distance_transform_edt(mask_crop, sampling=scale_zyx)
    coords = local_maxima_coords(dist_map, mask_crop, min_dist_um, scale_zyx)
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
    keep = counts * voxel_vol >= MIN_SPLIT_FRAGMENT_UM3
    if keep.sum() < 2:
        return None
    piece_volumes = {int(pid): float(cnt * voxel_vol) for pid, cnt, k in zip(piece_ids, counts, keep) if k}
    return labels_out, piece_volumes


def process_cell(lbl_crop, scale_zyx, log_prefix):
    new_lbl_crop = lbl_crop.copy()
    next_free_label = int(lbl_crop.max()) + 1
    report_rows = []

    label_ids = np.unique(lbl_crop)
    label_ids = label_ids[label_ids > 0]
    print(f"  {log_prefix}: scanning {len(label_ids)} object(s) (min_dist_um={MIN_DIST_UM})...")

    for obj_i, lid in enumerate(label_ids):
        check_memory_safety(MAX_MEMORY_GB)
        if obj_i % 10 == 0:
            import psutil
            print(f"  {log_prefix}: object {obj_i}/{len(label_ids)} (mem {psutil.Process().memory_info().rss / 1e9:.2f} GB)")

        mask = lbl_crop == lid
        coords = np.argwhere(mask)
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, np.array(lbl_crop.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
        mask_crop = mask[slices]
        if mask_crop.sum() < 10:
            continue

        try:
            result = naive_watershed_split(mask_crop, scale_zyx, MIN_DIST_UM)
        except Exception as e:
            print(f"  {log_prefix} label {lid}: FAILED ({type(e).__name__}: {e}) -- left unsplit")
            traceback.print_exc()
            continue
        if result is None:
            continue
        new_labels_local, piece_volumes = result

        piece_ids_sorted = sorted(piece_volumes, key=piece_volumes.get, reverse=True)
        id_map = {piece_ids_sorted[0]: int(lid)}
        for pid in piece_ids_sorted[1:]:
            id_map[pid] = next_free_label
            next_free_label += 1

        new_lbl_crop[slices][mask_crop] = 0
        for local_pid, global_id in id_map.items():
            new_lbl_crop[slices][new_labels_local == local_pid] = global_id

        for local_pid, global_id in id_map.items():
            report_rows.append({
                "original_label": int(lid), "new_label": global_id,
                "n_pieces": len(piece_volumes), "piece_volume_um3": piece_volumes[local_pid],
            })
        print(f"  {log_prefix} label {lid}: SPLIT into {len(piece_volumes)} piece(s) (new ids {list(id_map.values())})")

    return new_lbl_crop, report_rows


def _main():
    run_start = time.time()
    print(f"Naive watershed split -- min_dist_um={MIN_DIST_UM}, {len(TARGETS)} cell(s) targeted")
    print(f"Output tree: {SPLIT_OUTPUT_DIR}")

    for sample_name, cell_value in TARGETS:
        t0 = time.time()
        print(f"\n=== {sample_name} / cell{cell_value} ===")
        try:
            sample_dir = SEMANTIC_DIR / sample_name
            image, mito_mask, nucleus = load_semantic_sample(sample_dir)
            mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
            labels = tifffile.imread(mito_instances_path) if mito_instances_path.exists() else label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))
            xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
            scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)
            prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
            cell_mask = stack_zslice_export(CELLS_DIR, prefix)

            for cv, img_crop, lbl_crop, nuc_crop, cell_region_crop in get_cell_crops(image, labels, nucleus, cell_mask):
                if cv != cell_value:
                    continue
                check_memory_safety(MAX_MEMORY_GB)
                new_lbl_crop, report_rows = process_cell(lbl_crop, scale_zyx, f"{sample_name}/cell{cell_value}")

                out_dir = SPLIT_OUTPUT_DIR / sample_name / f"cell{cell_value}"
                out_dir.mkdir(parents=True, exist_ok=True)

                features, cell_summary = recompute_features(
                    new_lbl_crop, nuc_crop, cell_region_crop, scale_zyx, log_prefix=f"{sample_name}/cell{cell_value}"
                )
                features.to_csv(out_dir / "mito_features.tsv", sep="\t", index=False)
                pd.DataFrame([cell_summary]).to_csv(out_dir / "cell_summary.tsv", sep="\t", index=False)
                tifffile.imwrite(out_dir / "mito_instances_split.tif", new_lbl_crop.astype(np.uint16))
                pd.DataFrame(report_rows).to_csv(out_dir / "split_events.tsv", sep="\t", index=False)

                n_orig_split = len(set(r["original_label"] for r in report_rows)) if report_rows else 0
                print(f"  {n_orig_split} object(s) split into {len(report_rows)} piece(s) total -> {out_dir}")
        except Exception:
            print(f"  ERROR processing {sample_name}/cell{cell_value} -- skipping, continuing batch.")
            traceback.print_exc()
        finally:
            print(f"  done in {time.time() - t0:.1f}s")

    print(f"\n=== ALL DONE in {time.time() - run_start:.1f}s total ===")


if __name__ == "__main__":
    _main()
