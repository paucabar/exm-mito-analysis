"""
v4: two-scale density check, addressing v3's remaining risk of flagging
either the "opposite pole" of a bipolar cell (broadly mito-poor at large
scale) or a membrane-adjacent edge strip (also broadly mito-poor, and right
at the cell boundary) instead of a genuine compact interior cavity.

Coarse-scale density (large smoothing radius) defines a "region of interest"
-- only areas that are broadly mito-RICH at that scale are eligible at all.
Fine-scale density then finds the local dip WITHIN that region only. An
explicit minimum distance from the cell membrane is a second, direct guard
against the edge-strip failure mode.

Still calibrated against the same two Fiji ground-truth points as v3:
    BMP4: (z=27, y=789, x=885) in the exported crop's own index space
    BD:   (z=16, y=564, x=872)
"""
import re
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt, find_objects, gaussian_filter, label as cc_label

from utils import (
    assign_instances_to_cells,
    connected_components,
    label_instances,
    load_semantic_sample,
    read_imagej_scale,
    stack_zslice_export,
)

DATA_DIR = Path(__file__).parent
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
CELLS_DIR = DATA_DIR / "data_tom20" / "qppjct_nhs_tom20_annotations" / "export_semantic_cells" / "labels"
EXPANSION_FACTOR = 4.0
CELL_CROP_MARGIN_PX = 10

FINE_SMOOTH_UM = 0.25  # was 0.6 -- too large: smeared shell density all the
# way into a ~1.5um-radius hollow's center on a synthetic test (confirmed via
# debug_hollow_v4.py), matching the real ground-truth points' own scale
# (nearest actual mito was only 0.7-0.9um from the marked point).
LOW_DENSITY_THRESHOLD = 0.05
COARSE_SMOOTH_UM = 2.2
COARSE_DENSITY_THRESHOLD = 0.08   # "broadly mito-rich" region of interest
MIN_MEMBRANE_DIST_UM = 0.4        # explicit guard against edge strips
SHELL_UM = 1.5
MIN_SHELL_DENSITY = 0.15
MAX_COMPACT_RADIUS_UM = 3.0


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_cell_export_prefix(cells_dir, sample_name):
    prefixes = {re.sub(r"_z\d+\.ome\.tif$", "", f.name) for f in cells_dir.glob("*_z*.ome.tif")}
    for prefix in prefixes:
        if slugify(prefix) == sample_name:
            return prefix
    return None


def get_cell_crops(image, labels, nucleus, cell_mask, margin=CELL_CROP_MARGIN_PX):
    filtered_labels, mito_cell_of = assign_instances_to_cells(labels, cell_mask)
    nucleus_instances = connected_components(nucleus)
    filtered_nucleus_instances, nuc_cell_of = assign_instances_to_cells(nucleus_instances, cell_mask)

    mito_keep_lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for iid, cv in mito_cell_of.items():
        mito_keep_lut[iid] = cv
    nuc_keep_lut = np.zeros(int(nucleus_instances.max()) + 1, dtype=np.int32)
    for iid, cv in nuc_cell_of.items():
        nuc_keep_lut[iid] = cv

    for cell_value in range(1, int(cell_mask.max()) + 1):
        cell_region = cell_mask == cell_value
        if not cell_region.any():
            continue
        mito_region = mito_keep_lut[labels] == cell_value
        nuc_region = nuc_keep_lut[nucleus_instances] == cell_value
        combined_region = cell_region | mito_region | nuc_region

        coords = np.argwhere(combined_region)
        lo = np.maximum(coords.min(axis=0) - margin, 0)
        hi = np.minimum(coords.max(axis=0) + margin + 1, np.array(cell_mask.shape))
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))

        lbl_crop = filtered_labels[slices]
        lbl_crop = np.where(mito_keep_lut[lbl_crop] == cell_value, lbl_crop, 0)
        nuc_crop = filtered_nucleus_instances[slices]
        nuc_crop = nuc_keep_lut[nuc_crop] == cell_value
        cell_region_crop = cell_region[slices]

        yield cell_value, image[slices], lbl_crop, nuc_crop, cell_region_crop


def find_compact_hollows_v4(mito_mask, cytoplasm, cell_region, scale_zyx):
    fine_sigma = [FINE_SMOOTH_UM / s for s in scale_zyx]
    coarse_sigma = [COARSE_SMOOTH_UM / s for s in scale_zyx]
    density_fine = gaussian_filter(mito_mask.astype(float), sigma=fine_sigma)
    density_coarse = gaussian_filter(mito_mask.astype(float), sigma=coarse_sigma)

    dist_to_membrane = distance_transform_edt(cell_region, sampling=scale_zyx)

    region_of_interest = cytoplasm & (density_coarse >= COARSE_DENSITY_THRESHOLD) & \
        (dist_to_membrane >= MIN_MEMBRANE_DIST_UM)

    candidate = region_of_interest & (density_fine < LOW_DENSITY_THRESHOLD)
    comp, n = cc_label(candidate)
    if n == 0:
        return []

    sizes = np.bincount(comp.ravel())
    sizes[0] = 0

    # One O(N) pass to get every component's bounding box, instead of a
    # fresh full-array `comp == cid` + full-array EDT per component -- with
    # potentially hundreds of small scattered low-density regions (before
    # the coarse-density restriction narrows things down), that was the
    # actual cause of v3 taking 20+ minutes on just 2 samples.
    margin_vox = [int(np.ceil(SHELL_UM / s)) for s in scale_zyx]
    bboxes = find_objects(comp)

    results = []
    for cid, bbox in enumerate(bboxes, start=1):
        if bbox is None or sizes[cid] == 0:
            continue
        # Expand the bounding box by the shell radius so the local EDT/shell
        # computation has enough surrounding context, same margin pattern
        # used elsewhere in this codebase for per-object crops.
        lo = [max(0, s.start - m) for s, m in zip(bbox, margin_vox)]
        hi = [min(d, s.stop + m) for s, d, m in zip(bbox, comp.shape, margin_vox)]
        slices = tuple(slice(l, h) for l, h in zip(lo, hi))

        local_comp = comp[slices]
        blob_local = local_comp == cid
        coords = np.argwhere(blob_local).astype(float) * np.array(scale_zyx)
        extent = coords.max(axis=0) - coords.min(axis=0)
        if extent.max() > 2 * MAX_COMPACT_RADIUS_UM:
            continue

        local_cytoplasm = cytoplasm[slices]
        local_density_fine = density_fine[slices]
        dist_from_blob = distance_transform_edt(~blob_local, sampling=scale_zyx)
        shell_local = local_cytoplasm & (dist_from_blob > 0) & (dist_from_blob <= SHELL_UM)
        if not shell_local.any():
            continue
        shell_density = local_density_fine[shell_local].mean()
        if shell_density < MIN_SHELL_DENSITY:
            continue

        # Full-size mask only materialized for the (few) components that
        # pass every filter, not for every candidate.
        full_mask = np.zeros(comp.shape, dtype=bool)
        full_mask[slices] = blob_local

        volume_um3 = sizes[cid] * np.prod(scale_zyx)
        offset_um = np.array([s.start for s in slices]) * np.array(scale_zyx)
        results.append({
            "voxels": int(sizes[cid]), "volume_um3": float(volume_um3),
            "centroid_zyx_um": (coords.mean(axis=0) + offset_um).tolist(),
            "extent_zyx_um": extent.tolist(),
            "shell_density": float(shell_density),
            "mask": full_mask,
        })

    results.sort(key=lambda r: -r["volume_um3"])
    return results


def _main():
    MARKS = [
        ("BMP4", "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", (27, 789, 885)),
        ("BD",   "bn_nhsesterstarred_tom20488_2_airyscan_processing", (16, 564, 872)),
    ]

    for condition, sample_name, mark in MARKS:
        sample_dir = SEMANTIC_DIR / sample_name
        image, mito_mask_full, nucleus = load_semantic_sample(sample_dir)
        mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
        if mito_instances_path.exists():
            labels = tifffile.imread(mito_instances_path)
        else:
            labels = label_instances(mito_mask_full, has_border=bool(mito_mask_full.max() > 1))

        xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
        scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)

        prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
        cell_mask = stack_zslice_export(CELLS_DIR, prefix)

        cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop = next(
            get_cell_crops(image, labels, nucleus, cell_mask)
        )

        cytoplasm = cell_region_crop.astype(bool) & ~nuc_crop.astype(bool)
        mito_bool = lbl_crop > 0

        hollows = find_compact_hollows_v4(mito_bool, cytoplasm, cell_region_crop.astype(bool), scale_zyx)
        print(f"=== {condition}: {sample_name} ({len(hollows)} compact hollow(s) found) ===")

        dist_to_nuc_map = distance_transform_edt(~nuc_crop, sampling=scale_zyx)

        mark_hit = None
        for i, h in enumerate(hollows):
            min_dist_to_nucleus = float(dist_to_nuc_map[h["mask"]].min())
            contains_mark = bool(h["mask"][mark])
            if contains_mark:
                mark_hit = i
            print(f"  hollow #{i}: {h['voxels']} vox, {h['volume_um3']:.2f} um3, "
                  f"extent(zyx)={np.round(h['extent_zyx_um'], 2).tolist()} um, "
                  f"shell_density={h['shell_density']:.2f}, "
                  f"min_dist_to_nucleus={min_dist_to_nucleus:.2f} um"
                  f"{'  <-- CONTAINS THE MARKED POINT' if contains_mark else ''}")

        if mark_hit is None:
            print(f"  WARNING: marked point {mark} was NOT inside any detected hollow.")
        print()


if __name__ == "__main__":
    _main()
