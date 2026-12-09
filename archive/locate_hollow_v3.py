"""
Redesigned hollow-cavity detector, calibrated against the user's two
Fiji-marked ground-truth points (BMP4 and BD):
    BMP4: (z=27, y=789, x=885) in the exported crop's own index space
    BD:   (z=16, y=564, x=872)
Both confirmed (via inspect_marked_points.py): genuinely ~0% local mito
density within a 0.5-1.5um neighborhood, nearest actual mito 0.7-0.9um away,
nearest nucleus surface 2.2-3.4um away (NOT touching the nucleus).

Method: smooth mito occupancy (same local-density approach as the first,
"too permissive" attempt), but this time require the low-density region to
be a COMPACT connected component (bounded extent, not a thin strip) whose
immediate surrounding shell (out to ~1.5-2um) is substantially higher
density -- i.e. truly enclosed by a mito-rich neighborhood, not just
"low density somewhere in the cell" (the original bug) and not just
"touching mito at one point" (the morphological-closing attempt's bug,
which caught boundary-smoothing rims).
"""
import re
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt, gaussian_filter, label as cc_label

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

SMOOTH_UM = 0.6          # local-density smoothing radius
LOW_DENSITY_THRESHOLD = 0.05   # candidate hollow: local density below this
SHELL_UM = 1.5            # ring width just outside the candidate to check "surrounded"
MIN_SHELL_DENSITY = 0.15  # that ring must average at least this much mito density
MAX_COMPACT_RADIUS_UM = 3.0  # reject implausibly large/sprawling components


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


def find_compact_hollows(mito_mask, cytoplasm, scale_zyx):
    sigma = [SMOOTH_UM / s for s in scale_zyx]
    density = gaussian_filter(mito_mask.astype(float), sigma=sigma)

    candidate = cytoplasm & (density < LOW_DENSITY_THRESHOLD)
    comp, n = cc_label(candidate)
    if n == 0:
        return []

    sizes = np.bincount(comp.ravel())
    sizes[0] = 0

    results = []
    for cid in range(1, n + 1):
        if sizes[cid] == 0:
            continue
        blob = comp == cid
        coords = np.argwhere(blob).astype(float) * np.array(scale_zyx)
        extent = coords.max(axis=0) - coords.min(axis=0)
        # Reject sprawling/thin-strip components -- a real compact pocket
        # shouldn't span much more than MAX_COMPACT_RADIUS_UM in any axis.
        if extent.max() > 2 * MAX_COMPACT_RADIUS_UM:
            continue

        # Check the surrounding shell (out to SHELL_UM beyond the blob) has
        # real mito density -- confirms "enclosed", not just "locally sparse
        # in a generally sparse area" (the original bug).
        dist_from_blob = distance_transform_edt(~blob, sampling=scale_zyx)
        shell = cytoplasm & (dist_from_blob > 0) & (dist_from_blob <= SHELL_UM)
        if not shell.any():
            continue
        shell_density = density[shell].mean()
        if shell_density < MIN_SHELL_DENSITY:
            continue

        volume_um3 = sizes[cid] * np.prod(scale_zyx)
        results.append({
            "voxels": int(sizes[cid]), "volume_um3": float(volume_um3),
            "centroid_zyx_um": coords.mean(axis=0).tolist(),
            "extent_zyx_um": extent.tolist(),
            "shell_density": float(shell_density),
            "mask": blob,
        })

    results.sort(key=lambda r: -r["volume_um3"])
    return results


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

    hollows = find_compact_hollows(mito_bool, cytoplasm, scale_zyx)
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
