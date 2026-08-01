"""
Inspect the local neighborhood around the user's Fiji-marked points (from
inspect_marked_points.py's companion ROI parser), in the SAME cropped
coordinate system as the exported hollow_stack_*.tif files (reproducible,
since get_cell_crops depends only on the underlying data).
"""
import re
from pathlib import Path

import numpy as np
import tifffile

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


# (condition, sample_name, marked point in the exported crop's own ZYX index
# space -- Z from ImageJ 'position' (1-indexed -> -1), Y/X from the ROI
# bounding-box center)
MARKS = [
    ("BMP4", "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing", (28 - 1, 789, 885)),
    ("BD",   "bn_nhsesterstarred_tom20488_2_airyscan_processing", (17 - 1, 564, 872)),
]

for condition, sample_name, (z, y, x) in MARKS:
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

    print(f"=== {condition}: {sample_name} ===")
    print(f"crop shape: {cell_region_crop.shape}, marked point (z,y,x)=({z},{y},{x})")
    if not (0 <= z < cell_region_crop.shape[0] and 0 <= y < cell_region_crop.shape[1] and 0 <= x < cell_region_crop.shape[2]):
        print("  OUT OF BOUNDS for this crop!")
        continue

    print(f"  at point: mito={lbl_crop[z,y,x] > 0} (label={lbl_crop[z,y,x]}), "
          f"nucleus={nuc_crop[z,y,x]}, in_cell={cell_region_crop[z,y,x]}")

    # Look at a local neighborhood (a small cube) around the point to see the
    # actual mito/nucleus arrangement -- radius in voxels, roughly matching
    # a few um given the fine XY calibration.
    for r_um, r_z, r_yx in [(0.5, 8, 40), (1.5, 25, 120)]:
        z0, z1 = max(0, z - r_z), min(cell_region_crop.shape[0], z + r_z + 1)
        y0, y1 = max(0, y - r_yx), min(cell_region_crop.shape[1], y + r_yx + 1)
        x0, x1 = max(0, x - r_yx), min(cell_region_crop.shape[2], x + r_yx + 1)
        local_mito = lbl_crop[z0:z1, y0:y1, x0:x1] > 0
        local_nuc = nuc_crop[z0:z1, y0:y1, x0:x1]
        local_cyto = cell_region_crop[z0:z1, y0:y1, x0:x1] & ~local_nuc
        mito_frac = local_mito[local_cyto].mean() if local_cyto.any() else float("nan")
        print(f"  local window (~{r_um}um half-extent box): mito_fraction_of_cytoplasm={mito_frac:.3f}, "
              f"nucleus_present={local_nuc.any()}, window_voxels={local_cyto.sum()}")

    # Distance from the marked point to the nearest actual mito voxel and
    # nearest nucleus voxel (direct, not the smoothed/closed versions).
    from scipy.ndimage import distance_transform_edt
    dist_to_mito = distance_transform_edt(~(lbl_crop > 0), sampling=scale_zyx)
    dist_to_nuc = distance_transform_edt(~nuc_crop, sampling=scale_zyx)
    print(f"  distance to nearest mito voxel: {dist_to_mito[z,y,x]:.3f} um")
    print(f"  distance to nearest nucleus voxel: {dist_to_nuc[z,y,x]:.3f} um")
    print()
