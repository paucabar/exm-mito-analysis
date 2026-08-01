"""
Export a semantic label stack (0=background, 1=mito, 2=nucleus) per cell,
cropped to that cell's own bounding box, with proper ImageJ calibration --
for manual inspection/annotation in Fiji (e.g. marking the cavity centroid
with an ROI). BMP4 and BD only, per request -- Control doesn't show the
effect visually.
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
COMPARISON_DIR = DATA_DIR / "outputs" / "comparison"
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


SAMPLES = [
    ("BMP4", "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing"),
    ("BD",   "bn_nhsesterstarred_tom20488_2_airyscan_processing"),
]

for condition, sample_name in SAMPLES:
    sample_dir = SEMANTIC_DIR / sample_name
    image, mito_mask_full, nucleus = load_semantic_sample(sample_dir)
    mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
    if mito_instances_path.exists():
        labels = tifffile.imread(mito_instances_path)
    else:
        labels = label_instances(mito_mask_full, has_border=bool(mito_mask_full.max() > 1))

    xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
    z_spacing_native = z_spacing_um / EXPANSION_FACTOR
    xy_pixel_native = xy_pixel_um / EXPANSION_FACTOR

    prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
    cell_mask = stack_zslice_export(CELLS_DIR, prefix)

    cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop = next(
        get_cell_crops(image, labels, nucleus, cell_mask)
    )

    semantic = np.zeros(lbl_crop.shape, dtype=np.uint8)
    semantic[lbl_crop > 0] = 1
    semantic[nuc_crop] = 2  # nucleus overwrites mito in the rare case of overlap at the border

    out_path = COMPARISON_DIR / f"semantic_stack_{slugify(condition)}_{slugify(sample_name)[:25]}.tif"
    tifffile.imwrite(
        str(out_path), semantic,
        imagej=True,
        resolution=(1 / xy_pixel_native, 1 / xy_pixel_native),
        metadata={"spacing": z_spacing_native, "unit": "um", "axes": "ZYX"},
    )
    print(f"{condition}: wrote {out_path}  shape={semantic.shape}  "
          f"(0=background, 1=mito, 2=nucleus; xy={xy_pixel_native:.4f}um/px, z={z_spacing_native:.4f}um/slice)")
