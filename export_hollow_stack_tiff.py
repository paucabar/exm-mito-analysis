"""
Export an RGB multi-page TIFF stack (nucleus / mito / current best-guess
hollow overlay) for visual inspection in ImageJ/Fiji, since 2D projections
and single slices are hard to judge the hollow's true 3D shape from.
"""
import re
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_dilation, distance_transform_edt, label as cc_label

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
CLOSING_RADIUS_UM = 1.2
MIN_SURROUND_FRACTION = 0.65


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


def find_enclosed_hollow(mito_mask, cytoplasm, scale_zyx):
    dist_to_mito = distance_transform_edt(~mito_mask, sampling=scale_zyx)
    dilated = dist_to_mito <= CLOSING_RADIUS_UM
    dist_inside_dilated = distance_transform_edt(dilated, sampling=scale_zyx)
    closed = (dist_inside_dilated >= CLOSING_RADIUS_UM) | mito_mask
    filled_gaps = closed & ~mito_mask & cytoplasm

    comp, n = cc_label(filled_gaps)
    if n == 0:
        return None
    sizes = np.bincount(comp.ravel())
    sizes[0] = 0
    for candidate_id in np.argsort(sizes)[::-1]:
        if sizes[candidate_id] == 0:
            break
        blob = comp == candidate_id
        shell = binary_dilation(blob) & ~blob
        if shell.sum() == 0:
            continue
        surround_frac = mito_mask[shell].sum() / shell.sum()
        if surround_frac >= MIN_SURROUND_FRACTION:
            return blob
    return None


SAMPLES = [
    ("Control", "2_nsc2_1_trial_nhsesterstarred_dapi_airyscan_processing"),
    ("BMP4",    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing"),
    ("BD",      "bn_nhsesterstarred_tom20488_2_airyscan_processing"),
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
    scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)

    prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
    cell_mask = stack_zslice_export(CELLS_DIR, prefix)

    cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop = next(
        get_cell_crops(image, labels, nucleus, cell_mask)
    )

    cytoplasm = cell_region_crop.astype(bool) & ~nuc_crop.astype(bool)
    mito_bool = lbl_crop > 0
    hollow_blob = find_enclosed_hollow(mito_bool, cytoplasm, scale_zyx)

    # RGB stack, one frame per Z-slice: nucleus (blue), mito (orange), current
    # best-guess hollow (magenta), raw image intensity as a dim gray base so
    # you can also judge against the actual signal, not just the binary masks.
    z, h, w = cell_region_crop.shape
    img_norm = img_crop.astype(float)
    img_norm = (img_norm - img_norm.min()) / max(img_norm.max() - img_norm.min(), 1)
    rgb_stack = np.zeros((z, h, w, 3), dtype=np.uint8)
    base = (img_norm * 60).astype(np.uint8)  # dim grayscale base
    for c in range(3):
        rgb_stack[..., c] = base
    rgb_stack[nuc_crop & ~mito_bool] = [40, 120, 215]
    rgb_stack[mito_bool] = [235, 140, 25]
    if hollow_blob is not None:
        rgb_stack[hollow_blob] = [240, 90, 240]

    out_path = COMPARISON_DIR / f"hollow_stack_{slugify(condition)}_{slugify(sample_name)[:20]}.tif"
    tifffile.imwrite(
        str(out_path), rgb_stack, imagej=True, photometric="rgb",
        metadata={"axes": "ZYXS"},
    )
    n_hollow = int(hollow_blob.sum()) if hollow_blob is not None else 0
    print(f"{condition}: wrote {out_path}  shape={rgb_stack.shape[:3]}  hollow_voxels={n_hollow}")

print("\nOpen in ImageJ/Fiji, scroll through Z. Blue=nucleus, orange=mito, "
      "magenta=current auto-detected 'hollow' (likely still wrong -- for reference only), "
      "dim gray=raw signal.")
