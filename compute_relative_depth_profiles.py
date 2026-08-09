"""
Compute the RELATIVE distance-to-membrane radial profile
(compute_radial_relative_membrane_depth_profile) for all 9 cells --
normalizes each cell's own distance-to-membrane by its own maximum (0 = at
the membrane, 1 = that cell's own deepest/geometric-center point) before
binning, correcting for cell-to-cell/condition-to-condition differences in
absolute cell thickness that the raw (absolute-um) distance-to-membrane
profile in compute_membrane_radial_profiles.py can't control for.

Reconstructed 2026-08-09: the script that originally produced
radial_by_relative_membrane_depth_all_cells.tsv was a one-off, never
committed (matches this project's known scratchpad_*.py pattern) -- this is
a fresh implementation following the exact same structure/conventions as
compute_membrane_radial_profiles.py (which IS committed), consumed by the
already-existing export_relative_depth_comparison.py, and producing the
exact schema it expects: condition, relative_depth, mito_fraction, label.

get_cell_crops() below is copied from render.py rather than importing it,
since render.py executes its full sample-loading + rendering pipeline at
import time (no __main__ guard) -- not safe to import as a module. Same
copy already used in compute_membrane_radial_profiles.py.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from utils import (
    assign_instances_to_cells,
    compute_radial_relative_membrane_depth_profile,
    connected_components,
    label_instances,
    load_semantic_sample,
    read_imagej_scale,
    stack_zslice_export,
)

DATA_DIR = Path(__file__).parent
SEMANTIC_DIR = DATA_DIR / "data_tom20" / "exmseg_data"
CELLS_DIR = DATA_DIR / "data_tom20" / "qppjct_nhs_tom20_annotations" / "export_semantic_cells" / "labels"
OUT_DIR = DATA_DIR / "outputs_final"
EXPANSION_FACTOR = 4.0
CELL_CROP_MARGIN_PX = 10


def get_cell_crops(image, labels, nucleus, cell_mask, margin=CELL_CROP_MARGIN_PX):
    """Copied from render.py -- see that file for the full explanatory comment."""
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


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_cell_export_prefix(cells_dir, sample_name):
    prefixes = {re.sub(r"_z\d+\.ome\.tif$", "", f.name) for f in cells_dir.glob("*_z*.ome.tif")}
    for prefix in prefixes:
        if slugify(prefix) == sample_name:
            return prefix
    return None


SAMPLES = [
    ("Control", "nmat_nhs_tom20_airyscanprocessing"),
    ("Control", "2_nsc2_1_trial_nhsesterstarred_dapi_airyscan_processing"),
    ("BMP4",    "nbmp_nhsesterstarred_cx43_488_1_airyscan_processing"),
    ("BMP4",    "nbmp_tom20_2_airyscan_processing"),
    ("BMP4",    "nbmp_tom20_3_airyscan_processing"),
    ("BD",      "bn_nhsesterstarred_tom20488_2_airyscan_processing"),
    ("BD",      "bn_nhsesterstarred_tom20488_1_airyscan_processing"),
    ("BD",      "bn_nhsesterstarred_tom20488_3_airyscan_processing"),
]

all_relative_profiles = []

for condition, sample_name in SAMPLES:
    sample_dir = SEMANTIC_DIR / sample_name
    image, mito_mask, nucleus = load_semantic_sample(sample_dir)
    mito_instances_path = sample_dir / "labels" / "mito_instances.tif"
    if mito_instances_path.exists():
        labels = tifffile.imread(mito_instances_path)
    else:
        labels = label_instances(mito_mask, has_border=bool(mito_mask.max() > 1))

    xy_pixel_um, z_spacing_um = read_imagej_scale(sample_dir / "image.tif")
    scale_zyx = (z_spacing_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR, xy_pixel_um / EXPANSION_FACTOR)

    prefix = find_cell_export_prefix(CELLS_DIR, sample_name)
    cell_mask = stack_zslice_export(CELLS_DIR, prefix)
    n_cells = int(cell_mask.max())
    print(f"{condition:8s} {sample_name}: {n_cells} cell(s)")

    for cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop in get_cell_crops(image, labels, nucleus, cell_mask):
        label = f"{sample_name}/cell{cell_value}"

        rel_profile = compute_radial_relative_membrane_depth_profile(
            lbl_crop, nuc_crop, cell_region_crop, scale_zyx, n_bins=20)
        rel_profile["condition"], rel_profile["label"] = condition, label
        all_relative_profiles.append(rel_profile)

        print(f"  {label}: relative-depth profile {len(rel_profile)} bins")

relative_df = pd.concat(all_relative_profiles, ignore_index=True)

OUT_DIR.joinpath("comparison", "spatial").mkdir(parents=True, exist_ok=True)
relative_df.to_csv(OUT_DIR / "comparison" / "spatial" / "radial_by_relative_membrane_depth_all_cells.tsv", sep="\t", index=False)
print("\nSaved radial_by_relative_membrane_depth_all_cells.tsv")
