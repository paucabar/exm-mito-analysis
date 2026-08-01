"""
Directly locate the 3D "hollow" (low local mito-density) region within a
cell's cytoplasm, rather than averaging in isotropic shells around the
nucleus -- a shell average blurs out a spatially localized, asymmetric
pocket. Computes a smoothed local mito-occupancy map, thresholds the lowest-
density cytoplasm, takes its largest connected blob, and reports that blob's
position relative to the nucleus (centroid-to-centroid and surface-to-
surface) and relative to the cell as a whole.
"""
import sys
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

import re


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


def locate_hollow(labels, nucleus, cell_region, scale_zyx, label_str, smooth_um=1.0, low_percentile=15):
    cytoplasm = cell_region.astype(bool) & ~nucleus.astype(bool)
    mito_bool = (labels > 0).astype(float)

    # Smooth mito occupancy over a ~smooth_um radius (anisotropic sigma to
    # account for the different Z vs XY voxel size), restricted later to
    # cytoplasm -- this is a local DENSITY map, not a per-object measure, so
    # it can reveal an asymmetric pocket that a radial shell-average blurs.
    sigma = [smooth_um / s for s in scale_zyx]
    density = gaussian_filter(mito_bool, sigma=sigma)

    cyto_density = density[cytoplasm]
    if cyto_density.size == 0:
        print(f"{label_str}: no cytoplasm voxels, skipping")
        return None

    threshold = np.percentile(cyto_density, low_percentile)
    hollow_mask = cytoplasm & (density <= threshold)

    # Largest connected component of the low-density mask = "the" hollow.
    comp, n = cc_label(hollow_mask)
    if n == 0:
        print(f"{label_str}: no low-density blob found")
        return None
    sizes = np.bincount(comp.ravel())
    sizes[0] = 0
    largest_id = int(np.argmax(sizes))
    hollow_blob = comp == largest_id
    hollow_voxels = int(sizes[largest_id])
    hollow_volume_um3 = hollow_voxels * np.prod(scale_zyx)

    # Centroids in physical (um) coordinates.
    def centroid_um(mask):
        coords = np.argwhere(mask).astype(float)
        return coords.mean(axis=0) * np.array(scale_zyx)

    hollow_centroid = centroid_um(hollow_blob)
    nucleus_centroid = centroid_um(nucleus)
    cell_centroid = centroid_um(cell_region)

    # Surface distances via EDT.
    dist_to_nucleus_surface = distance_transform_edt(~nucleus.astype(bool), sampling=scale_zyx)
    dist_to_membrane = distance_transform_edt(cell_region.astype(bool), sampling=scale_zyx)
    hollow_min_dist_to_nucleus = float(dist_to_nucleus_surface[hollow_blob].min())
    hollow_mean_dist_to_nucleus = float(dist_to_nucleus_surface[hollow_blob].mean())
    hollow_mean_dist_to_membrane = float(dist_to_membrane[hollow_blob].mean())

    # Size (normalized by cell size, since raw volume isn't comparable across
    # differently-sized cells) and severity (how much emptier the hollow is
    # than the rest of the cytoplasm, not just "how big") -- volume alone
    # didn't cleanly separate conditions; these two together should.
    total_cytoplasm_voxels = int(cytoplasm.sum())
    hollow_volume_fraction = hollow_voxels / total_cytoplasm_voxels
    mean_density_in_hollow = float(density[hollow_blob].mean())
    rest_of_cytoplasm = cytoplasm & ~hollow_blob
    mean_density_rest = float(density[rest_of_cytoplasm].mean()) if rest_of_cytoplasm.any() else float("nan")
    # >1 means the hollow is emptier than the rest of the cell; higher = more severe.
    density_contrast = mean_density_rest / mean_density_in_hollow if mean_density_in_hollow > 0 else float("inf")

    centroid_to_centroid_dist = float(np.linalg.norm(hollow_centroid - nucleus_centroid))
    hollow_to_cell_centroid_dist = float(np.linalg.norm(hollow_centroid - cell_centroid))
    nucleus_to_cell_centroid_dist = float(np.linalg.norm(nucleus_centroid - cell_centroid))

    print(f"{label_str}:")
    print(f"  hollow blob: {hollow_voxels} voxels = {hollow_volume_um3:.2f} um3 "
          f"(threshold = {low_percentile}th percentile local density, smoothed over {smooth_um}um)")
    print(f"  hollow centroid (zyx, um):   {hollow_centroid.round(2)}")
    print(f"  nucleus centroid (zyx, um):  {nucleus_centroid.round(2)}")
    print(f"  cell centroid (zyx, um):     {cell_centroid.round(2)}")
    print(f"  hollow<->nucleus centroid distance: {centroid_to_centroid_dist:.2f} um")
    print(f"  hollow<->cell centroid distance:    {hollow_to_cell_centroid_dist:.2f} um")
    print(f"  nucleus<->cell centroid distance:   {nucleus_to_cell_centroid_dist:.2f} um  (for reference)")
    print(f"  hollow min dist to nucleus surface:  {hollow_min_dist_to_nucleus:.2f} um")
    print(f"  hollow mean dist to nucleus surface: {hollow_mean_dist_to_nucleus:.2f} um")
    print(f"  hollow mean dist to cell membrane:   {hollow_mean_dist_to_membrane:.2f} um")
    print(f"  hollow volume fraction of cytoplasm: {hollow_volume_fraction:.3f}")
    print(f"  density contrast (rest/hollow):      {density_contrast:.2f}x")
    print()

    return {
        "label": label_str, "hollow_voxels": hollow_voxels, "hollow_volume_um3": hollow_volume_um3,
        "hollow_centroid_zyx_um": hollow_centroid.tolist(), "nucleus_centroid_zyx_um": nucleus_centroid.tolist(),
        "cell_centroid_zyx_um": cell_centroid.tolist(),
        "centroid_to_centroid_dist_um": centroid_to_centroid_dist,
        "hollow_to_cell_centroid_dist_um": hollow_to_cell_centroid_dist,
        "nucleus_to_cell_centroid_dist_um": nucleus_to_cell_centroid_dist,
        "hollow_min_dist_to_nucleus_um": hollow_min_dist_to_nucleus,
        "hollow_mean_dist_to_nucleus_um": hollow_mean_dist_to_nucleus,
        "hollow_mean_dist_to_membrane_um": hollow_mean_dist_to_membrane,
        "total_cytoplasm_voxels": total_cytoplasm_voxels,
        "hollow_volume_fraction": hollow_volume_fraction,
        "mean_density_in_hollow": mean_density_in_hollow,
        "mean_density_rest": mean_density_rest,
        "density_contrast": density_contrast,
    }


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

results = []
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

    for cell_value, img_crop, lbl_crop, nuc_crop, cell_region_crop in get_cell_crops(image, labels, nucleus, cell_mask):
        label_str = f"{condition}/{sample_name}/cell{cell_value}"
        r = locate_hollow(lbl_crop, nuc_crop, cell_region_crop, scale_zyx, label_str)
        if r:
            r["condition"] = condition
            results.append(r)

import pandas as pd
pd.DataFrame(results).to_csv(
    DATA_DIR / "outputs" / "comparison" / "hollow_region_locations.tsv", sep="\t", index=False
)
print("Saved hollow_region_locations.tsv")
